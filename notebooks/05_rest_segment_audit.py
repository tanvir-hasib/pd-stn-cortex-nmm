"""
05 · Where is the resting EEG? Audit of event markers in the raw files of each site.

Run in Jupyter from the notebooks folder:   %run 05_rest_segment_audit.py
or paste into a cell. Reads only headers and markers (no data are loaded), so it is fast.

For each site it reports:
  1. file inventory (extensions, BIDS task/session names in the file names)
  2. participants.tsv columns (looks for UPDRS and medication columns)
  3. every marker code: in how many files, how often per file, when it first occurs,
     and the gap to the next marker (a 1-minute rest span shows up as a gap of about 60 s)
  4. candidate rest markers: rare codes (<= 4 per file) that occur before the first
     frequent (task) code, or whose name mentions eyes / open / closed / rest
Results are saved to results/05_rest_audit_<site>.csv.
"""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import mne

mne.set_log_level("ERROR")

SITES = {
    "New Mexico": Path(r"C:\Users\you\Desktop\Final Data\Auditory Oddball - ON OFF"),
    "Iowa": Path(r"C:\Users\you\Desktop\Final Data\Parkinson's_Dataset_UO_Iowa_original"),
    "San Diego": Path(r"C:\Users\you\Desktop\Final Data\Parkinson's_Dataset_UO_San_Diego"),
}
RAW_EXT = {".set", ".vhdr", ".bdf", ".edf", ".fif", ".cnt", ".eeg"}
REST_WORDS = re.compile(r"eye|open|clos|rest|\bEO\b|\bEC\b|\bOC\b|\bCO\b", re.I)
MAX_FILES = None          # e.g. 20 for a quick look; None = all files
OUT = (Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()) / "results"
OUT.mkdir(exist_ok=True)


def markers_from_raw(path):
    """(onsets_s, codes, duration_s) from the annotations of a raw file; .eeg is read through its .vhdr."""
    if path.suffix == ".eeg":
        return None
    raw = mne.io.read_raw(path, preload=False)
    a = raw.annotations
    if len(a) == 0 and any(ch in raw.ch_names for ch in ("Status", "STI 014", "TRIGGER")):
        stim = next(ch for ch in ("Status", "STI 014", "TRIGGER") if ch in raw.ch_names)
        ev = mne.find_events(raw, stim_channel=stim, shortest_event=1)
        return ev[:, 0] / raw.info["sfreq"], np.array([str(v) for v in ev[:, 2]], dtype=object), raw.times[-1]
    return np.asarray(a.onset, float), np.array([str(d) for d in a.description], dtype=object), raw.times[-1]


def markers_from_events_tsv(path):
    ev = pd.read_csv(path, sep="\t")
    col = next((c for c in ("trial_type", "value", "event_type", "type") if c in ev.columns), None)
    if col is None or "onset" not in ev.columns:
        return None
    return ev["onset"].to_numpy(float), ev[col].astype(str).to_numpy(dtype=object), float(ev["onset"].max())


def audit_site(site, root):
    print(f"\n{'=' * 80}\n{site}: {root}")
    if not root.exists():
        print("  folder not found"); return None
    files = [p for p in root.rglob("*") if p.is_file()]
    ext = pd.Series([p.suffix.lower() for p in files]).value_counts()
    print("  files by extension:", dict(ext.head(10)))
    tasks = sorted({m.group(1) for p in files for m in [re.search(r"task-([A-Za-z0-9]+)", p.name)] if m})
    sess = sorted({m.group(1) for p in files for m in [re.search(r"ses-([A-Za-z0-9]+)", p.name)] if m})
    print("  BIDS tasks in file names:", tasks or "none", "| sessions:", sess or "none")

    for pt in sorted(root.rglob("participants.tsv"))[:1]:
        df = pd.read_csv(pt, sep="\t")
        print(f"  participants.tsv: {len(df)} rows; columns: {list(df.columns)}")
        hits = [c for c in df.columns if re.search(r"updrs|med|ledd|hy|hoehn", c, re.I)]
        print("  clinical/medication columns:", hits or "none found")

    # markers: prefer BIDS events.tsv; otherwise annotations of the raw files
    sources = sorted(root.rglob("*_events.tsv"))
    kind = "events.tsv"
    if not sources:
        sources = sorted(p for p in files if p.suffix.lower() in RAW_EXT)
        kind = "raw annotations"
    if MAX_FILES:
        sources = sources[:MAX_FILES]
    print(f"  reading markers from {len(sources)} files ({kind})")

    per_code = defaultdict(lambda: dict(files=0, counts=[], first=[], gap=[]))
    rows, failed = [], 0
    for p in sources:
        try:
            got = markers_from_events_tsv(p) if kind == "events.tsv" else markers_from_raw(p)
        except Exception as e:                       # unreadable file: note and move on
            failed += 1
            if failed <= 3:
                print(f"  could not read {p.name}: {type(e).__name__}: {e}")
            continue
        if got is None or len(got[0]) == 0:
            continue
        on, codes, dur = got
        order = np.argsort(on); on, codes = on[order], codes[order]
        uniq, cnt = np.unique(codes, return_counts=True)
        frequent = set(uniq[cnt > 20])
        first_task = on[np.isin(codes, list(frequent))].min() if frequent else np.inf
        for u, c in zip(uniq, cnt):
            idx = np.where(codes == u)[0]
            nxt = [on[i + 1] - on[i] if i + 1 < len(on) else dur - on[i] for i in idx]
            d = per_code[u]; d["files"] += 1; d["counts"].append(c); d["first"].append(on[idx[0]]); d["gap"] += nxt
            if c <= 4 and (on[idx[0]] < first_task or REST_WORDS.search(u)):
                rows.append(dict(file=p.name, code=u, n=int(c), onset_s=round(float(on[idx[0]]), 1),
                                 gap_to_next_s=round(float(nxt[0]), 1), recording_s=round(float(dur), 1)))
    if failed:
        print(f"  {failed} files could not be read")

    if not per_code:
        print("  no markers found in any file"); return None
    summ = pd.DataFrame([dict(code=u, n_files=d["files"], median_per_file=float(np.median(d["counts"])),
                              median_first_onset_s=round(float(np.median(d["first"])), 1),
                              median_gap_to_next_s=round(float(np.median(d["gap"])), 1))
                         for u, d in per_code.items()]).sort_values(["median_per_file", "n_files"])
    print("\n  all marker codes (rare first):")
    print(summ.to_string(index=False, max_rows=60))
    cand = pd.DataFrame(rows)
    if len(cand):
        print("\n  candidate rest markers (rare, before the task or named eyes/open/closed/rest):")
        print(cand.groupby("code").agg(files=("file", "nunique"), median_onset_s=("onset_s", "median"),
                                       median_gap_s=("gap_to_next_s", "median")).to_string())
        print("  A gap of ~60 s after a code marks a 1-minute span (eyes open or closed).")
    else:
        print("\n  no candidate rest markers found")
    tag = site.replace(" ", "_")
    summ.to_csv(OUT / f"05_rest_audit_{tag}_codes.csv", index=False)
    cand.to_csv(OUT / f"05_rest_audit_{tag}_candidates.csv", index=False)
    return summ, cand


results = {site: audit_site(site, root) for site, root in SITES.items()}
print(f"\nSaved to {OUT}")
