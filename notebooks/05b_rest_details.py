"""
05b · Follow-up to the marker audit: eye condition, recording length, clinical files, and the
New Mexico eyes-closed / eyes-open spans per file.

Run in Jupyter from the notebooks folder:   %run 05b_rest_details.py
Reads only sidecars, spreadsheets and markers (no EEG data). Saves results/05b_newmexico_rest_spans.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SITES = {
    "New Mexico": Path(r"C:\Users\you\Desktop\Final Data\Auditory Oddball - ON OFF"),
    "Iowa": Path(r"C:\Users\you\Desktop\Final Data\Parkinson's_Dataset_UO_Iowa_original"),
    "San Diego": Path(r"C:\Users\you\Desktop\Final Data\Parkinson's_Dataset_UO_San_Diego"),
}
OUT = (Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()) / "results"
OUT.mkdir(exist_ok=True)
KEYS = ("TaskName", "TaskDescription", "Instructions", "CogAtlasID", "RecordingDuration",
        "SamplingFrequency", "EEGChannelCount", "EEGReference", "RecordingType")

for site, root in SITES.items():
    print(f"\n{'=' * 80}\n{site}")
    # 1. what the EEG sidecars say about the task and eye condition
    side = sorted(root.rglob("*_eeg.json"))
    vals = {k: set() for k in KEYS}
    for p in side:
        try:
            d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        for k in KEYS:
            if k in d:
                vals[k].add(str(d[k])[:200])
    print(f"  {len(side)} EEG sidecars")
    for k, v in vals.items():
        if v:
            shown = sorted(v)
            if k == "RecordingDuration":
                nums = np.array([float(x) for x in v if x.replace('.', '', 1).isdigit()])
                shown = [f"min {nums.min():.0f} s, median {np.median(nums):.0f} s, max {nums.max():.0f} s"] if len(nums) else shown
            print(f"  {k}: {shown[:4]}{' ...' if len(shown) > 4 else ''}")
    # top-level dataset description and README mention of eyes
    for name in ("dataset_description.json", "README", "README.md", "README.txt"):
        for p in list(root.glob(name))[:1]:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            hits = [ln.strip() for ln in txt.splitlines() if any(w in ln.lower() for w in ("eye", "rest", "updrs", "medication"))]
            if hits:
                print(f"  {name}:"); [print("    ", h[:160]) for h in hits[:8]]

    # 2. participants.json (column meanings) and any spreadsheet with clinical scores
    for p in list(root.glob("participants.json"))[:1]:
        d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        print("  participants.json:", {k: (v.get("Description", "")[:80] if isinstance(v, dict) else str(v)[:80]) for k, v in d.items()})
    for p in sorted(list(root.rglob("*.xlsx")) + list(root.rglob("*.csv")))[:5]:
        try:
            sheets = pd.read_excel(p, sheet_name=None, nrows=3) if p.suffix == ".xlsx" else {"csv": pd.read_csv(p, nrows=3)}
            for sh, df in sheets.items():
                print(f"  {p.name} [{sh}]: columns {list(df.columns)[:25]}")
        except Exception as e:
            print(f"  {p.name}: could not read ({type(e).__name__})")

# 3. New Mexico: eyes-closed and eyes-open spans per file (markers every 1000 ms)
rows = []
for p in sorted(SITES["New Mexico"].rglob("*_events.tsv")):
    ev = pd.read_csv(p, sep="\t")
    col = "trial_type" if "trial_type" in ev.columns else "value"
    r = dict(file=p.name)
    for cond, tag in (("Eyes Closed", "EC"), ("Eyes Open", "EO")):
        on = ev.loc[ev[col].astype(str).str.startswith(cond), "onset"].to_numpy(float)
        r[f"{tag}_n"] = len(on)
        r[f"{tag}_start_s"] = round(on.min(), 1) if len(on) else np.nan
        r[f"{tag}_end_s"] = round(on.max() + 1.0, 1) if len(on) else np.nan
    r["order"] = "CO" if r["EC_start_s"] < r["EO_start_s"] else "OC"
    rows.append(r)
spans = pd.DataFrame(rows)
if len(spans):
    spans["EC_len_s"] = spans.EC_end_s - spans.EC_start_s
    spans["EO_len_s"] = spans.EO_end_s - spans.EO_start_s
    print(f"\n{'=' * 80}\nNew Mexico rest spans ({len(spans)} files)")
    print("  order:", spans.order.value_counts().to_dict())
    print("  eyes-closed length (s):", spans.EC_len_s.describe()[["min", "50%", "max"]].round(1).to_dict())
    print("  eyes-open length (s):  ", spans.EO_len_s.describe()[["min", "50%", "max"]].round(1).to_dict())
    print("  files with fewer than 60 markers in a condition:", int(((spans.EC_n < 60) | (spans.EO_n < 60)).sum()))
    spans.to_csv(OUT / "05b_newmexico_rest_spans.csv", index=False)
    print("  saved:", OUT / "05b_newmexico_rest_spans.csv")
