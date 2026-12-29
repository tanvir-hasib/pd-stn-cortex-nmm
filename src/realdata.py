"""
Real-data preprocessing: the pd-eeg-crosssite pipeline (Hasib, npj Parkinson's Disease, under revision),
copied unchanged so that both papers process the recordings identically.
Source: github.com/tanvir-hasib/pd-eeg-crosssite, notebooks/pd_crosssite_paper.ipynb (cells 4-9).

Copied as is: read_any, nm_block (New Mexico eyes-open minute), the record finders, and the cleaning steps
(notch, 1-45 Hz, 250 Hz, 2-s edge crop, log-variance bad channels |z| > 4 interpolated,
average reference, 2-s epochs, robust peak-to-peak rejection z < 3.5).
Added here: the clean-epoch mask is kept as a sample mask over the continuous recording, so band-limited
features are filtered on continuous data and only then restricted to clean samples.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from scipy import stats

from observation import standard_montage

LINE_FREQ = {"sandiego": 60, "newmexico": 60, "iowa": 60}
RESAMPLE_HZ = 250
EDGE_CROP_S = 2.0
EPOCH_S = 2.0
MAX_REJECT = 0.5
NON_EEG = re.compile(r"^(EXG\d+|Status|STI.*|TRIG.*|ECG.*|EKG.*|PPG.*|[VH]EOG.*|EOG.*|X|Y|Z|ACC.*|AUX.*|GSR.*|RESP.*)$", re.I)


# --------------------------------------------------------------------------- copied
def read_any(path):
    p = str(path)
    if p.lower().endswith(".bdf"): raw = mne.io.read_raw_bdf(p, preload=True)
    elif p.lower().endswith(".edf"): raw = mne.io.read_raw_edf(p, preload=True)
    elif p.lower().endswith(".set"): raw = mne.io.read_raw_eeglab(p, preload=True)
    else: raise ValueError(f"unknown format {p}")
    types = {}
    for ch in raw.ch_names:
        if re.match(r"^(Status|STI.*|TRIG.*)$", ch, re.I): types[ch] = "stim"
        elif re.match(r"^(ECG.*|EKG.*)$", ch, re.I): types[ch] = "ecg"
        elif re.match(r"^([VH]EOG.*|EOG.*)$", ch, re.I): types[ch] = "eog"
        elif NON_EEG.match(ch): types[ch] = "misc"
    if types: raw.set_channel_types(types, on_unit_change="ignore")
    return raw


def nm_block(raw):
    # eyes-open rest block: S1/S2 markers, one per second. Some files repeat the markers later,
    # so keep only the longest unbroken run (gaps <= 2 s) instead of first-to-last marker.
    a = raw.annotations
    on = np.sort([o for o, d in zip(a.onset, a.description) if d.replace(" ", "") in ("S1", "S2")])
    if len(on) < 20: return None
    runs = np.split(on, np.where(np.diff(on) > 2.0)[0] + 1)
    run = max(runs, key=len)
    if len(run) < 20: return None
    return raw.crop(max(run[0] - 0.5, 0), min(run[-1] + 1.0, raw.times[-1]))


def _tsv(p):
    p = Path(p)
    return pd.read_csv(p, sep="\t", dtype=str) if p.exists() else pd.DataFrame()


def _num(x):
    try: return float(x)
    except Exception: return np.nan


def find_sandiego(root, sd_clinical):
    parts = _tsv(root / "participants.tsv").set_index("participant_id")
    clin = pd.read_csv(sd_clinical) if Path(sd_clinical).exists() else pd.DataFrame()
    if len(clin): clin = clin[clin["subject"].notna()].assign(subject=lambda d: "sub-" + d["subject"].astype(str)).set_index("subject")
    recs = []
    for eeg in sorted(root.glob("sub-*/ses-*/eeg/*_task-rest_eeg.bdf")):
        sub, ses = eeg.parts[-4], eeg.parts[-3].replace("ses-", "")
        note = str(parts.loc[sub, "notes"]) if sub in parts.index else ""
        up = np.nan
        if len(clin) and sub in clin.index and ses in ("on", "off"): up = _num(clin.loc[sub, f"updrs3_{ses}"])
        recs.append(dict(dataset="sandiego", subject=sub, session=ses, group="PD" if sub.startswith("sub-pd") else "HC",
                         age=_num(parts.loc[sub, "age"]) if sub in parts.index else np.nan, moca=np.nan, updrs=up,
                         flags="preprocessed" if ("preprocessed" in note.lower() and ses == "on") else "", eeg_path=str(eeg)))
    return recs


def find_newmexico(root):
    parts = _tsv(root / "participants.tsv")
    parts = parts.set_index(parts.columns[0]) if not parts.empty else parts
    medcols = {}
    for c in parts.columns:
        m = re.search(r"(?:sess|ses|session)[_\- ]?0?(\d)", c.lower())
        if "med" in c.lower() and m: medcols[int(m.group(1))] = c
    gcol = next((c for c in parts.columns if c.lower() in ("group", "diagnosis", "dx")), None)
    acol = next((c for c in parts.columns if c.lower().startswith("age")), None)
    files = sorted(root.glob("sub-*/ses-*/eeg/*_task-Rest_eeg.set"))
    n_ses = pd.Series([f.parts[-4] for f in files]).value_counts()
    recs = []
    for eeg in files:
        sub, ses = eeg.parts[-4], eeg.parts[-3]; sesn = int(re.sub(r"\D", "", ses))
        if gcol and sub in parts.index: group = "PD" if "PD" in str(parts.loc[sub, gcol]).upper() else "HC"
        else: group = "PD" if n_ses.get(sub, 1) > 1 else "HC"
        session = "hc"
        if group == "PD":
            v = str(parts.loc[sub, medcols[sesn]]).strip().lower() if (sesn in medcols and sub in parts.index) else ""
            session = "on" if v in ("on", "1") else "off" if v in ("off", "0") else ses
        recs.append(dict(dataset="newmexico", subject=sub, session=session, group=group,
                         age=_num(parts.loc[sub, acol]) if (acol and sub in parts.index) else np.nan,
                         moca=np.nan, updrs=np.nan, flags="", eeg_path=str(eeg)))
    return recs


def find_iowa(root, iowa_pd_session="on"):
    parts = _tsv(root / "participants.tsv").set_index("participant_id")
    recs = []
    for eeg in sorted(root.glob("sub-*/eeg/*_task-Rest_eeg.set")):
        sub = eeg.parts[-3]
        if sub not in parts.index: continue
        p = parts.loc[sub]; pdg = str(p.get("GROUP", "")).upper().startswith("PD")
        recs.append(dict(dataset="iowa", subject=sub, session=iowa_pd_session if pdg else "hc", group="PD" if pdg else "HC",
                         age=_num(p.get("AGE")), moca=_num(p.get("MOCA")), updrs=_num(p.get("UPDRS")) if pdg else np.nan,
                         flags="", eeg_path=str(eeg)))
    return recs


# --------------------------------------------------------------------------- cleaning (copied steps)
def clean_recording(rec):
    """
    The pd-eeg-crosssite cleaning, unchanged, up to the clean-epoch decision.
    Returns (raw: average-referenced, interpolated, 250 Hz; keep: sample mask of clean 2-s epochs; info dict).
    """
    raw = read_any(rec["eeg_path"])
    if rec["dataset"] == "newmexico":
        raw = nm_block(raw)
        if raw is None: raise ValueError("New Mexico eyes-open block not found")
    raw.pick("eeg")
    raw.set_montage(standard_montage(), match_case=False, on_missing="ignore")
    nopos = [ch["ch_name"] for ch in raw.info["chs"] if not np.isfinite(ch["loc"][:3]).all() or np.allclose(ch["loc"][:3], 0)]
    if nopos: raw.drop_channels(nopos)
    sf0 = raw.info["sfreq"]; lf = LINE_FREQ[rec["dataset"]]
    raw.notch_filter([f for f in (lf, 2 * lf) if f < sf0 / 2 - 1]).filter(1.0, 45.0).resample(RESAMPLE_HZ)
    raw.crop(EDGE_CROP_S, raw.times[-1] - EDGE_CROP_S)
    lv = np.log(raw.get_data().var(1) + 1e-30)
    z = (lv - np.median(lv)) / (1.4826 * stats.median_abs_deviation(lv) + 1e-12)
    bads = [raw.ch_names[i] for i in np.where(np.abs(z) > 4)[0]]
    if bads and len(bads) < 0.2 * len(raw.ch_names): raw.info["bads"] = bads; raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average", projection=False)
    sf = raw.info["sfreq"]; X = raw.get_data()
    n = int(EPOCH_S * sf); ne = X.shape[1] // n
    ep = X[:, :ne * n].reshape(X.shape[0], ne, n).transpose(1, 0, 2)
    ptp = np.log(np.ptp(ep, axis=2).max(1))
    zz = (ptp - np.median(ptp)) / (1.4826 * stats.median_abs_deviation(ptp) + 1e-12)
    good = zz < 3.5
    keep = np.zeros(X.shape[1], bool)
    for e in np.where(good)[0]:
        keep[e * n:(e + 1) * n] = True
    info = dict(dur_s=float(raw.times[-1]), n_epochs=int(ne), n_good=int(good.sum()),
                frac_rejected=float(1 - good.mean()), bads=",".join(bads))
    return raw, keep, good, info
