"""
Readers for the cross-modal datasets of plan v2.0, copied unchanged from the author's circuit-paper repository
(tanvir-hasib/pd-stn-circuit-sbi, notebooks/pd_stn_circuit_sbi.py, sections 7 and 11), so both papers read the
files identically. Only the module wrapper and the configuration constants below are new.

ds004998: build_manifest, read_recording (MNE-BIDS, falling back to .fif + sidecars).
Oxford MRC BNDU: ox_manifest, read_smr (MATLAB v7.3/HDF5 or v5 SmrData), classify_channels, side_filter.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PIPE = dict(task_priority=("Rest", "HoldL", "MoveL", "HoldR", "MoveR"))
OX_FIELDS = dict(data=None, titles=None, fs=None)
OX_LFP_REGEX = r"^(L|R|Le|Ri|Lt|Rt)\d{2}$"
OX_MONO_REGEX = r"^(L|R)\d$"
OX_ALLOW_FALLBACK = True


def build_manifest(root):
    rows = []
    for f in sorted(Path(root).glob("sub-*/ses-*/meg/*_meg.fif")):
        name = f.name
        if "task-noise" in name:
            continue
        ent = dict(re.findall(r"(sub|ses|task|acq|run|split)-([A-Za-z0-9]+)", name))
        if ent.get("split", "01") != "01" or "acq" not in ent:
            continue
        rows.append(dict(subject=ent["sub"], session=ent.get("ses"), task=ent["task"], med=ent["acq"],
                         run=int(ent.get("run", 1)), path=str(f)))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["prio"] = df.task.map({t: i for i, t in enumerate(PIPE["task_priority"])}).fillna(99)
    # all candidates, best first; process_ds004998 tries them in order until one has a clean rest stretch
    return df.sort_values(["subject", "med", "prio", "run"]).drop(columns="prio").reset_index(drop=True)


def _sidecar(path, suffix):
    p = Path(path)
    stem = re.sub(r"(_split-\d+)?_meg\.fif$", "", p.name)
    cands = [p.with_name(stem + suffix), p.with_name(re.sub(r"_meg\.fif$", "", p.name) + suffix)]
    return next((c for c in cands if c.exists()), None)


_BIDS_WARNED = False


def read_recording(path):
    """Raw with LFP contacts renamed, bads from channels.tsv, annotations from events.tsv."""
    import mne
    global _BIDS_WARNED
    raw = None
    try:
        import mne_bids
        bp = mne_bids.get_bids_path_from_fname(path)
        raw = mne_bids.read_raw_bids(bp, verbose="error")
    except Exception as err:
        if not _BIDS_WARNED:
            print(f"  (mne-bids not used: {type(err).__name__}: {str(err)[:120]} — reading .fif + sidecars directly)")
            _BIDS_WARNED = True
        raw = mne.io.read_raw_fif(path, preload=False, verbose="error", allow_maxshield=True)
        ev = _sidecar(path, "_events.tsv")
        if ev is not None:
            e = pd.read_csv(ev, sep="\t")
            # BIDS onsets are relative to the first sample; MNE annotations with orig_time are relative to
            # meas_date, so the first-sample offset must be added (this was the v4 bug)
            shift = raw.first_time if raw.annotations.orig_time is not None else 0.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw.set_annotations(mne.Annotations(e.onset.values + shift, e.duration.values,
                                                    e.trial_type.astype(str).values, orig_time=raw.annotations.orig_time))
        ch = _sidecar(path, "_channels.tsv")
        if ch is not None:
            c = pd.read_csv(ch, sep="\t")
            raw.info["bads"] = [n for n in c.loc[c.status == "bad", "name"] if n in raw.ch_names]
    mont = list(Path(path).parents[1].glob("montage/*_montage.tsv"))
    if mont:
        m = pd.read_csv(mont[0], sep="\t")
        mapping = {r.right_contacts_old: r.right_contacts_new for r in m.itertuples() if isinstance(r.right_contacts_old, str)}
        mapping.update({r.left_contacts_old: r.left_contacts_new for r in m.itertuples() if isinstance(r.left_contacts_old, str)})
        mapping = {k: v for k, v in mapping.items() if k in raw.ch_names}
        raw.rename_channels(mapping)
        raw.info["bads"] = [mapping.get(b, b) for b in raw.info["bads"]]
    return raw


EEG_1020 = {c.lower() for c in ("Fp1 Fp2 Fpz AF3 AF4 AF7 AF8 AFz F1 F2 F3 F4 F5 F6 F7 F8 Fz FC1 FC2 FC3 FC4 FC5 FC6 FCz "
                                "FT7 FT8 C1 C2 C3 C4 C5 C6 Cz T3 T4 T5 T6 T7 T8 CP1 CP2 CP3 CP4 CP5 CP6 CPz TP7 TP8 "
                                "P1 P2 P3 P4 P5 P6 P7 P8 Pz PO3 PO4 PO7 PO8 POz O1 O2 Oz M1 M2 A1 A2").split()}
JUNK = re.compile(r"(?i)(emg|ecg|ekg|eog|eeg|acc|gyro|trig|ttl|mark|key|event|digit|photo|stim|sync|resp|temp|status|force|grip|tremor|button|audio|sound|pulse|ext|aux)")


def _mcls(obj):
    c = obj.attrs.get("MATLAB_class", b"")
    return c.decode() if isinstance(c, bytes) else str(c)


def h5_value(f, obj):
    """MATLAB v7.3 → Python: struct group → dict of h5 objects; cell/refs → list; char → str or list of str; numeric → array."""
    if isinstance(obj, h5py.Group):
        return {k: obj[k] for k in obj.keys()}
    if obj.dtype == h5py.ref_dtype or _mcls(obj) == "cell":
        return [h5_value(f, f[r]) for r in np.asarray(obj[()]).ravel()]
    if _mcls(obj) == "char":
        a = np.asarray(obj[()])
        if a.ndim == 2 and min(a.shape) > 1:                      # char matrix: one string per MATLAB row
            return ["".join(chr(c) for c in a[:, i] if c).strip() for i in range(a.shape[1])]
        return "".join(chr(c) for c in a.ravel() if c).strip()
    return np.asarray(obj[()])


def h5_tree(g, prefix="  ", depth=0, max_depth=2):
    for k in g.keys():
        o = g[k]
        if isinstance(o, h5py.Group):
            print(f"{prefix}{k}/ (group{', ' + _mcls(o) if _mcls(o) else ''})")
            if depth < max_depth:
                h5_tree(o, prefix + "  ", depth + 1, max_depth)
        else:
            print(f"{prefix}{k}: shape {o.shape}, {o.dtype}, {_mcls(o) or '-'}")


def _as_strings(v):
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        return v
    if isinstance(v, list) and v and all(isinstance(x, list) for x in v):
        return [x[0] if x and isinstance(x[0], str) else str(x) for x in v]
    return None


READ_INFO = {}
_TIT_RE = re.compile(r"(?i)tit|label|chan.*name|names?$")
_FS_RE = re.compile(r"(?i)^(sr|fs|srate|samp.*rate|sampling.*|rate|freq)$")


def _pick_titles(cands, n_ch, prefer):
    """cands: {field: list of str}. Choose the title field whose length equals the channel count (prefer wave titles)."""
    ok = {k: v for k, v in cands.items() if v and len(v) == n_ch}
    if OX_FIELDS.get("titles") in cands:
        return OX_FIELDS["titles"], cands[OX_FIELDS["titles"]]
    for pool in (ok, cands):
        for k in sorted(pool, key=lambda k: (not re.search(prefer, k), k)):
            if pool is ok or len(pool) == 1:
                return k, pool[k]
    return None, None


def _read_v5(path):
    """MATLAB v5/v7 (non-HDF5) SmrData file via scipy.io."""
    from scipy.io import loadmat
    d = loadmat(path, squeeze_me=True, struct_as_record=False)
    S = d.get("SmrData", next((v for k, v in d.items() if not k.startswith("__")), None))
    flds = {k: getattr(S, k) for k in S._fieldnames} if hasattr(S, "_fieldnames") else {"data": S}
    to_str = lambda v: [str(x).strip() for x in np.atleast_1d(v)] if np.asarray(v).dtype.kind in "OUS" else None
    data_key = OX_FIELDS.get("data") or max((k for k, v in flds.items() if isinstance(v, np.ndarray) and v.dtype.kind in "fiu"),
                                           key=lambda k: flds[k].size)
    D = np.asarray(flds[data_key], float)
    D = D[None] if D.ndim == 1 else D
    n_ch = min(D.shape)
    tk, titles = _pick_titles({k: to_str(v) for k, v in flds.items() if _TIT_RE.search(k) and to_str(v)}, n_ch, r"(?i)wv|wave|chan")
    fk = OX_FIELDS.get("fs") or next((k for k in flds if _FS_RE.search(k)), None)
    fs0 = float(np.atleast_1d(flds[fk]).ravel()[0]) if fk else None
    if D.shape[0] != n_ch:
        D = D.T
    return D, titles, fs0, dict(titles=tk, fs=fk, data=data_key, format="v5")


def read_smr(path, pick=None, header_only=False):
    """Oxford SmrData reader (MATLAB v7.3/HDF5, falls back to v5).
    pick: callable(titles) -> channel indices to load (None = all). Only the picked channels are read from disk.
    Returns (X (n_picked, n_samp), picked titles, fs, field keys); READ_INFO[name] keeps all titles and the shape."""
    name = Path(path).name
    if not h5py.is_hdf5(path):
        try:
            D, titles, fs0, keys = _read_v5(path)
        except Exception as e:
            raise ValueError(f"not a readable MAT file ({Path(path).stat().st_size / 1e6:.1f} MB; incomplete download?): {e}")
        titles = titles if titles and len(titles) == len(D) else [f"ch{i}" for i in range(len(D))]
        READ_INFO[name] = dict(all_titles=titles, shape=(len(D), D.shape[1]), format="v5")
        idx = list(range(len(D))) if pick is None else list(pick(titles))
        return (None if header_only else D[idx]), [titles[i] for i in idx], fs0, keys
    f = h5py.File(path, "r")
    g = f["SmrData"] if "SmrData" in f else f[[k for k in f.keys() if not k.startswith("#")][0]]
    fields = h5_value(f, g) if isinstance(g, h5py.Group) else {"data": g}
    # sampling rate
    fkey = OX_FIELDS.get("fs") or next((k for k in fields if _FS_RE.search(k)), None)
    fs0 = np.atleast_1d(h5_value(f, fields[fkey])).astype(float).ravel() if fkey else None
    # data
    dkey = OX_FIELDS.get("data")
    if dkey is None:
        cands = [(k, o) for k, o in fields.items() if isinstance(o, h5py.Dataset) and k != fkey and not _TIT_RE.search(k)]
        num = [(k, o) for k, o in cands if o.dtype.kind in "fiu" and o.size > 10_000]
        refs = [(k, o) for k, o in cands if o.dtype == h5py.ref_dtype]
        if num:
            dkey = max(num, key=lambda ko: ko[1].size)[0]
        elif refs:
            dkey = max(refs, key=lambda ko: sum(f[r].size for r in np.asarray(ko[1][()]).ravel()))[0]
    if dkey is None:
        f.close(); raise ValueError("no data field found: set OX_FIELDS['data'] to the field name shown in §11.1")
    dset = fields[dkey]
    is_cell = dset.dtype == h5py.ref_dtype
    if is_cell:
        refs_ = np.asarray(dset[()]).ravel(); lens = np.array([f[r].size for r in refs_])
        med = np.median(lens[lens > 0]); keep = [i for i, n in enumerate(lens) if n >= 0.5 * med and n > 0]
        n_ch = len(lens)
    else:
        if dset.ndim == 1:
            n_ch, ch_axis = 1, None
        else:
            ch_axis = int(np.argmin(dset.shape)); n_ch = dset.shape[ch_axis]
        keep = list(range(n_ch))
    # titles: the title field whose length matches the channel count (EvTits = event titles are skipped this way)
    tcands = {}
    for k in fields:
        if _TIT_RE.search(k):
            try:
                v = _as_strings(h5_value(f, fields[k]))
            except Exception:
                v = None
            if v:
                tcands[k] = v
    tkey, titles = _pick_titles(tcands, n_ch, r"(?i)wv|wave|chan")
    if not titles or len(titles) != n_ch:
        if titles:
            warnings.warn(f"{name}: title field '{tkey}' has {len(titles)} names for {n_ch} channels; using ch0…")
        titles = [f"ch{i}" for i in range(n_ch)]
    titles = [titles[i] for i in keep]
    if fs0 is not None and len(fs0) == n_ch:
        fs0 = fs0[keep]
    if fs0 is not None:
        if len(fs0) > 1 and len(set(np.round(fs0, 3))) > 1:
            warnings.warn(f"{name}: channels have different sampling rates {set(fs0)}; using the most common")
        fs0 = float(pd.Series(fs0).mode()[0])
    n_samp = (int(np.median([lens[i] for i in keep])) if is_cell else (dset.size if dset.ndim == 1 else dset.shape[1 - ch_axis]))
    READ_INFO[name] = dict(all_titles=titles, shape=(len(titles), n_samp), format="v7.3",
                           dropped=[f"cell{i}" for i in range(n_ch) if i not in keep] if is_cell else [])
    idx = list(range(len(titles))) if pick is None else sorted(pick(titles))
    keys = dict(titles=tkey, fs=fkey, data=dkey, format="v7.3")
    if header_only or not idx:
        f.close(); return None, [titles[i] for i in idx], fs0, keys
    if is_cell:
        vecs = [np.asarray(f[refs_[keep[i]]][()], float).ravel() for i in idx]
        L = min(len(v) for v in vecs); X = np.vstack([v[:L] for v in vecs])
    elif dset.ndim == 1:
        X = np.asarray(dset[()], float)[None]
    else:
        X = np.asarray(dset[:, idx] if ch_axis == 1 else dset[idx, :], float)
        X = X.T if ch_axis == 1 else X
    f.close()
    return X, [titles[i] for i in idx], fs0, keys


def side_filter(titles, idx, side):
    """If LFP titles carry explicit left/right tags for both sides, keep the channels of the file's side."""
    tag = lambda t: ("left" if re.search(r"(?i)^(l|le|lt|left)\d|(^|[^a-z])(l|le|left|lstn)([^a-z]|$)|stn_?l", t)
                     else "right" if re.search(r"(?i)^(r|ri|rt|right)\d|(^|[^a-z])(r|ri|right|rstn)([^a-z]|$)|stn_?r", t) else None)
    tags = {i: tag(titles[i]) for i in idx}
    if side in ("left", "right") and side in set(tags.values()):
        return [i for i in idx if tags[i] == side]
    return [i for i in idx if tags[i] is None] if side in ("left", "right") else idx


def pick_lfp(side=None):
    def _p(titles):
        lf, _, _ = classify_channels(titles)
        return side_filter(titles, lf, side)
    return _p


def classify_channels(titles):
    lfp, eeg, other = [], [], []
    for i, t in enumerate(titles):
        tl = t.strip().lower()
        if OX_LFP_REGEX is not None:
            ok = re.search(OX_LFP_REGEX, t.strip()) and (len(set(re.findall(r"\d", t))) == 2)
            if not ok and OX_ALLOW_FALLBACK and OX_MONO_REGEX:
                ok = bool(re.search(OX_MONO_REGEX, t.strip()))
            (lfp if ok else (eeg if tl in EEG_1020 else other)).append(i); continue
        toks = re.split(r"[\s_\-:/]+", tl)
        if tl in EEG_1020 or (toks and toks[0] == "eeg") or any(tk in EEG_1020 for tk in toks if tk != "eeg") and not re.search(r"stn|lfp", tl):
            eeg.append(i)
        elif JUNK.search(tl) or not tl:
            other.append(i)
        else:
            lfp.append(i)
    return lfp, eeg, other


def ox_manifest(root):
    rows = []
    for fpath in sorted(Path(root).rglob("*.mat")):
        if "dbs" in str(fpath.parent).lower() or fpath.name.upper().startswith("MATRIX"):
            continue
        m = re.search(r"(?i)(?P<sub>[A-Za-z]*\d+)(?:[_\- ]*[A-Za-z]+)??[_\- ]*(?P<side>le|ri|left|right|l|r)[_\- ]*STN[_\- ]*(?P<med>ON|OFF)", fpath.stem)
        if m:
            sub, side, med = m.group("sub"), m.group("side").lower(), m.group("med").upper()
        else:
            med = "OFF" if re.search(r"(?i)\boff\b|-\s*off", str(fpath.parent)) else ("ON" if re.search(r"(?i)\bon\b|-\s*on", str(fpath.parent)) else None)
            m2 = re.search(r"(?i)([A-Za-z]*\d+)", fpath.stem); sub = m2.group(1) if m2 else fpath.stem; side = "?"
        side = {"le": "left", "l": "left", "left": "left", "ri": "right", "r": "right", "right": "right"}.get(side, side)
        rows.append(dict(subject=sub, side=side, med="MedOff" if med == "OFF" else "MedOn" if med == "ON" else None, path=str(fpath)))
    return pd.DataFrame(rows)


