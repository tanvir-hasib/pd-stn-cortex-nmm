"""
Notebook 18: change of motor-cortex beta under levodopa. Model (motor source) and London recordings (Litvak et al., Figshare
10.6084/m9.figshare.31254136: bipolar STN LFP and MEG virtual electrodes for SMA, left M1 and right M1, 300 Hz).
Measure for both: mean log10 power of a band above the 2-45 Hz aperiodic fit (the circuit paper's beta_res, with a free band).
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np

from circuit_obs import aperiodic_fit
from ox_scalp import psd_epochs

BANDS = {"high": (20.0, 30.0), "full": (13.0, 35.0)}
CORTEX = ("leftM1", "rightM1", "SMA")


def band_res(f, P, band, fs):
    ap, off = aperiodic_fit(f, P, 2.0, 45.0, fs=fs); m = (f >= band[0]) & (f <= band[1])
    return (np.log10(P[..., m]) - (off[..., None] - ap[..., None] * np.log10(f[m]))).mean(-1)


# ------------------------------------------------------------------ model
def motor_sim(dE, ap_amp, ap_exp, seed, m1, fs=250.0):
    """One simulation (regions, T): for every band, beta above background (background added as in simbank.features_one), and the mean
    log10 power of the bare motor activity, without background. Mean of the two precentral regions. -> (n_bands, 2)"""
    from simbank import aperiodic
    act = dE.astype(np.float32); act -= act.mean(1, keepdims=True)
    bg = (ap_amp * np.median(act.std(1))) * aperiodic(act.shape[0], act.shape[1], ap_exp, fs, np.random.default_rng(seed))
    f, P = psd_epochs((act + bg)[m1].astype(float), fs); _, B = psd_epochs(act[m1].astype(float), fs)
    return np.array([[band_res(f, P, b, fs).mean(), np.log10(B[:, (f >= b[0]) & (f <= b[1])]).mean()] for b in BANDS.values()])


# ------------------------------------------------------------------ London recordings
NAME = re.compile(r"subj(\d+)_(off|on)_([A-Z]+)(\d+)\.mat$", re.I)


def find_rest(root):
    """{(patient, 'off' | 'on'): [(block, path, member of a zip file or None)]} for the rest recordings; zip files need not be unpacked."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        items = [(p, None, p.name)] if p.suffix.lower() == ".mat" else \
            [(p, n, Path(n).name) for n in zipfile.ZipFile(p).namelist()] if p.suffix.lower() == ".zip" and zipfile.is_zipfile(p) else []
        for path, member, name in items:
            m = NAME.search(name)
            if m and m[3].upper() == "R" and "__MACOSX" not in str(member) and not name.startswith("._"):
                d = out.setdefault((int(m[1]), m[2].lower()), {}); d.setdefault(int(m[4]), (path, member))          # an unpacked copy or a zip, whichever comes first
    return {k: [(b, *v[b]) for b in sorted(v)] for k, v in sorted(out.items())}


def read_rest(path, member=None):
    """labels, signals (channels, T), sampling rate."""
    from scipy.io import loadmat
    src = io.BytesIO(zipfile.ZipFile(path).read(member)) if member else str(path)
    d = loadmat(src, squeeze_me=True, struct_as_record=False)["data"]
    X = np.asarray(d.trial, float); t = np.asarray(d.time, float); lab = [str(x) for x in np.atleast_1d(d.label)]
    X = X if X.shape[0] == len(lab) else X.T
    assert X.shape[0] == len(lab), (path, X.shape, len(lab))
    return lab, X, float(np.round(1 / np.median(np.diff(t)), 3))


def clean_epochs(X, fs, z_max=4.0, win_s=2.0):
    """First samples of the 2-s epochs without artefacts: robust z of the log peak-to-peak amplitude <= z_max in every channel."""
    n = int(win_s * fs); ne = X.shape[1] // n; E = X[:, :ne * n].reshape(len(X), ne, n); p = np.log(np.ptp(E, axis=2) + 1e-30)
    med = np.median(p, 1, keepdims=True); z = (p - med) / (1.4826 * np.median(np.abs(p - med), 1, keepdims=True) + 1e-12)
    return np.where((z <= z_max).all(0))[0] * n, ne


def measure(lab, X, fs):
    """{(channel, band): value}, share of epochs kept. Channels: STN pairs, M1 left and right, SMA."""
    ch = [c for c in lab if c.startswith("STN_")] + list(CORTEX); Y = X[[lab.index(c) for c in ch]]
    ok = np.isfinite(Y).all(1) & (Y.std(1) > 0); ch, Y = [c for c, o in zip(ch, ok) if o], Y[ok]
    st, ne = clean_epochs(Y, fs); f, P = psd_epochs(Y, fs, st)
    return {(c, b): float(v) for b, r in BANDS.items() for c, v in zip(ch, band_res(f, P, r, fs))}, len(st) / ne, len(st)


def patient_values(off, on):
    """STN: on each side the bipolar pair with the highest full-band beta averaged over OFF and ON (no medication bias), then the mean
    of the two sides. M1: mean of left and right. -> {(site, band): (OFF, ON)}"""
    both = set(off) & set(on); pairs = []
    for s in "RL":
        c = sorted({k[0] for k in both if k[0].startswith(f"STN_{s}")})
        if c: pairs.append(max(c, key=lambda q: off[q, "full"] + on[q, "full"]))
    out = {}
    for b in BANDS:
        for site, chs in (("STN", pairs), ("M1", [c for c in CORTEX[:2] if (c, b) in both]), ("SMA", [c for c in CORTEX[2:] if (c, b) in both])):
            if chs: out[site, b] = (np.mean([off[c, b] for c in chs]), np.mean([on[c, b] for c in chs]))
    return out
