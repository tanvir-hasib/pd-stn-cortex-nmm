"""
Candidate summary features from parcel time series (one simulation or one subject at a time).

Groups:
  relpow  relative power (theta, alpha, beta / 2-45 Hz) per parcel
  burst   beta-burst rate (per s) and mean duration (s), averaged over motor parcels
  aec     orthogonalised amplitude-envelope correlation, alpha and beta, upper triangle
  wpli    weighted phase-lag index, alpha and beta, upper triangle
All features are scale-free, so the arbitrary units of the model do not matter.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch, butter, sosfiltfilt, hilbert

BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
CONN_BANDS = ("alpha", "beta")


def rel_power(x, fs):
    # non-overlapping 2-s segments, so concatenated clean 2-s epochs are never straddled
    f, p = welch(x, fs=fs, nperseg=int(2 * fs), noverlap=0, axis=-1)
    tot = p[..., (f >= 2) & (f <= 45)].sum(-1)
    return np.stack([p[..., (f >= lo) & (f < hi)].sum(-1) / tot for lo, hi in BANDS.values()], -1)   # (P, 3)


def analytic(x, fs, band, pad_s=1.0, keep=None):
    """Band-limited analytic signal of the continuous series; filter edges (pad_s) dropped.
    keep: boolean mask over samples (clean data); applied after filtering, so no artificial joins are filtered."""
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    z = hilbert(sosfiltfilt(sos, x, axis=-1), axis=-1)
    k = int(pad_s * fs)
    m = np.ones(z.shape[-1], bool) if keep is None else keep.copy()
    m[:k] = False; m[-k:] = False
    return z[..., m].astype(np.complex64)


def orth_aec(z):
    """Hipp et al. 2012: correlate |x_i| with |orthogonalised x_j|, symmetrised. z: (P, T) complex."""
    env = np.abs(z)
    unit = np.conj(z) / np.maximum(env, 1e-12)
    P = z.shape[0]
    C = np.zeros((P, P), dtype=np.float32)
    ei = (env - env.mean(-1, keepdims=True)) / env.std(-1, keepdims=True)
    for i in range(P):
        yperp = np.abs(np.imag(z * unit[i][None, :]))     # (P, T): x_j orthogonalised to x_i
        yz = (yperp - yperp.mean(-1, keepdims=True)) / np.maximum(yperp.std(-1, keepdims=True), 1e-12)
        C[i] = (yz * ei[i][None, :]).mean(-1)
    return 0.5 * (C + C.T)


def wpli(z):
    """Weighted phase-lag index from the analytic signal (time-domain estimate). z: (P, T)."""
    P = z.shape[0]
    W = np.zeros((P, P), dtype=np.float32)
    for i in range(P):
        im = np.imag(z[i][None, :] * np.conj(z))           # (P, T)
        den = np.abs(im).mean(-1)
        W[i] = np.where(den > 0, np.abs(im.mean(-1)) / np.where(den > 0, den, 1.0), 0.0)
    return W


def beta_bursts(z, fs, pct=75.0, min_dur=0.1):
    """Rate (bursts/s) and mean duration (s) of beta-envelope excursions above the pct percentile."""
    rates, durs = [], []
    for e in np.abs(z):
        above = e > np.percentile(e, pct)
        edges = np.diff(np.r_[0, above.astype(int), 0])
        on, off = np.where(edges == 1)[0], np.where(edges == -1)[0]
        d = (off - on) / fs
        d = d[d >= min_dur]
        rates.append(len(d) / (len(e) / fs))
        durs.append(d.mean() if len(d) else 0.0)
    return float(np.mean(rates)), float(np.mean(durs))


def compute_features(ts, fs, motor_parcels, keep=None):
    """
    ts: (P, T) continuous parcel time series -> (vector, names, group per feature).
    keep: optional boolean mask over samples (clean 2-s epochs). Power uses only the clean epochs;
    band-limited signals are computed on the continuous series and then restricted to clean samples.
    """
    P = ts.shape[0]
    iu = np.triu_indices(P, 1)
    vals, names, groups = [], [], []
    # every feature is scale-free, so put each parcel on unit variance first: the numerical floors below
    # then mean the same thing for model units and for EEG in volts (~1e-5)
    sd = (ts if keep is None else ts[:, keep]).std(-1, keepdims=True)
    ts = ts / np.where(sd > 0, sd, 1.0)

    rp = rel_power(ts if keep is None else ts[:, keep], fs)
    for b, band in enumerate(BANDS):
        vals.append(rp[:, b]); names += [f"relpow_{band}_{p}" for p in range(P)]; groups += ["relpow"] * P

    zb = analytic(ts, fs, BANDS["beta"], keep=keep)
    r, d = beta_bursts(zb[motor_parcels], fs)
    vals.append(np.array([r, d])); names += ["burst_rate_motor", "burst_dur_motor"]; groups += ["burst"] * 2

    for band in CONN_BANDS:
        z = zb if band == "beta" else analytic(ts, fs, BANDS[band], keep=keep)
        a, w = orth_aec(z), wpli(z)
        vals.append(a[iu]); names += [f"aec_{band}_{i}_{j}" for i, j in zip(*iu)]; groups += ["aec"] * len(iu[0])
        vals.append(w[iu]); names += [f"wpli_{band}_{i}_{j}" for i, j in zip(*iu)]; groups += ["wpli"] * len(iu[0])

    return np.concatenate(vals).astype(np.float32), names, np.array(groups)


def summary_features(vec, names, groups, P, motor_parcels):
    """
    Low-dimensional summary for sensitivity analysis: relative power per parcel and band,
    bursts, and for each connectivity measure the mean over motor-motor, motor-other and other-other pairs.
    """
    names = np.array(names)
    keep = groups == "relpow"
    out_v, out_n = list(vec[keep]), list(names[keep])
    out_v += list(vec[groups == "burst"]); out_n += list(names[groups == "burst"])
    iu = np.triu_indices(P, 1)
    mot = np.isin(iu[0], motor_parcels).astype(int) + np.isin(iu[1], motor_parcels).astype(int)
    for kind in ("aec", "wpli"):
        for band in CONN_BANDS:
            sel = np.array([n.startswith(f"{kind}_{band}_") for n in names])
            v = vec[sel]
            for k, lab in ((2, "motor-motor"), (1, "motor-other"), (0, "other-other")):
                out_v.append(v[mot == k].mean() if (mot == k).any() else np.nan)
                out_n.append(f"{kind}_{band}_{lab}")
    return np.array(out_v, dtype=np.float32), out_n


def region_free_summary(vec, names, groups, P, motor_parcels, families=("relpow", "burst", "aec", "wpli")):
    """
    Plan v1.1, change 11: summary features that exist under any parcellation, so UCSD (32 parcels) can be
    compared with the 37-parcel sites. Relative power (theta, alpha, beta) averaged over the motor parcels and
    over all parcels; motor beta-burst rate and duration; AEC and wPLI (alpha, beta) averaged over pairs that
    include a motor parcel and over all pairs.
    """
    names = np.array(names)
    out_v, out_n = [], []
    if "relpow" in families:
        for band in BANDS:
            v = np.array([vec[list(names).index(f"relpow_{band}_{p}")] for p in range(P)])
            out_v += [v[motor_parcels].mean(), v.mean()]; out_n += [f"relpow_{band}_motor", f"relpow_{band}_global"]
    if "burst" in families:
        out_v += list(vec[groups == "burst"]); out_n += list(names[groups == "burst"])
    iu = np.triu_indices(P, 1)
    has_motor = np.isin(iu[0], motor_parcels) | np.isin(iu[1], motor_parcels)
    for kind in ("aec", "wpli"):
        if kind not in families:
            continue
        for band in CONN_BANDS:
            v = vec[np.array([n.startswith(f"{kind}_{band}_") for n in names])]
            out_v += [v[has_motor].mean(), v.mean()]; out_n += [f"{kind}_{band}_motor", f"{kind}_{band}_global"]
    return np.array(out_v, dtype=np.float32), [str(n) for n in out_n]
