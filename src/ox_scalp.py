"""
Oxford scalp measures, model predictions and power (notebook 17). Nothing here reads an Oxford file.

Channel sets come from the header audit (notebook 11): the EEG channels present in both sessions of each patient with at
least 3 of them. Order and patient codes are left out. The same functions will be applied to the Oxford EEG after the freeze.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from circuit_obs import aperiodic_fit, PIPE
from phase_a import coherence

_CP = "C3 C4 CP3 CP4 CPz Cz"
MONTAGES = [m.split() for m in (
    ["C3 C4 CP3 CP4 Cz F3 F4 Fz", "C3 C4 CP3 CP4 Cz FCz Fz Oz", "C3 C4 CP3 CP4 Cz FC3 FC4 Fz", "CP3 CP4 CPz Cz",
     "C3 C4 F3 F4 P3 P4 Pz", "C3 C4 F3 F4 P3 P4 Pz", "C3 C4 CPz Cz", "C3 C4 CP3 CP4 Cz Pz", "C3 C4 CP4 CPz Cz"] + [_CP] * 5)]
ROI = ("C3", "C4", "Cz")                                       # sensorimotor channels; those present are averaged
UNION = sorted({c for m in MONTAGES for c in m})
# electrodes missing from the New Mexico or San Diego caps are replaced by the mean of their two neighbours
NEIGHBOURS = dict(CPz=("CP1", "CP2"), CP3=("CP1", "CP5"), CP4=("CP2", "CP6"), FCz=("Fz", "Cz"), FC3=("FC1", "FC5"), FC4=("FC2", "FC6"))
FS, WIN_S = 250.0, 2.0


def union_signals(X, names):
    """(n_ch, T) with channel names -> (len(UNION), T), and the list of replaced channels."""
    pos = {c: i for i, c in enumerate(names)}; out, repl = [], []
    for c in UNION:
        if c in pos:
            out.append(X[pos[c]])
        else:
            out.append(np.mean([X[pos[q]] for q in NEIGHBOURS[c]], 0)); repl.append(c)
    return np.stack(out), repl


def rereference(U, m):
    """Channels of montage m, re-referenced to their own average. U: (..., len(UNION), T)."""
    x = U[..., [UNION.index(c) for c in m], :]
    return x - x.mean(-2, keepdims=True)


def psd_epochs(x, fs=FS, starts=None):
    """Welch spectrum (2-s Hann windows). starts: first samples of clean 2-s epochs; None = 50% overlap over all of x."""
    n = int(WIN_S * fs); w = np.hanning(n + 1)[:-1]; f = np.fft.rfftfreq(n, 1 / fs)
    starts = np.arange(0, x.shape[-1] - n + 1, n // 2) if starts is None else starts
    P = 0.0
    for s in starts:
        e = x[..., s:s + n]; P = P + np.abs(np.fft.rfft((e - e.mean(-1, keepdims=True)) * w, axis=-1)) ** 2
    return f, 2 * P / (len(starts) * fs * (w ** 2).sum())


def beta_res(f, P, fs=FS):
    """Circuit paper's beta_res: mean log10 power, 13-35 Hz, above the 2-45 Hz aperiodic fit."""
    ap, off = aperiodic_fit(f, P, 2.0, 45.0, fs=fs); m = (f >= PIPE["beta"][0]) & (f <= PIPE["beta"][1])
    return (np.log10(P[..., m]) - (off[..., None] - ap[..., None] * np.log10(f[m]))).mean(-1)


def scalp_beta(U, starts=None, fs=FS):
    """(..., len(UNION), T) -> (..., n_montages): beta_res averaged over the sensorimotor channels present."""
    out = []
    for m in MONTAGES:
        f, P = psd_epochs(rereference(U, m)[..., [i for i, c in enumerate(m) if c in ROI], :], fs, starts); out.append(beta_res(f, P, fs).mean(-1))
    return np.stack(out, -1)


def scalp_coherence(U, S, fs=FS):
    """|coherency| of the STN signal S (T,) with the sensorimotor channels, averaged. -> (n_montages,)"""
    out = []
    for m in MONTAGES:
        x = rereference(U, m)[[i for i, c in enumerate(m) if c in ROI]]
        out.append(np.sqrt(coherence(np.broadcast_to(S, x.shape), x, fs)["msc"]).mean())
    return np.array(out)


def model_sim(dE, S, noise_frac, ap_amp, ap_exp, seed, Gu, Gn):
    """One simulation -> scalp beta and STN-scalp coherence for every montage. Background and sensor noise as simbank.features_one;
    Gu, Gn: region gains of the UNION channels and of the New Mexico cap (which sets the noise level)."""
    from simbank import aperiodic
    rng = np.random.default_rng(seed); act = dE.astype(np.float32); act -= act.mean(1, keepdims=True)
    act += (ap_amp * np.median(act.std(1))) * aperiodic(act.shape[0], act.shape[1], ap_exp, FS, rng)
    sd = np.median((Gn @ act).std(1)); U = Gu @ act; U = U + noise_frac * sd * rng.standard_normal(U.shape, dtype=np.float32)
    return scalp_beta(U.astype(float)), scalp_coherence(U.astype(float), S.astype(float))


# ------------------------------------------------------------------ candidate tests (one row per cohort, one column per patient)
def share_lost(off, on):
    """Group share kept (mean ON / mean OFF) and its per-patient influence values."""
    m0 = off.mean(-1, keepdims=True); r = on.mean(-1, keepdims=True) / m0
    return r[..., 0], (on - r * off) / m0


def test_raw(so, sn, co, cn):
    """T1: STN beta falls by more than scalp beta (log units). One-sided paired t test over patients -> p."""
    d = (sn - so) - (cn - co); n = d.shape[-1]
    return stats.t.cdf(d.mean(-1) / (d.std(-1, ddof=1) / np.sqrt(n)), n - 1)


def test_share(so, sn, co, cn):
    """T2: STN beta loses a larger SHARE of its OFF level than scalp beta. Difference of two ratios of means, delta-method
    standard error, t with n - 1 df -> p. Read only if scalp beta is present OFF (one-sided t, p < 0.05); otherwise p = 1."""
    n = so.shape[-1]; rs, zs = share_lost(so, sn); rc, zc = share_lost(co, cn); z = zs - zc
    p = stats.t.cdf((rs - rc) / (z.std(-1, ddof=1) / np.sqrt(n)), n - 1)
    present = stats.t.sf(co.mean(-1) / (co.std(-1, ddof=1) / np.sqrt(n)), n - 1) < 0.05
    return np.where(present, p, 1.0)


def test_both(so, sn, co, cn):
    """STN beta falls by more than scalp beta in log units (T1, one-sided paired t test over patients) AND loses a larger share of its
    OFF level (T2, difference of two ratios of group means, delta-method standard error, t with n - 1 df; needs scalp beta OFF above 0,
    one-sided p < 0.05). Both must reach p < 0.05."""
    return np.maximum(test_raw(so, sn, co, cn), test_share(so, sn, co, cn))


TESTS = {"T1 raw": test_raw, "T2 share": test_share, "both": test_both}


def cohorts(rng, K, STN, EEG, stn_scale=1.0, level=1.0):
    """K cohorts of len(MONTAGES) patients. STN: (patients, 2) OFF and ON. EEG: (patients, montages, 2); the mean ON - OFF of each
    montage is removed first, so only session-to-session variation is left. level multiplies the mean OFF scalp beta. Deviations are widened by sqrt(n / (n - 1))."""
    n = len(MONTAGES); w = lambda A: A.mean(0) + (A - A.mean(0)) * np.sqrt(len(A) / (len(A) - 1))
    s = w(np.stack([STN[:, 0], STN[:, 1] - STN[:, 0]], 1)); s[:, 1] += (stn_scale - 1) * s[:, 1].mean()
    e = w(np.stack([EEG[..., 0], EEG[..., 1] - EEG[..., 0]], 2)); e[..., 1] -= e[..., 1].mean(0); e[..., 0] += (level - 1) * e[..., 0].mean(0)
    a, b = s[rng.integers(0, len(s), (K, n))], e[rng.integers(0, len(e), (K, n)), np.arange(n)]
    return a[..., 0], a[..., 0] + a[..., 1], b[..., 0], b[..., 0] + b[..., 1]
