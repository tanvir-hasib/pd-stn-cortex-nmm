"""Readouts and batch helpers for notebook 12 (Phase A checks of model v2)."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch, csd, butter, sosfiltfilt, hilbert

BETA = (13.0, 30.0)
TOTAL = (1.0, 45.0)


def _spec(x, fs, nper):
    return welch(x - x.mean(-1, keepdims=True), fs=fs, nperseg=nper, axis=-1)


def beta_stats(x, fs, win_s=2.0):
    """x (..., n). Peak frequency in 13-30 Hz, mean beta power, beta power relative to 1-45 Hz."""
    f, P = _spec(x, fs, int(win_s * fs))
    b = (f >= BETA[0]) & (f <= BETA[1]); t = (f >= TOTAL[0]) & (f <= TOTAL[1])
    return {"peak": f[b][P[..., b].argmax(-1)], "power": P[..., b].mean(-1),
            "rel": P[..., b].sum(-1) / P[..., t].sum(-1)}


def burst_duration(x, fs, pct=75.0, min_dur=0.1):
    """Mean duration (s) of 13-30 Hz envelope excursions above the per-signal pct percentile."""
    sos = butter(4, BETA, btype="band", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x - x.mean(-1, keepdims=True), axis=-1), axis=-1))
    flat = env.reshape(-1, env.shape[-1]); out = np.full(flat.shape[0], np.nan)
    for i, e in enumerate(flat):
        above = e > np.percentile(e, pct)
        d = np.diff(np.r_[0, above.astype(int), 0]); on, off = np.where(d == 1)[0], np.where(d == -1)[0]
        dur = (off - on) / fs
        dur = dur[dur >= min_dur]
        out[i] = dur.mean() if dur.size else np.nan
    return out.reshape(env.shape[:-1])


def coherence(x, y, fs, win_s=2.0):
    """Beta-band magnitude-squared coherence, |imaginary coherency|, and delay of y after x (s, phase slope)."""
    nper = int(win_s * fs)
    x = x - x.mean(-1, keepdims=True); y = y - y.mean(-1, keepdims=True)
    f, Pxx = welch(x, fs=fs, nperseg=nper, axis=-1)
    _, Pyy = welch(y, fs=fs, nperseg=nper, axis=-1)
    _, Pxy = csd(x, y, fs=fs, nperseg=nper, axis=-1)          # conj(X) Y: phase = phi_y - phi_x
    b = (f >= BETA[0]) & (f <= BETA[1])
    cy = Pxy[..., b] / np.sqrt(Pxx[..., b] * Pyy[..., b])
    msc = (np.abs(cy) ** 2).mean(-1)
    icoh = np.abs(cy.imag).mean(-1)
    ph = np.unwrap(np.angle(Pxy[..., b]), axis=-1)
    fb = f[b]
    slope = ((ph - ph.mean(-1, keepdims=True)) * (fb - fb.mean())).sum(-1) / ((fb - fb.mean()) ** 2).sum()
    return {"msc": msc, "icoh": icoh, "delay_s": -slope / (2 * np.pi)}


def out_of_range(x, M):
    """Fraction of samples below 0 or above 0.95 M (additive noise lets rate models leave their range)."""
    return ((x < 0) | (x > 0.95 * M)).mean(-1)


def build_batch(conditions, n_seeds, p):
    """conditions: list of dicts {param: value}; a key missing from a condition takes its value in p. Returns overrides (B,), noise_index (B,), B.
    Member b = condition b // n_seeds, seed b % n_seeds; every condition shares the same n_seeds noise streams."""
    keys = sorted({k for c in conditions for k in c})
    B = len(conditions) * n_seeds
    ov = {k: np.repeat(np.array([c.get(k, getattr(p, k)) for c in conditions], np.float32), n_seeds) for k in keys}
    return ov, np.tile(np.arange(n_seeds), len(conditions)), B


def by_condition(a, n_cond, n_seeds):
    a = np.asarray(a)
    return a.reshape((n_cond, n_seeds) + a.shape[1:])
