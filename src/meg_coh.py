"""
STN-MEG beta coherence of ds004998 against its own chance level (notebook 14).

rest_segment and the preprocessing steps follow the circuit paper (pd-stn-circuit-sbi, section 7) exactly; only the
channels needed here (the LFP contacts and the gradiometers) are filtered, which does not change them because every
step works channel by channel. Coherence is computed from 1-s Hann segments with 50% overlap, as scipy.signal.csd does
in the circuit paper. A surrogate rolls the STN segments against the MEG segments by a whole number of segments:
each signal keeps its own spectrum and bursts, and only their timing relative to each other is destroyed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FS, SEG_LEN, LINE, HPI = 1000.0, 120.0, 50.0, (293.0, 307.0, 314.0, 321.0)
BETA, EDGE = (13.0, 35.0), 1.0
HOP_S = 0.5
FB = np.arange(BETA[0], BETA[1] + 1)                                    # 1-Hz bins, 13-35 Hz


def rest_segment(raw, L):
    sh = raw.first_time if raw.annotations.orig_time is not None else 0.0
    ann = [(a["onset"] - sh, a["duration"], a["description"]) for a in raw.annotations]
    rest = [(o, d) for o, d, s in ann if s.lower() == "rest"]
    if not rest:
        rest = [(0.0, raw.n_times / raw.info["sfreq"])] if "rest" in Path(raw.filenames[0]).name.lower() else []
    bad = [(o, o + d) for o, d, s in ann if "bad" in s.lower()]
    for o, d in rest:
        for t0 in np.arange(o, o + d - L + 1e-9, 1.0):
            if not any(b0 < t0 + L and b1 > t0 for b0, b1 in bad):
                return t0
    return None


def load_recording(path, pairs, reader):
    """pairs: {side: 'LFP-side-ab'}. Returns None (no clean rest) or dict(lfp {side: x}, grad, names, x) at 1 kHz."""
    raw = reader(path)
    fs0 = raw.info["sfreq"]
    t0 = rest_segment(raw, SEG_LEN + 2.0)
    if t0 is None:
        return None
    good = set(raw.ch_names) - set(raw.info["bads"])
    need = {}
    for side, pair in pairs.items():
        nums = pair.split("-")[-1]
        found = [(a, b) for a in good for b in good if a.startswith(f"LFP-{side}-") and b.startswith(f"LFP-{side}-")
                 and a.split("-")[-1] + b.split("-")[-1] == nums and int(b.split("-")[-1]) == int(a.split("-")[-1]) + 1]
        if found:
            need[side] = found[0]
    if not need:
        return None
    grads = [c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "grad" and c in good]
    raw.crop(tmin=t0, tmax=t0 + SEG_LEN + 2.0 - 1 / fs0)
    raw.pick([c for c in raw.ch_names if c in set(grads) | {x for p in need.values() for x in p}]).load_data(verbose="error")
    notch = [LINE * k for k in range(1, int(450 // LINE) + 1)] + [h for h in HPI if h < fs0 / 2]
    raw.notch_filter(notch, notch_widths=1.0, picks="all", verbose="error")
    raw.resample(FS, verbose="error")
    return dict(lfp={s: raw.get_data(picks=[a])[0] - raw.get_data(picks=[b])[0] for s, (a, b) in need.items()},
                grad=raw.get_data(picks=grads), names=grads,
                x=np.array([raw.info["chs"][raw.ch_names.index(c)]["loc"][0] for c in grads]))


def seg_coefs(x):
    """(..., N) -> (..., n_seg, n_bins) complex64: beta-band Fourier coefficients of 1-s Hann segments, 50% overlap."""
    x = np.asarray(x, float); x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-30)
    n, hop = int(FS), int(FS * HOP_S)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    k = np.arange(0, x.shape[-1] - n + 1, hop)
    out = np.empty(x.shape[:-1] + (len(k), len(FB)), np.complex64)
    basis = np.exp(-2j * np.pi * np.outer(np.arange(n), FB) / n) * w[:, None]
    for i, s in enumerate(k):
        s_ = x[..., s:s + n]
        out[..., i, :] = (s_ - s_.mean(-1, keepdims=True)) @ basis
    return out


def both_windows(x):
    """Coefficients for sensor selection (whole 122 s) and for measurement (first 120 s, 1 s trimmed at each end)."""
    n, e = int(SEG_LEN * FS), int(EDGE * FS)
    return seg_coefs(x), seg_coefs(x[..., :n][..., e:-e])


def coherency(X, Y):
    """X (S, F), Y (C, S, F) -> complex coherency (C, F); phase = phi_MEG - phi_STN as in the circuit paper."""
    num = np.einsum("sf,csf->cf", np.conj(X), Y)
    return num / np.sqrt((np.abs(X) ** 2).sum(0)[None] * (np.abs(Y) ** 2).sum(1) + 1e-30)


def valid_shifts(n_seg, min_s=5.0):
    m = int(round(min_s / HOP_S)); return np.arange(m, n_seg - m + 1)


def shift_tables(sel, mea, shifts):
    """sel, mea: (X, Y) for the two windows. Index 0 = the true alignment, then one row per shift.
    Returns msc_sel (K+1, C), and for the measurement window coh (mean |c|), icoh (mean |Im c|), msc (mean |c|^2)."""
    A = {k: [] for k in ("msc_sel", "coh", "icoh", "msc")}
    for k in np.r_[0, shifts]:
        a = coherency(np.roll(sel[0], k, 0), sel[1]); b = coherency(np.roll(mea[0], k, 0), mea[1])
        A["msc_sel"].append((np.abs(a) ** 2).mean(1)); A["coh"].append(np.abs(b).mean(1))
        A["icoh"].append(np.abs(b.imag).mean(1)); A["msc"].append((np.abs(b) ** 2).mean(1))
    return {k: np.array(v, np.float32) for k, v in A.items()}


def delay_ms(X, Y1):
    """Circuit paper's coherence-weighted phase-slope delay; positive = STN leads cortex. X (S, F), Y1 (S, F)."""
    c = coherency(X, Y1[None])[0]
    ph = np.unwrap(np.angle(c)); wt = np.abs(c) ** 2
    mx, my = (wt * FB).sum() / wt.sum(), (wt * ph).sum() / wt.sum()
    return float(-1e3 * (wt * (FB - mx) * (ph - my)).sum() / (wt * (FB - mx) ** 2).sum() / (2 * np.pi))


def delay_boot(X, Y1, rng, n=400, block=10):
    """Block bootstrap (blocks of 10 segments = 5 s) of the delay."""
    S = len(X); nb = int(np.ceil(S / block)); out = []
    for _ in range(n):
        i = ((rng.integers(0, S, nb)[:, None] + np.arange(block)) % S).ravel()[:S]
        out.append(delay_ms(X[i], Y1[i]))
    return np.array(out)


def bh(p, q=0.05):
    p = np.asarray(p, float); o = np.argsort(p); ok = p[o] <= q * np.arange(1, len(p) + 1) / len(p)
    r = np.zeros(len(p), bool)
    if ok.any():
        r[o[:np.where(ok)[0].max() + 1]] = True
    return r
