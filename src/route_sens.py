"""
Notebook 21: how far the route ceiling of notebook 18 depends on the route strength and on constants that were not fitted.

The simulator (bgtc_net.simulate_net) and the measure of motor-cortex beta (cortex_route.motor_sim) are the ones of notebook 18,
unchanged. Constants that the simulator reads from the parameter object can vary between simulations too: they are passed as
arrays (one value per simulation) on a copy of that object.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

import cortex_route as cr
from ox_scalp import psd_epochs
from phase_a import beta_stats, burst_duration, out_of_range

# constants held by the parameter object; everything else goes through theta
ON_P = ("B_I", "B_T", "M_I", "M_T", "tau_I", "tau_T", "hp_tau_bc")
FEATS = ("M1 high, above", "M1 high, bare", "M1 full, above", "M1 full, bare", "STN high, bare", "STN full, bare", "GPi full, bare", "thalamus full, bare",
         "STN peak", "STN power", "STN burst", "GPi rate", "thalamus rate", "GPi out", "thalamus out")
F = {k: i for i, k in enumerate(FEATS)}


def split(p, conds, device):
    """conds: list of {name: array (n1,)}, all with the same names. -> (parameter object, theta) for one call of simulate_net."""
    keys = list(conds[0]); assert all(list(c) == keys for c in conds)
    th = {k: np.concatenate([np.asarray(c[k], np.float32) for c in conds]) for k in keys}; q = copy.copy(p)
    for k in ON_P:
        if k in th: setattr(q, k, torch.as_tensor(th.pop(k), device=device))
    return q, th


def one(E, S, I, T, ap_amp, ap_exp, seed, m1, B, M, fs=250.0):
    """Features of one simulation. B, M: baseline and maximum rates of GPi and thalamus in this simulation."""
    m = cr.motor_sim(E, ap_amp, ap_exp, seed, m1, fs); f, P = psd_epochs(np.stack([S, I, T]).astype(float), fs); L = np.log10(P)
    b = [((f >= lo) & (f <= hi)) for lo, hi in cr.BANDS.values()]; q = beta_stats(S.astype(float), fs)
    return np.array([*m.ravel(), L[0, b[0]].mean(), L[0, b[1]].mean(), L[1, b[1]].mean(), L[2, b[1]].mean(), q["peak"], q["power"], burst_duration(S.astype(float), fs),
                     I.mean() / B[0], T.mean() / B[1], out_of_range(I, M[0]), out_of_range(T, M[1])], float)


def intact(X, R):
    """STN rhythm and rates of a setting (X) against its reference (R), arrays (simulations, features). Rules of notebook 12b, medians
    over simulations. Rates are divided by the baseline of their own setting first, then by the reference."""
    s = dict(peak_shift=float(np.median(X[:, F["STN peak"]] - R[:, F["STN peak"]])), power_ratio=float(np.median(X[:, F["STN power"]] / R[:, F["STN power"]])),
             burst_ratio=float(np.nanmedian(X[:, F["STN burst"]] / R[:, F["STN burst"]])), gpi_rate=float(np.median(X[:, F["GPi rate"]] / R[:, F["GPi rate"]])), thal_rate=float(np.median(X[:, F["thalamus rate"]] / R[:, F["thalamus rate"]])),
             out=float(max(np.median(X[:, F["GPi out"]]), np.median(X[:, F["thalamus out"]]))))
    s["rhythm_ok"] = bool(abs(s["peak_shift"]) <= 2 and .8 <= s["power_ratio"] <= 1.25 and .8 <= s["burst_ratio"] <= 1.25)
    s["rates_ok"] = bool(abs(s["gpi_rate"] - 1) <= .25 and abs(s["thal_rate"] - 1) <= .25 and s["out"] <= .02); s["ok"] = s["rhythm_ok"] and s["rates_ok"]
    return s


pct = lambda d: 100 * (10 ** np.asarray(d) - 1)
