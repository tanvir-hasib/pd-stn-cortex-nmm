"""
Simulation bank helpers for Gate A: one simulated cortex observed through each site's EEG montage.

The region activity of a simulation does not depend on the montage, so every simulation is passed through
three observation models (New Mexico, Iowa, UCSD), each over that site's analysis duration, with its own
sensor-noise draw at the simulation's SNR. Features are computed exactly as for the real recordings.
"""
from __future__ import annotations

import numpy as np

from features import compute_features


def site_spec(name, obs, duration_s, fs=250.0, pad_s=1.0):
    """Everything a worker needs for one site: region->sensor gains, sensor->parcel readout, motor parcels."""
    return dict(name=name, Gr=obs.G_region.astype(np.float32), M=obs.M.astype(np.float32),
                motor=list(obs.motor_parcels), n=int(round((duration_s + 2 * pad_s) * fs)),
                pad=int(round(pad_s * fs)), fs=fs)


def aperiodic(n_regions, n, exponent, fs, rng, band=(1.0, 45.0)):
    """Independent 1/f^exponent noise per region, limited to the EEG pass band (1-45 Hz), unit SD."""
    f = np.fft.rfftfreq(n, 1.0 / fs)
    amp = np.zeros_like(f)
    m = (f >= band[0]) & (f <= band[1])
    amp[m] = f[m] ** (-exponent / 2.0)
    X = (rng.standard_normal((n_regions, f.size)) + 1j * rng.standard_normal((n_regions, f.size))) * amp
    x = np.fft.irfft(X, n, axis=1)
    return (x / x.std(1, keepdims=True)).astype(np.float32)


def features_one(dE, noise_frac, ap_amp, ap_exp, seed, sites):
    """
    dE: (68, T) float16 deviations of one simulation. Returns {site: feature vector}.
    Plan change 13: region-level aperiodic background (independent 1/f^ap_exp per region, amplitude
    ap_amp x the median region SD of the simulated activity) is added before the forward model, so it
    reaches the sensors with realistic volume conduction. The same background is seen by all montages.
    """
    rng = np.random.default_rng(seed)
    n_max = max(s["n"] for s in sites)
    act = dE[:, :n_max].astype(np.float32)
    act -= act.mean(1, keepdims=True)
    act += (ap_amp * np.median(act.std(1))) * aperiodic(act.shape[0], n_max, ap_exp, sites[0]["fs"], rng)
    out = {}
    for s in sites:
        x = act[:, :s["n"]].copy()
        x -= x.mean(1, keepdims=True)
        sens = s["Gr"] @ x
        sd = np.median(sens.std(1))
        sens += (noise_frac * sd) * rng.standard_normal(sens.shape, dtype=np.float32)
        ts = s["M"] @ sens
        keep = np.ones(s["n"], bool)
        keep[:s["pad"]] = False
        keep[-s["pad"]:] = False
        out[s["name"]] = compute_features(ts.astype(np.float64), s["fs"], s["motor"], keep=keep)[0]
    return out


def features_batch(E16, noise_frac, ap_amp, ap_exp, seeds, sites, n_jobs=1):
    """Features for a batch of simulations, in parallel over simulations."""
    from joblib import Parallel, delayed
    try:
        from joblib import parallel_config as _cfg
    except ImportError:                                   # older joblib
        from joblib import parallel_backend as _cfg
    with _cfg(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs, batch_size=4)(
            delayed(features_one)(E16[b], float(noise_frac[b]), float(ap_amp[b]), float(ap_exp[b]), int(seeds[b]), sites) for b in range(len(E16)))
    return {s["name"]: np.stack([r[s["name"]] for r in res]) for s in sites}


def feature_names(sites, n_regions=68):
    """Feature names and groups per site (computed once on noise)."""
    rng = np.random.default_rng(0)
    out = {}
    for s in sites:
        ts = rng.standard_normal((s["M"].shape[0], s["n"]))
        keep = np.ones(s["n"], bool); keep[:s["pad"]] = False; keep[-s["pad"]:] = False
        _, names, groups = compute_features(ts, s["fs"], s["motor"], keep=keep)
        out[s["name"]] = (names, groups)
    return out
