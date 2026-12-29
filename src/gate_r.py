"""Gate R (plan v2.0): prior, simulation bank and NPE ensemble for the STN-only refit of model v2 on ds004998."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

import circuit_obs as co
from bgtc import ParamsBGTC
from bgtc_fast import simulate_fast

# circuit parameters (model v2, one motor node) then the circuit paper's STN observation parameters (same ranges)
PRIOR = [
    ("w_GS", 0.5, 7.0), ("w_CS", 0.0, 3.0), ("log10_sig", -0.5, 0.7), ("k_d", 0.55, 1.4), ("sig_slow", 0.0, 0.8),
    ("motor_tau", 0.45, 1.0), ("route_g", 0.0, 1.0), ("w_tc", 0.25, 2.0),
    ("log10_aH", -3.5, 0.5), ("snr_S", -30.0, 20.0), ("chi_S", 0.5, 3.0), ("log10_flS", -3.0, 0.3), ("f_H", 200.0, 420.0),
    ("lam_H", 0.0, 1.0), ("f_T", 3.0, 12.0), ("w_TS", 0.0, 2.0), ("bw_T", 0.3, 3.0), ("kappa_H", 0.0, 1.0), ("nu_H", 0.0, 40.0),
]
NAMES = [p[0] for p in PRIOR]
LOW = np.array([p[1] for p in PRIOR]); HIGH = np.array([p[2] for p in PRIOR])
IX = {k: i for i, k in enumerate(NAMES)}
CIRCUIT = NAMES[:8]
co.set_index(NAMES)


def sample_prior(n, rng):
    return LOW + (HIGH - LOW) * rng.random((n, len(NAMES)))


def theta_to_sim(th):
    """route_g = w_it x w_tc (loop gain of the route); w_it = route_g / w_tc stays in [0, 4] on this prior box."""
    th = np.atleast_2d(th)
    c = lambda k: th[:, IX[k]].astype(np.float32)
    return dict(w_gs=c("w_GS"), w_cs=c("w_CS"), sig_bg=(10 ** c("log10_sig")).astype(np.float32), k_d=c("k_d"),
                sig_slow=c("sig_slow"), motor_tau_scale=c("motor_tau"), w_tc=c("w_tc"),
                w_it=(c("route_g") / c("w_tc")).astype(np.float32))


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _obs_stats(uS, S, th, seed, U_REF_S, B_REF):
    co.B_REF = B_REF
    lfp = co.observe_stn(uS, S, th, np.random.default_rng(seed), U_REF_S)
    return co.compute_stn_stats(lfp)


def simulate_stats(p: ParamsBGTC, theta, seed, *, U_REF_S, B_REF, seg_len=120.0, drop=2.0, batch=2048, device=None,
                   n_jobs=1, chunk=32, verbose=True):
    """theta (n, D) -> STN statistics (n, len(co.STN_STATS)), simulated batch by batch on the GPU."""
    from joblib import Parallel, delayed
    theta = np.atleast_2d(theta); out = []
    for s in range(0, len(theta), batch):
        th = theta[s:s + batch]
        t0 = time.time()
        rec = simulate_fast(p, theta_to_sim(th), seg_len, transient=drop, seed=seed + s, device=device,
                            record=("uS", "S"), verbose=verbose)
        t1 = time.time()
        parts = Parallel(n_jobs=n_jobs)(delayed(_obs_stats)(rec["uS"][i:i + chunk], rec["S"][i:i + chunk], th[i:i + chunk],
                                                            seed + 11 + s + i, U_REF_S, B_REF)
                                        for i in range(0, len(th), chunk))
        out.append(np.concatenate(parts)); del rec
        if verbose:
            print(f"    {len(th)} sims: simulation {(t1 - t0) / 60:.1f} min, statistics {(time.time() - t1) / 60:.1f} min")
    return np.concatenate(out)


# ---------------- NPE ensemble in logit space (as notebook 07b) ----------------
def to_phi(th):
    u = np.clip((th - LOW) / (HIGH - LOW), 1e-6, 1 - 1e-6)
    return np.log(u / (1 - u)).astype(np.float32)


def to_theta(phi):
    return LOW + (HIGH - LOW) / (1 + np.exp(-phi))


def train_member(X, th, seed):
    import torch
    from torch.distributions import Uniform, TransformedDistribution, Independent, SigmoidTransform
    try:
        from sbi.inference import NPE
    except ImportError:
        from sbi.inference import SNPE as NPE
    try:
        from sbi.neural_nets import posterior_nn
    except ImportError:
        from sbi.utils import posterior_nn
    D = th.shape[1]
    prior_phi = Independent(TransformedDistribution(Uniform(torch.zeros(D), torch.ones(D)), [SigmoidTransform().inv]), 1)
    torch.manual_seed(seed); np.random.seed(seed)
    inf = NPE(prior=prior_phi, density_estimator=posterior_nn(model="maf", hidden_features=64, num_transforms=5),
              show_progress_bars=False)
    inf.append_simulations(torch.tensor(to_phi(th)), torch.tensor(X, dtype=torch.float32))
    de = inf.train(training_batch_size=256, stop_after_epochs=20, max_num_epochs=1000, show_train_summary=False)
    return inf.build_posterior(de)


def draws(members, X, n_total=1000):
    """(n_total, n_obs, D) posterior draws in theta space, pooled over the ensemble."""
    import torch
    Xt = torch.tensor(np.atleast_2d(X), dtype=torch.float32); per = n_total // len(members); out = []
    for post in members:
        try:
            S = post.sample_batched((per,), x=Xt, show_progress_bars=False).numpy()
        except Exception:
            S = np.stack([post.sample((per,), x=x, show_progress_bars=False).numpy() for x in Xt], 1)
        out.append(S)
    return to_theta(np.concatenate(out, 0))


class Standardiser:
    def __init__(self, X):
        self.mu = np.nanmean(X, 0); self.sd = np.nanstd(X, 0) + 1e-9

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


def mahalanobis_ood(X_emp, X_sim, q=99.0):
    """Circuit paper's out-of-distribution rule: Mahalanobis distance beyond the simulations' 99th percentile."""
    Xs = X_sim[np.isfinite(X_sim).all(1)]; mu = Xs.mean(0); icov = np.linalg.pinv(np.cov(Xs.T))
    md = lambda X: np.sqrt(np.einsum("ij,jk,ik->i", X - mu, icov, X - mu))
    thr = np.percentile(md(Xs), q)
    return md(np.nan_to_num(X_emp)) > thr


def bank_files(folder: Path):
    return sorted(Path(folder).glob("batch_*.npz"))


# ---------------- joint OFF/ON network (the circuit paper's section 10.6 design, STN-only as in 11.5b) ----------------
# Neutral sparse two-sided change prior: each candidate changes with probability 0.5, Delta ~ U(-w, w) if it does,
# N(0, 0.02 w) if not; "log" = ln(ON/OFF), "add" = ON - OFF. Same candidates and widths as the circuit paper, with
# the v2 route loop gain in place of w_TC and the motor time scale in place of g_ctx (narrower: it moves the rhythm).
JOINT = {"w_GS": ("log", 0.9), "sig_slow": ("log", 0.9), "log10_sig": ("add", 0.3), "w_CS": ("log", 0.9),
         "route_g": ("log", 0.9), "motor_tau": ("log", 0.2), "k_d": ("log", 0.15), "log10_aH": ("add", 0.5),
         "f_H": ("add", 80.0), "lam_H": ("log", 0.9), "chi_S": ("add", 0.5)}
JP = list(JOINT); JIX = [IX[p] for p in JP]
J_W = np.array([JOINT[p][1] for p in JP]); J_EPS = 0.1 * J_W
J_PCHANGE, J_SPIKE = 0.5, 0.02
J_LO = np.r_[LOW[JIX], -1.001 * J_W]; J_HI = np.r_[HIGH[JIX], 1.001 * J_W]
J_NAMES = [f"off_{p}" for p in JP] + [f"d_{p}" for p in JP]
J_PRIOR_DEC = J_PCHANGE * 0.5 * 0.9


def realised_delta(th_off, th_on):
    D = np.empty((len(th_off), len(JP)))
    for k, p in enumerate(JP):
        j = IX[p]
        D[:, k] = (np.log(np.maximum(th_on[:, j], 1e-9) / np.maximum(th_off[:, j], 1e-9)) if JOINT[p][0] == "log"
                   else th_on[:, j] - th_off[:, j])
    return D


def joint_perturb(th_off, rng):
    th = th_off.copy(); n = len(th)
    for p in JP:
        kind, w = JOINT[p]; j = IX[p]
        ch = rng.random(n) < J_PCHANGE
        d = np.where(ch, rng.uniform(-w, w, n), rng.normal(0, J_SPIKE * w, n))
        th[:, j] = th[:, j] * np.exp(d) if kind == "log" else th[:, j] + d
    th[:, IX["snr_S"]] += rng.normal(0, 1.5, n); th[:, IX["f_T"]] += rng.normal(0, 1.0, n)
    th[:, IX["bw_T"]] *= np.exp(rng.normal(0, 0.3, n)); th[:, IX["w_TS"]] *= np.exp(rng.normal(0, 0.4, n))
    th = np.clip(th, LOW, HIGH)
    return th, realised_delta(th_off, th)


def apply_delta(th_off, D):
    th = th_off.copy()
    for k, p in enumerate(JP):
        j = IX[p]
        th[:, j] = th[:, j] * np.exp(D[:, k]) if JOINT[p][0] == "log" else th[:, j] + D[:, k]
    return np.clip(th, LOW, HIGH)


def pair_features(S_off, S_on):
    return np.column_stack([S_off, S_on - S_off])


def to_phi_box(th, lo, hi):
    u = np.clip((th - lo) / (hi - lo), 1e-6, 1 - 1e-6)
    return np.log(u / (1 - u)).astype(np.float32)


def to_theta_box(phi, lo, hi):
    return lo + (hi - lo) / (1 + np.exp(-phi))


def train_member_box(X, th, lo, hi, seed):
    """As train_member, for an arbitrary box (the joint parameters)."""
    global LOW, HIGH
    saved = (LOW, HIGH)
    try:
        LOW, HIGH = lo, hi
        return train_member(X, th, seed)
    finally:
        LOW, HIGH = saved


def draws_box(members, X, lo, hi, n_total=1000):
    global LOW, HIGH
    saved = (LOW, HIGH)
    try:
        LOW, HIGH = lo, hi
        return draws(members, X, n_total)
    finally:
        LOW, HIGH = saved


def joint_group_table(Ssamp, seed=0):
    """Cohort-mean change: one posterior draw per hemisphere, averaged (the circuit paper's joint_group_table)."""
    import pandas as pd
    from scipy import stats
    rng = np.random.default_rng(seed)
    S = np.stack([s_[rng.integers(0, len(s_), 4000), len(JP):] for s_ in Ssamp])          # (H, 4000, P)
    G = S.mean(0); rows = []
    for k, p in enumerate(JP):
        kind = JOINT[p][0]
        fmt = (lambda v: f"x{np.exp(v):.2f}") if kind == "log" else (lambda v: f"{v:+.3g}")
        med = np.median(S[:, :, k], 1); pdec = (S[:, :, k] < -J_EPS[k]).mean(1); pinc = (S[:, :, k] > J_EPS[k]).mean(1)
        rows.append(dict(param=p, group_mean=fmt(np.median(G[:, k])),
                         ci90=f"[{fmt(np.percentile(G[:, k], 5))}, {fmt(np.percentile(G[:, k], 95))}]",
                         group_lo=np.percentile(G[:, k], 5), group_hi=np.percentile(G[:, k], 95), group_med=np.median(G[:, k]),
                         P_group_dec=(G[:, k] < 0).mean(), median_Pdec=np.median(pdec), median_Pinc=np.median(pinc),
                         n_dec_gt_0_9=int((pdec > 0.9).sum()), n_inc_gt_0_9=int((pinc > 0.9).sum()),
                         p_wilcoxon=stats.wilcoxon(med).pvalue if len(med) > 5 else np.nan))
    return pd.DataFrame(rows)
