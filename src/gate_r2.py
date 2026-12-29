"""
Gate R, deviation 2 (notebook 13b).

Step 1: density estimators in a choice of unbounded spaces. The prior is uniform on a box; in PROBIT space it is a
standard normal, which a flow with a normal base represents exactly for parameters the data do not inform. In
logit space (notebook 13) it is logistic, whose heavier tails an affine flow can only approximate.

Step 2: group-level change between sessions, from single-session posteriors (uniform priors, so nothing pulls a
change towards zero). For hemisphere h and parameter k,  Delta_hk ~ N(mu_k, tau_k^2).  Single-session posterior
draws are proportional to the likelihood on the prior box. For log-ratio parameters both sessions are reweighted by
1/theta (flat in the log), so OFF and ON are treated alike: with the uniform prior on theta_off only, a true zero
change came out as a decrease of about 9% in the tests. A pair (theta_off, theta_on) then has weight N(Delta; mu, tau^2).
Each session's draws are smoothed (kernel density with shrunk centres, West 1993) so that the Gibbs sampler can move:
ON value given OFF, OFF given ON, then mu and tau^2 (conjugate).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

import gate_r as gr

EPS = 1e-6
CANDIDATES = {"logit_maf": ("logit", "maf"), "probit_maf": ("probit", "maf"), "probit_nsf": ("probit", "nsf")}


def to_u(th, lo, hi):
    return np.clip((np.asarray(th, float) - lo) / (hi - lo), EPS, 1 - EPS)


def forward(th, lo, hi, space):
    u = to_u(th, lo, hi)
    return (np.log(u / (1 - u)) if space == "logit" else ndtri(u)).astype(np.float32)


def inverse(phi, lo, hi, space):
    phi = np.asarray(phi, float)
    return lo + (hi - lo) * (1 / (1 + np.exp(-phi)) if space == "logit" else ndtr(phi))


def log_jac_u(th, lo, hi, space):
    """log |d phi / d u| summed over parameters: puts log densities of both spaces on the same (uniform-box) scale."""
    u = to_u(th, lo, hi)
    if space == "logit":
        return -(np.log(u) + np.log1p(-u)).sum(1)
    return (0.5 * ndtri(u) ** 2 + 0.5 * np.log(2 * np.pi)).sum(1)


def train_flow(X, th, lo, hi, kind, seed, max_epochs=1000):
    """One flow. X standardised statistics. Returns dict(post, est, space, lo, hi)."""
    import torch
    from torch.distributions import Independent, Normal, SigmoidTransform, TransformedDistribution, Uniform
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    space, model = CANDIDATES[kind]
    D = th.shape[1]
    if space == "logit":
        prior = Independent(TransformedDistribution(Uniform(torch.zeros(D), torch.ones(D)), [SigmoidTransform().inv]), 1)
    else:
        prior = Independent(Normal(torch.zeros(D), torch.ones(D)), 1)
    torch.manual_seed(seed); np.random.seed(seed)
    inf = NPE(prior=prior, density_estimator=posterior_nn(model=model, hidden_features=64, num_transforms=5),
              show_progress_bars=False)
    inf.append_simulations(torch.tensor(forward(th, lo, hi, space)), torch.tensor(X, dtype=torch.float32))
    est = inf.train(training_batch_size=256, stop_after_epochs=20, max_num_epochs=max_epochs, show_train_summary=False)
    return dict(post=inf.build_posterior(est), est=est, space=space, lo=lo, hi=hi, kind=kind)


def heldout_logprob(flow, X, th, chunk=2048):
    """Mean log posterior density of the true parameters, relative to the uniform prior (nats; 0 = prior)."""
    import torch
    lo, hi, sp = flow["lo"], flow["hi"], flow["space"]
    phi = forward(th, lo, hi, sp); out = []
    with torch.no_grad():
        for s in range(0, len(phi), chunk):
            out.append(-flow["est"].loss(torch.tensor(phi[s:s + chunk]), torch.tensor(X[s:s + chunk], dtype=torch.float32)).numpy())
    return float(np.mean(np.concatenate(out) + log_jac_u(th, lo, hi, sp)))


def draws(flows, X, n_total, seed=0):
    """(n_total, n_obs, D) posterior draws pooled over the ensemble."""
    import torch
    torch.manual_seed(seed)
    Xt = torch.tensor(np.atleast_2d(X), dtype=torch.float32); per = int(np.ceil(n_total / len(flows))); out = []
    for f in flows:
        with torch.no_grad():
            S = f["est"].sample((per,), condition=Xt).numpy()                     # no truncation needed: unbounded space
        out.append(inverse(S, f["lo"], f["hi"], f["space"]))
    A = np.concatenate(out, 0)
    return A[np.random.default_rng(seed).permutation(len(A))[:n_total]]


# ---------------- step 2: group-level change ----------------
# (kind, scale w): mu ~ N(0, w^2), tau^2 ~ InvGamma(2, (0.2 w)^2). "log" = ln(ON/OFF), "add" = ON - OFF
GROUP = {"w_GS": ("log", 0.9), "log10_sig": ("add", 0.3), "sig_slow": ("add", 0.3), "k_d": ("log", 0.15),
         "snr_S": ("add", 6.0), "chi_S": ("add", 0.5)}
GP = list(GROUP)
GP_CIRCUIT = ["w_GS", "log10_sig", "sig_slow", "k_d"]
G_W = np.array([GROUP[p][1] for p in GP]); G_IX = [gr.IX[p] for p in GP]


def delta(th_off, th_on):
    """(..., D) -> (..., len(GP)) changes."""
    out = [np.log(np.maximum(th_on[..., j], 1e-9) / np.maximum(th_off[..., j], 1e-9)) if GROUP[p][0] == "log"
           else th_on[..., j] - th_off[..., j] for p, j in zip(GP, G_IX)]
    return np.stack(out, -1)


def group_change(S_off, S_on, *, n_draws=4000, n_iter=6000, burn=1000, thin=5, seed=0, device="cpu"):
    """S_off, S_on: (draws, H, D). Returns mu, tau (kept, P) and paired full parameter vectors per kept iteration:
    th_off, th_on (kept, H, D): a posterior draw of each session with its GP parameters set to the sampled values."""
    import torch
    rng = np.random.default_rng(seed); H, P = S_off.shape[1], len(GP)
    logk = np.array([GROUP[p][0] == "log" for p in GP]); dt = torch.float64
    t = lambda v: torch.as_tensor(np.asarray(v), dtype=dt, device=device)
    h2 = (4 / ((P + 2) * n_draws)) ** (2 / (P + 4))                                # Silverman bandwidth, squared

    def prep(S):
        idx = np.empty((H, n_draws), int); C = np.empty((H, n_draws, P)); K = np.empty((H, P, P))
        for h in range(H):
            c = S[:, h][:, G_IX].astype(float); c[:, logk] = np.log(np.maximum(c[:, logk], 1e-9))
            w = np.exp(-(c[:, logk].sum(1) - c[:, logk].sum(1).min()))             # 1/theta for log parameters
            idx[h] = rng.choice(len(c), n_draws, p=w / w.sum()); c = c[idx[h]]
            m, V = c.mean(0), np.cov(c.T) + 1e-10 * np.eye(P)
            C[h] = m + np.sqrt(1 - h2) * (c - m); K[h] = h2 * V                    # shrunk centres keep the variance
        return idx, t(C), t(K)

    io, Co, Ko = prep(S_off); jn, Cn, Kn = prep(S_on); Koi, Kni = torch.linalg.inv(Ko), torch.linalg.inv(Kn)
    gen = torch.Generator(device=device).manual_seed(int(seed) + 1); ar = torch.arange(H, device=device)

    def update(C, K, Ki, target, T):
        """component index and value of one session, given that its value ~ N(target, T)."""
        L = torch.linalg.cholesky(K + torch.diag(T))
        z = torch.linalg.solve_triangular(L, (C - target[:, None]).transpose(1, 2), upper=False)
        lw = -0.5 * (z ** 2).sum(1)
        e = torch.empty(lw.shape, dtype=dt, device=device).exponential_(generator=gen).clamp_min_(1e-300)
        k = (lw - torch.log(e)).argmax(1)
        Q = Ki + torch.diag(1 / T); LQ = torch.linalg.cholesky(Q)
        b = torch.einsum("hpq,hq->hp", Ki, C[ar, k]) + target / T
        mean = torch.cholesky_solve(b[..., None], LQ)[..., 0]
        eps = torch.randn((H, P, 1), dtype=dt, device=device, generator=gen)
        return k, mean + torch.linalg.solve_triangular(LQ.transpose(1, 2), eps, upper=True)[..., 0]

    w2 = G_W ** 2; a0, b0 = 2.0, (0.2 * G_W) ** 2
    mu, t2 = np.zeros(P), (0.3 * G_W) ** 2
    xo, xn = Co.mean(1), Cn.mean(1); MU, TAU, TO, TN = [], [], [], []; hh = np.arange(H)

    def full(S, idx, k, x):
        th = S[idx[hh, k.cpu().numpy()], hh].astype(float).copy(); v = x.cpu().numpy().copy()
        v[:, logk] = np.exp(v[:, logk]); th[:, G_IX] = v
        return np.clip(th, gr.LOW, gr.HIGH)

    for it in range(n_iter):
        m, T = t(mu), t(t2)
        kn, xn = update(Cn, Kn, Kni, xo + m, T)
        ko, xo = update(Co, Ko, Koi, xn - m, T)
        D_ = (xn - xo).cpu().numpy()
        v = 1 / (H / t2 + 1 / w2); mu = v * D_.sum(0) / t2 + np.sqrt(v) * rng.standard_normal(P)
        t2 = (b0 + 0.5 * ((D_ - mu) ** 2).sum(0)) / rng.gamma(a0 + H / 2, 1.0, P)
        if it >= burn and (it - burn) % thin == 0:
            MU.append(mu); TAU.append(np.sqrt(t2)); TO.append(full(S_off, io, ko, xo)); TN.append(full(S_on, jn, kn, xn))
    return dict(mu=np.array(MU), tau=np.array(TAU), th_off=np.array(TO), th_on=np.array(TN))


def chain_ess(x):
    """Effective sample size of one chain (initial positive autocorrelations)."""
    x = np.asarray(x, float) - np.mean(x); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac = ac / ac[0]
    s = 0.0
    for k in range(1, n):
        if ac[k] <= 0.02:
            break
        s += ac[k]
    return n / (1 + 2 * s)
