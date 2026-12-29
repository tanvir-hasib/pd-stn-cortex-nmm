"""
Route fit of Phase B (notebook 15): STN-MEG coherence, delay and MEG spectrum as functions of the route to cortex.

phi (shared by all hemispheres and by OFF and ON) = hyperdirect gain w_CS, route loop gain route_g = w_it x w_tc,
thalamus->cortex gain w_tc, motor time scale, MEG signal-to-noise (dB) and exponent of the MEG background.
STN parameters come from each hemisphere's own OFF and ON posteriors (13b).

MEG gradiometer = E / U_REF_M + 10^(-snr_M/20) x 1/f^chi_M noise, E = excitatory rate of the motor node, the same source
as in the scalp model of plan v1.1. The lead field is not computed: for one source it is one gain, and snr_M absorbs it.
Sensor selection is repeated: the signal sensor competes with n_eff - 1 pure-noise sensors, with n_eff set so that the
model's chance level equals the one measured in notebook 14.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

import circuit_obs as co
import gate_r as gr
import meg_coh as mc

PHI = [("w_CS", 0.0, 3.0), ("route_g", 0.0, 1.0), ("w_tc", 0.25, 2.0), ("motor_tau", 0.45, 1.0), ("snr_M", -25.0, 10.0), ("chi_M", 0.3, 2.0)]
PN = [p[0] for p in PHI]; PLO = np.array([p[1] for p in PHI]); PHI_ = np.array([p[2] for p in PHI])
STAT = ["excess", "xexcess", "delay", "meg_beta", "meg_ap", "coh", "icoh", "stn_beta"]          # per state
COLS = [f"{s}_{m}" for m in ("OFF", "ON") for s in STAT]
KEY = ["excess_OFF", "excess_ON", "delay_OFF", "delay_ON", "meg_beta_OFF", "meg_beta_ON"]        # must be reached (F1)
FITC = KEY + ["meg_ap_OFF", "meg_ap_ON"]                                                         # used in the fit
N_SHIFT = 60
T_SIM = 122.0


def sample_phi(n, rng):
    return PLO + (PHI_ - PLO) * rng.random((n, len(PHI)))


def with_phi(th, phi):
    th = np.array(th, float); phi = np.atleast_2d(phi)
    for k in ("w_CS", "route_g", "w_tc", "motor_tau"):
        th[:, gr.IX[k]] = phi[:, PN.index(k)]
    return th


def beta_ap(x):
    """(n, N) -> beta power above 1/f (13-35 Hz) and aperiodic exponent, as site_stats in the circuit paper."""
    f, P = signal.welch(x, 1000.0, nperseg=2000, axis=-1); ap, off = co.aperiodic_fit(f, P, 2.0, 45.0)
    f1 = f[1:]; flat = np.log10(P[:, 1:]) - (off[:, None] - ap[:, None] * np.log10(f1))
    return flat[:, (f1 >= 13) & (f1 <= 35) & co.notch_mask(f1, 1000.0)].mean(-1), ap


def noise_pool(n, seed):
    """Coefficients of n unrelated signals, for the two windows. Coherence at chance does not depend on their spectrum."""
    rng = np.random.default_rng(seed); a, b = zip(*[mc.both_windows(rng.standard_normal(int(T_SIM * 1000))) for _ in range(n)])
    return np.array(a), np.array(b)


def pair_table(Xs, Ys, shifts):
    """Xs = (sel, mea) of the STN, Ys = (sel (C, S, F), mea). Tables with row 0 = observed, then the shifts."""
    return mc.shift_tables((Xs[0], Ys[0]), (Xs[1], Ys[1]), shifts)


def summarise(T, XY, rng=None):
    """T = {OFF: tables, ON: tables}. Returns the coherence statistics of STAT for both states (dict)."""
    sc = (T["OFF"]["msc_sel"] + T["ON"]["msc_sel"]) / 2; best = sc.argmax(1); r = np.arange(len(best)); out = {}
    for m, o in (("OFF", "ON"), ("ON", "OFF")):
        v = T[m]["msc"][r, best]; g = T[o]["msc_sel"].argmax(1); x = T[m]["msc"][r, g]
        out[f"excess_{m}"], out[f"xexcess_{m}"] = v[0] - v[1:].mean(), x[0] - x[1:].mean()
        out[f"coh_{m}"], out[f"icoh_{m}"] = T[m]["coh"][0, best[0]], T[m]["icoh"][0, best[0]]
        out[f"delay_{m}"] = mc.delay_ms(XY[m][0], XY[m][1][best[0]])
    return out


def pair_stats(rec, th, phi, U_REF_S, U_REF_M, B_REF, n_eff, pool, seed):
    """rec = {OFF: (uS, S, E), ON: ...} for a chunk of pairs (n, N at 1 kHz). -> (n, len(COLS))"""
    co.B_REF = B_REF; rng = np.random.default_rng(seed); n = len(phi); spec, coef = {}, {}
    for m in ("OFF", "ON"):
        uS, S, E = rec[m]; lfp = co.observe_stn(uS, S, th[m], rng, U_REF_S)
        E = E.astype(float); s = phi[:, PN.index("snr_M")]
        meg = (E - E.mean(-1, keepdims=True)) / U_REF_M + co.shaped_noise(n, E.shape[1], 1000.0, rng, chi=phi[:, PN.index("chi_M")]) * 10 ** (-s / 20)[:, None]
        N0, e = int(mc.SEG_LEN * 1000), int(mc.EDGE * 1000)
        mb, ma = beta_ap(meg[:, :N0][:, e:-e]); sb, _ = beta_ap(lfp[:, :N0][:, e:-e].astype(float))
        spec[m] = dict(meg_beta=mb, meg_ap=ma, stn_beta=sb); coef[m] = (mc.both_windows(lfp), mc.both_windows(meg))
    nseg = coef["OFF"][0][1].shape[1]; sh = mc.valid_shifts(nseg); out = np.empty((n, len(COLS)))
    for i in range(n):
        T, XY = {}, {}
        for m in ("OFF", "ON"):
            pick = rng.integers(0, len(pool[0]), n_eff - 1); X = (coef[m][0][0][i], coef[m][0][1][i])
            Y = tuple(np.concatenate([coef[m][1][w][i][None], pool[w][pick]]) for w in (0, 1))
            T[m] = pair_table(X, Y, rng.choice(sh, N_SHIFT, replace=False)); XY[m] = (X[1], Y[1])
        d = summarise(T, XY); d.update({f"{k}_{m}": spec[m][k][i] for m in spec for k in spec[m]})
        out[i] = [d[c] for c in COLS]
    return out


def choose_n_eff(target, pool, options=(1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 45), n=600, seed=0):
    """Number of independent sensors that gives the measured chance level (median |coherency| after selection)."""
    rng = np.random.default_rng(seed); P = len(pool[0]); mx = max(options); sel, coh = [], []
    for _ in range(n):
        a = rng.integers(0, P, 2); y = np.array([rng.choice(np.setdiff1d(np.arange(P), a), mx, replace=False) for _ in range(2)])
        sel.append(np.mean([(np.abs(mc.coherency(pool[0][a[k]], pool[0][y[k]])) ** 2).mean(1) for k in (0, 1)], 0))
        coh.append(np.abs(mc.coherency(pool[1][a[0]], pool[1][y[0]])).mean(1))
    sel, coh = np.array(sel), np.array(coh); r = np.arange(n)
    lv = {o: float(np.median(coh[r, sel[:, :o].argmax(1)])) for o in options}
    return min(lv, key=lambda o: abs(lv[o] - target)), lv


# ---------------- emulator of the cohort median ----------------
class Emulator:
    """Conditional median of each statistic given phi. Every simulation uses a random hemisphere, so the conditional median
    over simulations at phi is the cohort median at phi. Ensemble of small networks trained with the absolute-error loss."""

    def __init__(self, phi, Y, seed=0, members=5, epochs=400):
        import torch
        self.mu = np.median(Y, 0); self.sd = np.percentile(Y, 84, 0) - np.percentile(Y, 16, 0) + 1e-12
        rng = np.random.default_rng(seed); u = self._u(phi); Z = np.clip((Y - self.mu) / self.sd, -8, 8); self.nets, self.val = [], []
        for k in range(members):
            torch.manual_seed(seed + k); o = rng.permutation(len(u)); nv = len(u) // 8; va, tr = o[:nv], o[nv:]
            X, T, Xv, Tv = (torch.tensor(v, dtype=torch.float32) for v in (u[tr], Z[tr], u[va], Z[va]))
            net = torch.nn.Sequential(torch.nn.Linear(u.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, Y.shape[1]))
            opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); best, st, bad = 1e9, None, 0
            for ep in range(epochs):
                for b in torch.randperm(len(X)).split(256):
                    loss = (net(X[b]) - T[b]).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad(): v = float((net(Xv) - Tv).abs().mean())
                if v < best - 1e-4: best, st, bad = v, {a: b.clone() for a, b in net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= 25: break
                if bad in (8, 16): opt.param_groups[0]["lr"] *= 0.3
            net.load_state_dict(st); self.nets.append(net); self.val.append(best)

    @staticmethod
    def _u(phi):
        return 2 * (np.atleast_2d(phi) - PLO) / (PHI_ - PLO) - 1

    def __call__(self, phi):
        """-> mean over members (n, K) and their SD (n, K)"""
        import torch
        u = torch.tensor(self._u(phi), dtype=torch.float32)
        with torch.no_grad(): A = np.stack([torch.cat([n(b) for b in u.split(200_000)]).numpy() for n in self.nets])
        return A.mean(0) * self.sd + self.mu, A.std(0) * self.sd


def cohort(Y, pat, seed=0, n=2000):
    """Cohort medians, their bootstrap covariance (patients resampled) and 95% intervals. Y (H, K)."""
    rng = np.random.default_rng(seed); G = [np.where(pat == u)[0] for u in np.unique(pat)]
    B = np.array([np.median(Y[np.concatenate([G[i] for i in rng.integers(0, len(G), len(G))])], 0) for _ in range(n)])
    C = np.cov(B.T); D = np.diag(np.diag(C))
    return np.median(Y, 0), 0.8 * C + 0.2 * D, np.percentile(B, [2.5, 97.5], 0)


def posterior(m, sd, t, C, rng, n=20000):
    """Importance sampling from the prior: m, sd = emulator at prior points; t, C = observed medians and covariance.
    Returns indices of posterior draws, the log likelihood and the effective sample size."""
    V = C + np.diag((sd ** 2).mean(0)); L = np.linalg.cholesky(V)
    ll = -0.5 * (np.linalg.solve(L, (t - m).T) ** 2).sum(0); w = np.exp(ll - ll.max()); w /= w.sum()
    return rng.choice(len(w), n, p=w), ll, float(1 / (w ** 2).sum())
