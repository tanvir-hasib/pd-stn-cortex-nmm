"""
Whole-brain model with the fitted STN-GPe module from pd-stn-circuit-sbi (v5.1).

Cortex: Wilson-Cowan nodes on a structural connectome, as in nmm.py.
Basal ganglia: the v5.1 STN-GPe equations, copied from pd-stn-circuit-sbi
(notebooks/pd_stn_circuit_sbi.py, simulate_circuit):

  uS = w_CS * (cortex -> STN, 5.5 ms chain) - w_GS * exp(U) * (G[GS chain] - B_G)
  uG = w_SG * (S[SG chain] - B_S) - w_GG * (G[GG chain] - B_G)
  tau_S dS/dt = F(uS; M_S, B_S) - S,   tau_G dG/dt = F(uG; M_G, B_G) - G
  F(x) = M / (1 + (M/B - 1) exp(-4x/M))   (Nevado-Holgado; F(0) = B)
  delays: 3-stage gamma chains, SG 6 ms, GS 6 ms, GG 4 ms (all x k_d), CS 5.5 ms, SC 20 ms
  BG time constants x k_d; U = slow Ornstein-Uhlenbeck gain fluctuation (tau 0.5 s, beta bursts)
  noise on S and G: sig / tau

Fitted values (group medians of the ds004998 MedOff fits, 34 hemispheres inside the model's reach):
w_GS 1.68, w_CS 1.35, sig 10**-0.267 = 0.54, k_d 0.854, sig_slow 0.305.
Levodopa: w_GS x 0.76 (bias-corrected population estimate, 90% CI 0.71-0.82).

What is NOT carried over (and why): the v5.1 cortex is a 2-population rate model with its own w_TC and
g_ctx; here the cortex is Wilson-Cowan, so the STN -> cortex weight is a new parameter (w_bc) that must be
calibrated, and cortical rate is mapped to spikes/s as 100 x E (WC rate 1 = 100 spikes/s, as M_E = 100).
Both couplings are AC: cortex -> STN loses its slow mean (0.5 s), STN -> cortex loses fluctuations below ~3 Hz
(50 ms), so the slow gain wander and mean-rate changes of the BG do not move the cortical operating point; beta passes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nmm import Backend, Network, _sig_wc

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

FITTED_OFF = dict(w_gs=1.679, w_cs=1.352, sig_bg=0.541, k_d=0.854, sig_slow=0.305)
LEVODOPA_WGS_FACTOR = 0.76          # 90% CI 0.71-0.82


@dataclass
class ParamsV51:
    # Wilson-Cowan cortex (same defaults as nmm.Params)
    c_ee: float = 16.0
    c_ei: float = 12.0
    c_ie: float = 15.0
    c_ii: float = 3.0
    a_e: float = 1.3
    th_e: float = 4.0
    a_i: float = 2.0
    th_i: float = 3.7
    r: float = 1.0
    tau_e: float = 0.045
    tau_i: float = 0.045
    P: float = 1.97
    Q: float = 0.0
    sigma: float = 0.003
    ei_gain: float = 1.0
    motor_tau_scale: float = 1.0    # <1 makes motor nodes faster: 0.45 moves their resonance from ~9 to ~20 Hz (Rolandic beta)
    G: float = 0.5
    velocity: float = 6.0

    # STN-GPe, v5.1 constants
    tau_S0: float = 6e-3
    tau_G0: float = 14e-3
    M_S: float = 300.0
    B_S: float = 17.0
    M_G: float = 400.0
    B_G: float = 75.0
    w_sg: float = 4.87
    w_gg: float = 0.53
    d_sg: float = 6e-3
    d_gs: float = 6e-3
    d_gg: float = 4e-3
    d_cs: float = 5.5e-3
    d_sc: float = 20e-3
    tau_slow: float = 0.5
    # v5.1 fitted (MedOff medians)
    w_gs: float = FITTED_OFF["w_gs"]
    w_cs: float = FITTED_OFF["w_cs"]
    sig_bg: float = FITTED_OFF["sig_bg"]
    k_d: float = FITTED_OFF["k_d"]
    sig_slow: float = FITTED_OFF["sig_slow"]
    loop_gain: float = 1.0          # multiplies w_gs only (1 = MedOff median, 0.76 = levodopa ON)

    # coupling to the Wilson-Cowan cortex (new, to calibrate)
    w_bc: float = 0.0               # STN -> motor cortex
    bg_scale: float = 10.0          # spikes/s of STN fluctuation that equal one unit of WC input
    hp_tau: float = 0.5             # s, AC coupling of cortex -> STN (removes the slow mean)
    hp_tau_bc: float = 0.05         # s, STN -> cortex: removes STN fluctuations below ~3 Hz (slow gain wander), passes beta
    ctx_rate_scale: float = 100.0   # WC rate -> spikes/s


def _F(x, M, B, xp):
    return M / (1.0 + (M - B) / B * xp.exp(-4.0 * x / M))


def _stack(xp, arrs, axis):
    if xp.name == "torch":
        return torch.stack(arrs, dim=axis)
    return np.stack(arrs, axis=axis)


def simulate_v51(net: Network, p: ParamsV51, overrides: dict | None = None, *, B: int = 1,
                 T: float = 5.0, dt: float = 2e-4, fs_out: float = 250.0, backend: Backend | None = None,
                 transient: float = 2.0, bg_on: bool = True, delta16: bool = False, host_chunk_s: float = 10.0):
    """
    Stochastic Heun. Returns dict with 'E' (B, N, n_out), 'S' and 'G' (B, n_out) in spikes/s, 'fs'.
    overrides: {name: array (B,)} for any ParamsV51 field except velocity and the delays.

    delta16=True is for long simulation banks: cortical output is copied to host memory every host_chunk_s
    seconds and stored as float16 deviations from the state at the end of the transient ('E16', plus 'E0' of
    shape (B, N)), so neither GPU nor host memory holds a float32 (B, N, n_out) array. The dynamics are identical;
    only storage changes (rounding error < 1e-4, about -55 dB relative to the cortical signal).
    """
    xp = backend or Backend("auto")
    ov = overrides or {}

    def par(name):
        v = np.asarray(ov.get(name, getattr(p, name)), dtype=np.float32)
        if v.ndim == 0:
            return float(v)
        assert v.shape == (B,), f"{name}: expected ({B},), got {v.shape}"
        return xp.asarray(v)[:, None]

    def pb(name):
        v = par(name)
        return v if isinstance(v, float) else v[:, 0]

    def as_b(v):                                       # scalar or (B,) -> (B,)
        return v if not isinstance(v, float) else xp.zeros((B,)) + v

    N = net.N
    W = xp.asarray(net.W)
    motor = np.zeros(N, np.float32); motor[net.motor] = 1.0
    motor = xp.asarray(motor)
    motor_w = motor / max(1.0, float(len(net.motor)))

    for k in ("velocity", "d_sg", "d_gs", "d_gg", "d_cs", "d_sc"):
        if np.ndim(ov.get(k, 0.0)) != 0:
            raise ValueError(f"{k} cannot vary within a batch")
    D = np.maximum(np.rint(net.lengths_m / p.velocity / dt).astype(np.int64), 1)
    L = int(D.max(initial=1)) + 1
    D_idx, node_idx = xp.asindex(D), xp.asindex(np.arange(N))

    # cortex
    c_ee, c_ei, c_ie, c_ii = par("c_ee"), par("c_ei"), par("c_ie"), par("c_ii")
    a_e, th_e, a_i, th_i, r = par("a_e"), par("th_e"), par("a_i"), par("th_i"), par("r")
    tau_e, tau_i, Pd, Q = par("tau_e"), par("tau_i"), par("P"), par("Q")
    sigma, ei_gain, Gc = par("sigma"), par("ei_gain"), par("G")
    c_ei_node = c_ei * (1.0 + (ei_gain - 1.0) * motor)
    mts = par("motor_tau_scale")
    tau_e = tau_e * (1.0 + (mts - 1.0) * motor)                  # uniform time scaling: same bifurcation, faster rhythm
    tau_i = tau_i * (1.0 + (mts - 1.0) * motor)

    # basal ganglia
    kd = as_b(pb("k_d"))
    tau_S, tau_G = p.tau_S0 * kd, p.tau_G0 * kd
    K = 3.0
    kr = _stack(xp, [K / (p.d_sg * kd), K / (p.d_gs * kd), K / (p.d_gg * kd),
                     as_b(K / p.d_cs), as_b(K / p.d_sc)], 1)[:, :, None]          # (B, 5, 1)
    w_gs = pb("w_gs") * pb("loop_gain")
    w_cs, w_bc = pb("w_cs"), par("w_bc")
    w_sg, w_gg = p.w_sg, p.w_gg
    gS, gG = pb("sig_bg") / tau_S, pb("sig_bg") / tau_G
    gU = pb("sig_slow") * math.sqrt(2.0 / p.tau_slow)
    bg_scale, hp, hp_bc, rs = p.bg_scale, p.hp_tau, p.hp_tau_bc, p.ctx_rate_scale

    # state
    E = xp.zeros((B, N)) + 0.05
    I = xp.zeros((B, N)) + 0.05
    bufE = xp.zeros((B, L, N)) + 0.05
    S = xp.zeros((B,)) + p.B_S
    Gp = xp.zeros((B,)) + p.B_G
    U = xp.zeros((B,))
    c0 = rs * 0.05
    Z = _stack(xp, [as_b(p.B_S), as_b(p.B_G), as_b(p.B_G), as_b(c0), as_b(p.B_S)], 1)[:, :, None] * xp.asarray(np.ones((1, 1, 3), np.float32))
    m_c = xp.zeros((B,)) + c0            # slow mean of delayed cortical drive (AC coupling into STN)
    m_s = xp.zeros((B,)) + p.B_S         # slow mean of delayed STN rate (AC coupling into cortex)

    n_tr = int(round(transient / dt)); n_tot = n_tr + int(round(T / dt))
    every = int(round(1.0 / (fs_out * dt))); n_out = (n_tot - n_tr) // every
    outS, outG = xp.zeros((B, n_out)), xp.zeros((B, n_out))
    if delta16:
        nc = max(1, min(n_out, int(round(host_chunk_s * fs_out))))
        outE = xp.zeros((B, N, nc))
        hostE = np.empty((B, N, n_out), np.float16)
        E0 = None
    else:
        outE = xp.zeros((B, N, n_out))
    sq = math.sqrt(dt)
    noisy_e = not (isinstance(sigma, float) and sigma == 0.0)

    def deriv(E, I, S, Gp, Z, U, rp):
        if N > 1:
            net_in = Gc * xp.einsum("ij,bij->bi", W, bufE[:, (rp - D_idx) % L, node_idx[None, :]])
        else:
            net_in = 0.0
        bg_in = (w_bc * ((Z[:, 4, 2] - m_s) / bg_scale)[:, None] * motor) if bg_on else 0.0
        x_e = c_ee * E - c_ei_node * I + Pd + net_in + bg_in
        x_i = c_ie * E - c_ii * I + Q
        dE = (-E + (1.0 - r * E) * _sig_wc(x_e, a_e, th_e, xp)) / tau_e
        dI = (-I + (1.0 - r * I) * _sig_wc(x_i, a_i, th_i, xp)) / tau_i
        if not bg_on:
            return dE, dI, 0.0, 0.0, 0.0, 0.0
        uS = w_cs * (Z[:, 3, 2] - m_c) - w_gs * xp.exp(U) * (Z[:, 1, 2] - p.B_G)
        uG = w_sg * (Z[:, 0, 2] - p.B_S) - w_gg * (Z[:, 2, 2] - p.B_G)
        dS = (_F(uS, p.M_S, p.B_S, xp) - S) / tau_S
        dG = (_F(uG, p.M_G, p.B_G, xp) - Gp) / tau_G
        ctx = rs * (E * motor_w).sum(-1)
        src = _stack(xp, [S, Gp, Gp, ctx, S], 1)[:, :, None]                       # (B, 5, 1)
        inp = _stack(xp, [src[:, :, 0], Z[:, :, 0], Z[:, :, 1]], 2)                 # chain stage k is fed by stage k-1
        dZ = kr * (inp - Z)
        dU = -U / p.tau_slow
        return dE, dI, dS, dG, dZ, dU

    j = 0
    for t in range(n_tot):
        ptr, nxt = t % L, (t + 1) % L
        if bg_on:
            m_c = m_c + dt / hp * (Z[:, 3, 2] - m_c)
            m_s = m_s + dt / hp_bc * (Z[:, 4, 2] - m_s)
            nS, nG, nU = sq * gS * xp.randn((B,)), sq * gG * xp.randn((B,)), sq * gU * xp.randn((B,))
        nE = sq * sigma * xp.randn((B, N)) / tau_e if noisy_e else 0.0

        d1 = deriv(E, I, S, Gp, Z, U, ptr)
        Ep, Ip = E + dt * d1[0] + nE, I + dt * d1[1]
        if bg_on:
            Sp, Gpp, Zp, Up = S + dt * d1[2] + nS, Gp + dt * d1[3] + nG, Z + dt * d1[4], U + dt * d1[5] + nU
        else:
            Sp, Gpp, Zp, Up = S, Gp, Z, U
        d2 = deriv(Ep, Ip, Sp, Gpp, Zp, Up, nxt)
        E = E + 0.5 * dt * (d1[0] + d2[0]) + nE
        I = I + 0.5 * dt * (d1[1] + d2[1])
        if bg_on:
            S = S + 0.5 * dt * (d1[2] + d2[2]) + nS
            Gp = Gp + 0.5 * dt * (d1[3] + d2[3]) + nG
            Z = Z + 0.5 * dt * (d1[4] + d2[4])
            U = U + 0.5 * dt * (d1[5] + d2[5]) + nU
        bufE[:, nxt, :] = E

        if t >= n_tr and (t - n_tr) % every == 0 and j < n_out:
            if delta16:
                if E0 is None:
                    E0 = E.clone() if xp.name == "torch" else E.copy()
                c = j % nc
                outE[:, :, c] = E - E0
                if c == nc - 1 or j == n_out - 1:
                    j0 = j - c
                    hostE[:, :, j0:j + 1] = xp.to_numpy(outE[:, :, :c + 1]).astype(np.float16)
            else:
                outE[:, :, j] = E
            outS[:, j] = S; outG[:, j] = Gp
            j += 1

    xp.sync()
    if delta16:
        return {"E16": hostE, "E0": xp.to_numpy(E0), "S": xp.to_numpy(outS), "G": xp.to_numpy(outG), "fs": fs_out}
    return {"E": xp.to_numpy(outE), "S": xp.to_numpy(outS), "G": xp.to_numpy(outG), "fs": fs_out}


# --------------------------------------------------------------------------
# HCP connectome (ENIGMA Toolbox, DK-68)
# --------------------------------------------------------------------------
def load_hcp_dk68(data_dir, roi_names):
    """
    HCP structural connectome on the 68 Desikan-Killiany regions, from the ENIGMA Toolbox
    (strucMatrix_ctx.csv / strucLabels_ctx.csv). Reordered to roi_names ('precentral-lh' style).
    """
    from pathlib import Path
    data_dir = Path(data_dir)
    M = np.loadtxt(data_dir / "hcp_strucMatrix_ctx.csv", delimiter=",")
    lab = np.loadtxt(data_dir / "hcp_strucLabels_ctx.csv", delimiter=",", dtype=str)
    lab = [s.strip() for s in np.atleast_1d(lab).ravel()]
    to_ours = {f"{'L' if n.endswith('-lh') else 'R'}_{n[:-3]}": n for n in roi_names}
    order = [lab.index(k) for k in to_ours]          # ENIGMA index for each of our regions, in our order
    return M[np.ix_(order, order)]


def network_from_connectome(W_raw, xyz_m, names, motor_names, length_factor=1.5):
    """Structural weights normalised to mean row sum 1; tract length = straight-line distance x factor."""
    W = np.array(W_raw, float)
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    W /= W.sum(1).mean()
    Dm = np.linalg.norm(xyz_m[:, None] - xyz_m[None], axis=-1)
    return Network(W=W, lengths_m=Dm * length_factor, motor=[names.index(m) for m in motor_names])
