"""
Model v2 (plan v2.0): basal ganglia-thalamo-cortical loop around the fitted v5.1 STN-GPe core.

Everything in nmm_v51.simulate_v51 is kept, term for term. Added, in the same formalism (Nevado-Holgado
sigmoid F with F(0) = B, inputs written as deviations from baseline, 3-stage gamma-chain delays, additive
noise sig/tau):

  striatum D1 (direct)   uD1 = w_cd1 (1 + eps_d1 da) (ctx[CD] - m_cd) + h_d1 da
  striatum D2 (indirect) uD2 = w_cd2 (1 - eps_d2 da) (ctx[CD] - m_cd) - h_d2 da
  GPe (extra term)       uG += -w_d2g (D2[D2G] - B_D2)
  GPi                    uI  = -w_d1i (D1[D1I] - B_D1) + w_si (S[SI] - B_S) - w_gi (G[GI] - B_G)
  thalamus (VL)          uT  = -w_it (I[IT] - B_I) + w_ct (ctx[CT] - m_ct)
  motor cortex input     w_tc (T[TC] - m_t) / th_scale     (+ the v1.1 STN shortcut w_bc, normally 0 in v2)

Because every input is a deviation from its baseline (or AC-coupled for cortical drive), each nucleus sits at
its baseline rate B when nothing fluctuates, so the extra nuclei do not move the STN-GPe operating point unless
dopamine is given a tonic effect (h_d1, h_d2 > 0). That is deliberate: Phase A asks whether STN beta survives the
extra loops; operating-point shifts are refitted in Gate R.

Dopamine: da = 0 (OFF) or 1 (ON). loop_gain (x w_GS, 0.76 for levodopa in v5.1) is kept as the v5.1 levodopa
effect; eps_d1/eps_d2 (gain) and h_d1/h_d2 (tonic, spikes-per-second units of input) are the striatal effects,
all 0 by default so that da = 1 changes nothing until Gate R estimates them.

Starting values for the new constants are order-of-magnitude choices (striatal projection neurons fire at a few
spikes/s, GPi tonically at tens of spikes/s, VL thalamus at 10-20 spikes/s; inter-nuclear delays of a few ms).
They are not fitted values and are not attributed to any one paper; Gate R fits what matters.

Noise of the four new nuclei uses its own random stream (seed2), so with every new coupling at zero the STN,
GPe and cortex reproduce simulate_v51 sample for sample with the same backend seed (Phase A check A1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from nmm import Backend, Network, _sig_wc
from nmm_v51 import ParamsV51, _F, _stack

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

# chain channels: (name, source, delay field)
CHANNELS = [("SG", "S", "d_sg"), ("GS", "G", "d_gs"), ("GG", "G", "d_gg"), ("CS", "C", "d_cs"), ("SC", "S", "d_sc"),
            ("CD", "C", "d_cd"), ("D2G", "D2", "d_d2g"), ("D1I", "D1", "d_d1i"), ("SI", "S", "d_si"),
            ("GI", "G", "d_gi"), ("IT", "I", "d_it"), ("TC", "T", "d_tc"), ("CT", "C", "d_ct")]
CH = {c[0]: i for i, c in enumerate(CHANNELS)}
SCALED = {"SG", "GS", "GG"}          # v5.1 BG-internal delays are multiplied by k_d; the new ones are not
NEW_COUPLINGS = ("w_cd1", "w_cd2", "w_d2g", "w_d1i", "w_si", "w_gi", "w_it", "w_ct", "w_tc")


@dataclass
class ParamsBGTC(ParamsV51):
    w_bc: float = 0.0                # v1.1 STN -> cortex shortcut; off in v2

    # striatum (D1, D2): low baseline, low ceiling
    tau_D: float = 8e-3
    M_D: float = 65.0
    B_D1: float = 2.0
    B_D2: float = 2.0
    # GPi
    tau_I: float = 14e-3
    M_I: float = 400.0
    B_I: float = 80.0
    # thalamus (VL)
    tau_T: float = 10e-3
    M_T: float = 300.0
    B_T: float = 15.0
    sig_new: float = 0.2             # noise on GPi and thalamus (at 0.541, thalamic noise swamps the GPi beta it relays)
    sig_d: float = 0.1               # noise on D1, D2 (smaller: a 2-spikes/s population; SD about 0.8 spikes/s)

    # delays (s)
    d_cd: float = 5.5e-3
    d_d2g: float = 5e-3
    d_d1i: float = 5e-3
    d_si: float = 6e-3
    d_gi: float = 3e-3
    d_it: float = 5e-3
    d_tc: float = 3e-3
    d_ct: float = 8e-3

    # couplings (starting values; the reference setting of notebook 12)
    w_cd1: float = 1.0
    w_cd2: float = 1.0
    w_d2g: float = 1.0
    w_d1i: float = 1.0
    w_si: float = 3.0
    w_gi: float = 0.5
    w_it: float = 2.0
    w_ct: float = 0.5
    w_tc: float = 1.0
    th_scale: float = 10.0           # spikes/s of thalamic fluctuation that equal one unit of WC input

    # dopamine
    da: float = 0.0
    eps_d1: float = 0.0
    eps_d2: float = 0.0
    h_d1: float = 0.0
    h_d2: float = 0.0


def zero_new(p: ParamsBGTC) -> ParamsBGTC:
    """Copy of p with every new coupling at zero (and the v1.1 shortcut kept as is)."""
    q = ParamsBGTC(**{f.name: getattr(p, f.name) for f in fields(p)})
    for k in NEW_COUPLINGS:
        setattr(q, k, 0.0)
    return q


def params_from_v51(p51: ParamsV51, **kw) -> ParamsBGTC:
    q = ParamsBGTC(**{f.name: getattr(p51, f.name) for f in fields(ParamsV51)})
    for k, v in kw.items():
        setattr(q, k, v)
    return q


def simulate_bgtc(net: Network, p: ParamsBGTC, overrides: dict | None = None, *, B: int = 1,
                  T: float = 5.0, dt: float = 2e-4, fs_out: float = 250.0, backend: Backend | None = None,
                  transient: float = 2.0, seed2: int = 12345, record_bg: bool = True, noise_index=None):
    """
    Stochastic Heun, as simulate_v51. Returns 'E' (B, N, n_out); 'S', 'G', 'D1', 'D2', 'I', 'T' (B, n_out)
    in spikes/s; 'fs'. overrides: {name: array (B,)} for any field except velocity and the delays.

    noise_index: optional int array (B,). Batch members with the same index receive identical noise, so
    conditions laid side by side in one batch are paired exactly (seed k of condition A and seed k of
    condition B see the same noise). None draws independent noise per member, exactly as simulate_v51.
    """
    xp = backend or Backend("auto")
    ov = overrides or {}
    if xp.name == "torch":
        gen2 = torch.Generator(device=xp.device).manual_seed(int(seed2))
        randn2 = lambda shape: torch.randn(shape, generator=gen2, dtype=xp.dtype, device=xp.device)
    else:
        rng2 = np.random.default_rng(int(seed2))
        randn2 = lambda shape: rng2.standard_normal(shape, dtype=np.float32)

    if noise_index is None:
        nB, gather = B, (lambda a: a)
    else:
        ni = np.asarray(noise_index, np.int64)
        assert ni.shape == (B,) and ni.min() >= 0
        nB, idx = int(ni.max()) + 1, xp.asindex(ni)
        gather = lambda a: a[idx]
    rn = lambda *shape: gather(xp.randn((nB,) + shape))
    rn2 = lambda: randn2((nB, 4))[idx] if noise_index is not None else randn2((B, 4))

    def par(name):
        v = np.asarray(ov.get(name, getattr(p, name)), dtype=np.float32)
        if v.ndim == 0:
            return float(v)
        assert v.shape == (B,), f"{name}: expected ({B},), got {v.shape}"
        return xp.asarray(v)[:, None]

    def pb(name):
        v = par(name)
        return v if isinstance(v, float) else v[:, 0]

    def as_b(v):
        return v if not isinstance(v, float) else xp.zeros((B,)) + v

    N = net.N
    W = xp.asarray(net.W)
    motor = np.zeros(N, np.float32); motor[net.motor] = 1.0
    motor = xp.asarray(motor)
    motor_w = motor / max(1.0, float(len(net.motor)))

    for k in ["velocity"] + [c[2] for c in CHANNELS]:
        if np.ndim(ov.get(k, 0.0)) != 0:
            raise ValueError(f"{k} cannot vary within a batch")
    D = np.maximum(np.rint(net.lengths_m / p.velocity / dt).astype(np.int64), 1)
    L = int(D.max(initial=1)) + 1
    D_idx, node_idx = xp.asindex(D), xp.asindex(np.arange(N))

    # cortex (identical to v5.1)
    c_ee, c_ei, c_ie, c_ii = par("c_ee"), par("c_ei"), par("c_ie"), par("c_ii")
    a_e, th_e, a_i, th_i, r = par("a_e"), par("th_e"), par("a_i"), par("th_i"), par("r")
    tau_e, tau_i, Pd, Q = par("tau_e"), par("tau_i"), par("P"), par("Q")
    sigma, ei_gain, Gc = par("sigma"), par("ei_gain"), par("G")
    c_ei_node = c_ei * (1.0 + (ei_gain - 1.0) * motor)
    mts = par("motor_tau_scale")
    tau_e = tau_e * (1.0 + (mts - 1.0) * motor)
    tau_i = tau_i * (1.0 + (mts - 1.0) * motor)

    # basal ganglia core (identical to v5.1)
    kd = as_b(pb("k_d"))
    tau_S, tau_G = p.tau_S0 * kd, p.tau_G0 * kd
    K = 3.0
    rates = []
    for name, _, dfield in CHANNELS:
        d = getattr(p, dfield)
        rates.append(K / (d * kd) if name in SCALED else as_b(K / d))
    kr = _stack(xp, rates, 1)[:, :, None]                                       # (B, 13, 1)
    w_gs = pb("w_gs") * pb("loop_gain")
    w_cs, w_bc = pb("w_cs"), par("w_bc")
    w_sg, w_gg = p.w_sg, p.w_gg
    gS, gG = pb("sig_bg") / tau_S, pb("sig_bg") / tau_G
    gU = pb("sig_slow") * math.sqrt(2.0 / p.tau_slow)
    bg_scale, hp, hp_bc, rs = p.bg_scale, p.hp_tau, p.hp_tau_bc, p.ctx_rate_scale

    # new nuclei
    da = pb("da")
    w_cd1 = pb("w_cd1") * (1.0 + pb("eps_d1") * da)
    w_cd2 = pb("w_cd2") * (1.0 - pb("eps_d2") * da)
    h1, h2 = pb("h_d1") * da, pb("h_d2") * da
    w_d2g, w_d1i, w_si, w_gi = pb("w_d2g"), pb("w_d1i"), pb("w_si"), pb("w_gi")
    w_it, w_ct, w_tc = pb("w_it"), pb("w_ct"), par("w_tc")
    tD, tI, tT = p.tau_D, p.tau_I, p.tau_T
    gN = pb("sig_new")
    gD, gI, gT = pb("sig_d") / tD, gN / tI, gN / tT
    th_scale = p.th_scale

    # state
    E = xp.zeros((B, N)) + 0.05
    I = xp.zeros((B, N)) + 0.05
    bufE = xp.zeros((B, L, N)) + 0.05
    S = xp.zeros((B,)) + p.B_S
    Gp = xp.zeros((B,)) + p.B_G
    U = xp.zeros((B,))
    D1 = xp.zeros((B,)) + p.B_D1
    D2 = xp.zeros((B,)) + p.B_D2
    GI = xp.zeros((B,)) + p.B_I
    TH = xp.zeros((B,)) + p.B_T
    c0 = rs * 0.05
    base = {"S": p.B_S, "G": p.B_G, "C": c0, "D1": p.B_D1, "D2": p.B_D2, "I": p.B_I, "T": p.B_T}
    Z = _stack(xp, [as_b(base[c[1]]) for c in CHANNELS], 1)[:, :, None] * xp.asarray(np.ones((1, 1, 3), np.float32))
    m_c = xp.zeros((B,)) + c0
    m_s = xp.zeros((B,)) + p.B_S
    m_cd = xp.zeros((B,)) + c0
    m_ct = xp.zeros((B,)) + c0
    m_t = xp.zeros((B,)) + p.B_T

    n_tr = int(round(transient / dt)); n_tot = n_tr + int(round(T / dt))
    every = int(round(1.0 / (fs_out * dt))); n_out = (n_tot - n_tr) // every
    names_out = ["S", "G"] + (["D1", "D2", "I", "T"] if record_bg else [])
    out = {k: xp.zeros((B, n_out)) for k in names_out}
    outE = xp.zeros((B, N, n_out))
    sq = math.sqrt(dt)
    noisy_e = not (isinstance(sigma, float) and sigma == 0.0)
    c = CH

    def deriv(E, I, S, Gp, Z, U, D1, D2, GI, TH, rp):
        if N > 1:
            net_in = Gc * xp.einsum("ij,bij->bi", W, bufE[:, (rp - D_idx) % L, node_idx[None, :]])
        else:
            net_in = 0.0
        bg_in = (w_bc * ((Z[:, c["SC"], 2] - m_s) / bg_scale)[:, None] * motor
                 + w_tc * ((Z[:, c["TC"], 2] - m_t) / th_scale)[:, None] * motor)
        x_e = c_ee * E - c_ei_node * I + Pd + net_in + bg_in
        x_i = c_ie * E - c_ii * I + Q
        dE = (-E + (1.0 - r * E) * _sig_wc(x_e, a_e, th_e, xp)) / tau_e
        dI = (-I + (1.0 - r * I) * _sig_wc(x_i, a_i, th_i, xp)) / tau_i
        uS = w_cs * (Z[:, c["CS"], 2] - m_c) - w_gs * xp.exp(U) * (Z[:, c["GS"], 2] - p.B_G)
        uG = (w_sg * (Z[:, c["SG"], 2] - p.B_S) - w_gg * (Z[:, c["GG"], 2] - p.B_G)
              - w_d2g * (Z[:, c["D2G"], 2] - p.B_D2))
        cd = Z[:, c["CD"], 2] - m_cd
        uD1 = w_cd1 * cd + h1
        uD2 = w_cd2 * cd - h2
        uI = (-w_d1i * (Z[:, c["D1I"], 2] - p.B_D1) + w_si * (Z[:, c["SI"], 2] - p.B_S)
              - w_gi * (Z[:, c["GI"], 2] - p.B_G))
        uT = -w_it * (Z[:, c["IT"], 2] - p.B_I) + w_ct * (Z[:, c["CT"], 2] - m_ct)
        dS = (_F(uS, p.M_S, p.B_S, xp) - S) / tau_S
        dG = (_F(uG, p.M_G, p.B_G, xp) - Gp) / tau_G
        dD1 = (_F(uD1, p.M_D, p.B_D1, xp) - D1) / tD
        dD2 = (_F(uD2, p.M_D, p.B_D2, xp) - D2) / tD
        dGI = (_F(uI, p.M_I, p.B_I, xp) - GI) / tI
        dTH = (_F(uT, p.M_T, p.B_T, xp) - TH) / tT
        ctx = rs * (E * motor_w).sum(-1)
        srcs = {"S": S, "G": Gp, "C": ctx, "D1": D1, "D2": D2, "I": GI, "T": TH}
        src = _stack(xp, [srcs[ch[1]] for ch in CHANNELS], 1)
        inp = _stack(xp, [src, Z[:, :, 0], Z[:, :, 1]], 2)
        dZ = kr * (inp - Z)
        dU = -U / p.tau_slow
        return dE, dI, dS, dG, dZ, dU, dD1, dD2, dGI, dTH

    j = 0
    for t in range(n_tot):
        ptr, nxt = t % L, (t + 1) % L
        m_c = m_c + dt / hp * (Z[:, c["CS"], 2] - m_c)
        m_s = m_s + dt / hp_bc * (Z[:, c["SC"], 2] - m_s)
        m_cd = m_cd + dt / hp * (Z[:, c["CD"], 2] - m_cd)
        m_ct = m_ct + dt / hp * (Z[:, c["CT"], 2] - m_ct)
        m_t = m_t + dt / hp_bc * (Z[:, c["TC"], 2] - m_t)
        # main stream: same draws, same order as simulate_v51
        nS, nG, nU = sq * gS * rn(), sq * gG * rn(), sq * gU * rn()
        nE = sq * sigma * rn(N) / tau_e if noisy_e else 0.0
        n2 = rn2()
        nD1, nD2, nGI, nTH = sq * gD * n2[:, 0], sq * gD * n2[:, 1], sq * gI * n2[:, 2], sq * gT * n2[:, 3]

        d1 = deriv(E, I, S, Gp, Z, U, D1, D2, GI, TH, ptr)
        pred = (E + dt * d1[0] + nE, I + dt * d1[1], S + dt * d1[2] + nS, Gp + dt * d1[3] + nG,
                Z + dt * d1[4], U + dt * d1[5] + nU, D1 + dt * d1[6] + nD1, D2 + dt * d1[7] + nD2,
                GI + dt * d1[8] + nGI, TH + dt * d1[9] + nTH)
        d2 = deriv(*pred, nxt)
        E = E + 0.5 * dt * (d1[0] + d2[0]) + nE
        I = I + 0.5 * dt * (d1[1] + d2[1])
        S = S + 0.5 * dt * (d1[2] + d2[2]) + nS
        Gp = Gp + 0.5 * dt * (d1[3] + d2[3]) + nG
        Z = Z + 0.5 * dt * (d1[4] + d2[4])
        U = U + 0.5 * dt * (d1[5] + d2[5]) + nU
        D1 = D1 + 0.5 * dt * (d1[6] + d2[6]) + nD1
        D2 = D2 + 0.5 * dt * (d1[7] + d2[7]) + nD2
        GI = GI + 0.5 * dt * (d1[8] + d2[8]) + nGI
        TH = TH + 0.5 * dt * (d1[9] + d2[9]) + nTH
        bufE[:, nxt, :] = E

        if t >= n_tr and (t - n_tr) % every == 0 and j < n_out:
            outE[:, :, j] = E
            out["S"][:, j] = S; out["G"][:, j] = Gp
            if record_bg:
                out["D1"][:, j] = D1; out["D2"][:, j] = D2; out["I"][:, j] = GI; out["T"][:, j] = TH
            j += 1

    xp.sync()
    res = {k: xp.to_numpy(v) for k, v in out.items()}
    res["E"] = xp.to_numpy(outE)
    res["fs"] = fs_out
    return res
