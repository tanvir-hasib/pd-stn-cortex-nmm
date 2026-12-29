"""
Fast GPU simulator of model v2 for one motor node (Gate R banks).

Same equations, constants, initial state and integration order as bgtc.simulate_bgtc with a single-node
network (net_in = 0); checked against it sample for sample with the noise switched off (notebook 13, R0).
Differences, all for speed: one state tensor, the integration loop captured as CUDA graphs (as in the circuit
paper's simulate_circuit), and recordings averaged over each output sample (anti-aliasing, as the circuit paper
does) instead of point samples.

Records at 1/rec_dt (default 1 kHz):
  uS  summed synaptic input to STN, w_CS (ctx - m_c) - w_GS e^U (G - B_G)   (the circuit paper's LFP field proxy)
  S   STN rate (spikes/s), E motor cortex Wilson-Cowan rate, T thalamic rate.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from bgtc import ParamsBGTC, CHANNELS, SCALED

NC = len(CHANNELS)
ROW = dict(E=0, I=1, S=2, G=3, U=4, D1=5, D2=6, GI=7, TH=8)
Z0 = 9                                   # chain k, stage j -> row Z0 + 3k + j
M0 = Z0 + 3 * NC                         # slow means: m_c, m_s, m_cd, m_ct, m_t
NROW = M0 + 5
NOISY = [ROW[k] for k in ("E", "S", "G", "U", "D1", "D2", "GI", "TH")]
CH = {c[0]: i for i, c in enumerate(CHANNELS)}
SRC_ROW = {"S": ROW["S"], "G": ROW["G"], "D1": ROW["D1"], "D2": ROW["D2"], "I": ROW["GI"], "T": ROW["TH"]}


def _sig_wc(x, a, th):
    return 1.0 / (1.0 + torch.exp(-a * (x - th))) - 1.0 / (1.0 + math.exp(a * th))


def _F(x, M, B):
    return M / (1.0 + (M - B) / B * torch.exp(-4.0 * x / M))


def simulate_fast(p: ParamsBGTC, theta: dict, T: float, *, dt: float = 2e-4, rec_dt: float = 1e-3, seed: int = 0,
                  device=None, use_graph: bool | None = None, graph_rec: int = 20, record=("uS", "S", "E", "T"),
                  transient: float = 0.0, verbose: bool = False):
    """theta: {field: array (n,)} for any ParamsBGTC field that varies between simulations (scalars allowed).
    Returns {name: float32 (n, n_rec)} after dropping `transient` seconds, plus 'fs'."""
    device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if use_graph is None:
        use_graph = device.type == "cuda"
    n = max([np.size(v) for v in theta.values()] + [1])

    def g(name):
        v = theta.get(name, getattr(p, name))
        return torch.as_tensor(np.broadcast_to(np.asarray(v, np.float32), (n,)).copy(), device=device)

    for k in ["velocity"] + [c[2] for c in CHANNELS]:
        if k in theta:
            raise ValueError(f"{k} is fixed in this simulator")
    # cortex (single motor node: c_ei scaled by ei_gain, time constants by motor_tau_scale)
    c_ee, c_ie, c_ii = g("c_ee"), g("c_ie"), g("c_ii")
    c_ei = g("c_ei") * g("ei_gain")
    a_e, th_e, a_i, th_i, r = p.a_e, p.th_e, p.a_i, p.th_i, p.r
    mts = g("motor_tau_scale")
    tau_e, tau_i = g("tau_e") * mts, g("tau_i") * mts
    Pd, Q, sigma = g("P"), g("Q"), g("sigma")
    # BG core
    kd = g("k_d")
    tau_S, tau_G = p.tau_S0 * kd, p.tau_G0 * kd
    K = 3.0
    kr = torch.stack([K / (getattr(p, d) * kd) if nm in SCALED else torch.full((n,), K / getattr(p, d), device=device)
                      for nm, _, d in CHANNELS])                                   # (NC, n)
    w_gs = g("w_gs") * g("loop_gain")
    w_cs, w_bc = g("w_cs"), g("w_bc")
    gS, gG = g("sig_bg") / tau_S, g("sig_bg") / tau_G
    gU = g("sig_slow") * math.sqrt(2.0 / p.tau_slow)
    hp, hp_bc, rs = p.hp_tau, p.hp_tau_bc, p.ctx_rate_scale
    # new nuclei
    da = g("da")
    w_cd1 = g("w_cd1") * (1.0 + g("eps_d1") * da)
    w_cd2 = g("w_cd2") * (1.0 - g("eps_d2") * da)
    h1, h2 = g("h_d1") * da, g("h_d2") * da
    w_d2g, w_d1i, w_si, w_gi, w_it, w_ct, w_tc = (g(k) for k in ("w_d2g", "w_d1i", "w_si", "w_gi", "w_it", "w_ct", "w_tc"))
    gD, gI, gT = g("sig_d") / p.tau_D, g("sig_new") / p.tau_I, g("sig_new") / p.tau_T
    gn = torch.stack([sigma / tau_e, gS, gG, torch.full((n,), 1.0, device=device) * gU, gD, gD, gI, gT])   # (8, n)

    B_S, B_G, B_D1, B_D2, B_I, B_T = p.B_S, p.B_G, p.B_D1, p.B_D2, p.B_I, p.B_T
    c0 = rs * 0.05
    Y = torch.zeros((NROW, n), dtype=dtype, device=device)
    Y[ROW["E"]] = 0.05; Y[ROW["I"]] = 0.05; Y[ROW["S"]] = B_S; Y[ROW["G"]] = B_G
    Y[ROW["D1"]] = B_D1; Y[ROW["D2"]] = B_D2; Y[ROW["GI"]] = B_I; Y[ROW["TH"]] = B_T
    base = {"S": B_S, "G": B_G, "C": c0, "D1": B_D1, "D2": B_D2, "I": B_I, "T": B_T}
    for k, (_, src, _) in enumerate(CHANNELS):
        Y[Z0 + 3 * k:Z0 + 3 * k + 3] = base[src]
    Y[M0 + 0] = c0; Y[M0 + 1] = B_S; Y[M0 + 2] = c0; Y[M0 + 3] = c0; Y[M0 + 4] = B_T
    zr = lambda name, j=2: Z0 + 3 * CH[name] + j
    rows_out = {"uS": None, "S": ROW["S"], "E": ROW["E"], "T": ROW["TH"]}
    rec = list(record)
    srcs_rows = [None if c[1] == "C" else SRC_ROW[c[1]] for c in CHANNELS]
    idx_c = [k for k, c in enumerate(CHANNELS) if c[1] == "C"]

    def deriv(Y):
        E, I, S, G, U = Y[0], Y[1], Y[2], Y[3], Y[4]
        D1, D2, GI, TH = Y[5], Y[6], Y[7], Y[8]
        m_c, m_s, m_cd, m_ct, m_t = Y[M0], Y[M0 + 1], Y[M0 + 2], Y[M0 + 3], Y[M0 + 4]
        bg_in = w_bc * ((Y[zr("SC")] - m_s) / p.bg_scale) + w_tc * ((Y[zr("TC")] - m_t) / p.th_scale)
        x_e = c_ee * E - c_ei * I + Pd + bg_in
        x_i = c_ie * E - c_ii * I + Q
        dE = (-E + (1.0 - r * E) * _sig_wc(x_e, a_e, th_e)) / tau_e
        dI = (-I + (1.0 - r * I) * _sig_wc(x_i, a_i, th_i)) / tau_i
        uS = w_cs * (Y[zr("CS")] - m_c) - w_gs * torch.exp(U) * (Y[zr("GS")] - B_G)
        uG = w_sg * (Y[zr("SG")] - B_S) - w_gg * (Y[zr("GG")] - B_G) - w_d2g * (Y[zr("D2G")] - B_D2)
        cd = Y[zr("CD")] - m_cd
        uD1 = w_cd1 * cd + h1
        uD2 = w_cd2 * cd - h2
        uI = -w_d1i * (Y[zr("D1I")] - B_D1) + w_si * (Y[zr("SI")] - B_S) - w_gi * (Y[zr("GI")] - B_G)
        uT = -w_it * (Y[zr("IT")] - B_I) + w_ct * (Y[zr("CT")] - m_ct)
        dS = (_F(uS, p.M_S, B_S) - S) / tau_S
        dG = (_F(uG, p.M_G, B_G) - G) / tau_G
        dD1 = (_F(uD1, p.M_D, B_D1) - D1) / p.tau_D
        dD2 = (_F(uD2, p.M_D, B_D2) - D2) / p.tau_D
        dGI = (_F(uI, p.M_I, B_I) - GI) / p.tau_I
        dTH = (_F(uT, p.M_T, B_T) - TH) / p.tau_T
        ctx = rs * E
        src = torch.stack([ctx if r_ is None else Y[r_] for r_ in srcs_rows])     # (NC, n)
        Zc = Y[Z0:M0].view(NC, 3, n)
        inp = torch.stack([src, Zc[:, 0], Zc[:, 1]], 1)
        dZ = (kr[:, None, :] * (inp - Zc)).reshape(3 * NC, n)
        dU = -U / p.tau_slow
        d = torch.cat([torch.stack([dE, dI, dS, dG, dU, dD1, dD2, dGI, dTH]), dZ, torch.zeros((5, n), dtype=dtype, device=device)])
        return d, uS

    w_sg, w_gg = p.w_sg, p.w_gg
    noisy = torch.as_tensor(NOISY, device=device)
    dec = int(round(rec_dt / dt)); R = graph_rec
    n_steps = int(round((T + transient) / dt)); n_rec = n_steps // dec; n_blocks = -(-n_rec // R)
    dWbuf = torch.zeros((R * dec, 8, n), dtype=dtype, device=device)
    rec_buf = torch.zeros((R, len(rec), n), dtype=dtype, device=device)
    acc = torch.zeros((len(rec), n), dtype=dtype, device=device)

    def step(dW):
        Y[M0] += dt / hp * (Y[zr("CS")] - Y[M0])
        Y[M0 + 1] += dt / hp_bc * (Y[zr("SC")] - Y[M0 + 1])
        Y[M0 + 2] += dt / hp * (Y[zr("CD")] - Y[M0 + 2])
        Y[M0 + 3] += dt / hp * (Y[zr("CT")] - Y[M0 + 3])
        Y[M0 + 4] += dt / hp_bc * (Y[zr("TC")] - Y[M0 + 4])
        nz = gn * dW                                                               # (8, n), already x sqrt(dt)
        d1, uS = deriv(Y)
        Yp = Y + dt * d1
        Yp[noisy] += nz
        d2, _ = deriv(Yp)
        Yn = Y + 0.5 * dt * (d1 + d2)
        Yn[noisy] += nz
        vals = [uS if k == "uS" else Yn[rows_out[k]] for k in rec]
        acc.add_(torch.stack(vals))
        Y.copy_(Yn)

    def block():
        for r_ in range(R):
            for j in range(dec):
                step(dWbuf[r_ * dec + j])
            rec_buf[r_].copy_(acc / dec); acc.zero_()

    gen = torch.Generator(device=device).manual_seed(int(seed))
    graph = None
    if use_graph:
        snap = [Y.clone(), acc.clone()]
        st = torch.cuda.Stream(device=device); st.wait_stream(torch.cuda.current_stream(device))
        with torch.no_grad(), torch.cuda.stream(st):
            block()
        torch.cuda.current_stream(device).wait_stream(st)
        Y.copy_(snap[0]); acc.copy_(snap[1])
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            block()
    out = np.empty((len(rec), n, n_blocks * R), np.float32)
    sq = math.sqrt(dt); t0 = time.time()
    with torch.no_grad():
        for bi in range(n_blocks):
            dWbuf.copy_(torch.randn((R * dec, 8, n), generator=gen, device=device, dtype=dtype) * sq)
            if graph is not None:
                graph.replay()
            else:
                block()
            out[:, :, bi * R:(bi + 1) * R] = rec_buf.permute(1, 2, 0).cpu().numpy()
            if verbose and (bi + 1) * 10 // n_blocks > bi * 10 // n_blocks:
                print(f"\r  {n} sims: {100 * (bi + 1) / n_blocks:5.1f}%  ({time.time() - t0:5.0f} s)", end="", flush=True)
    if verbose:
        print()
    del graph
    d0 = int(round(transient / rec_dt))
    res = {k: out[i, :, d0:n_rec] for i, k in enumerate(rec)}
    res["fs"] = 1.0 / rec_dt
    return res
