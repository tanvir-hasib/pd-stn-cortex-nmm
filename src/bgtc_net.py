"""
Fast GPU simulator of model v2 on the whole network (notebook 16).

Same equations, constants, initial state, integration order and sampling instants as bgtc.simulate_bgtc; checked against
it with the noise off (notebook 16, N0). Speed comes from capturing one block of integration steps as a CUDA graph. The
delay ring buffer is exactly one block long, so every replay reads and writes the same addresses.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from bgtc import ParamsBGTC, CHANNELS, SCALED
from bgtc_fast import _sig_wc, _F

NC = len(CHANNELS)
CH = {c[0]: i for i, c in enumerate(CHANNELS)}
ROW = dict(S=0, G=1, U=2, D1=3, D2=4, I=5, T=6)              # basal ganglia and thalamus
Z0 = 7                                                        # chain k, stage j -> Z0 + 3k + j
M0 = Z0 + 3 * NC                                              # slow means m_c, m_s, m_cd, m_ct, m_t
NROW = M0 + 5


def simulate_net(net, p: ParamsBGTC, theta: dict, T: float, *, dt: float = 2e-4, fs_out: float = 250.0, transient: float = 2.0,
                 seed: int = 0, copies: int = 1, device=None, use_graph: bool | None = None, verbose: bool = False):
    """theta: {field: array (n,)}. Returns E16 (n, N, n_out) float16 deviations from the state after the transient,
    E0 (n, N), and S, G, I, T (n, n_out) in spikes/s, sampled at fs_out. copies = c: the n simulations are c conditions of n / c members laid
    end to end, and member i of every condition gets the same noise. Runs with equal n / copies and seed share their noise."""
    device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_graph = device.type == "cuda" if use_graph is None else use_graph
    n, N, f32 = max([np.size(v) for v in theta.values()] + [1]), net.N, torch.float32
    for k in ["velocity"] + [c[2] for c in CHANNELS]:
        if k in theta:
            raise ValueError(f"{k} is fixed in this simulator")

    def g(name):
        return torch.as_tensor(np.broadcast_to(np.asarray(theta.get(name, getattr(p, name)), np.float32), (n,)).copy(), device=device)

    every = int(round(1.0 / (fs_out * dt)))
    n_tr, n_out = int(round(transient / dt)), int(round(T / dt)) // int(round(1.0 / (fs_out * dt)))
    assert n_tr % every == 0, "the transient must be a whole number of output samples"
    D = np.maximum(np.rint(net.lengths_m / p.velocity / dt).astype(np.int64), 1)
    LB = -(-(int(D.max(initial=1)) + 1) // every) * every                         # ring length = block length
    n_blocks = -(-(n_tr + n_out * every) // LB)

    motor = torch.zeros(N, device=device); motor[torch.as_tensor(list(net.motor), device=device)] = 1.0
    mi, motor = torch.as_tensor(list(net.motor), device=device), motor[:, None]
    # Inputs of each node are summed in a fixed order. (index_add_ adds in a varying order on the GPU; the rounding
    # differences grow in some simulations, so two identical runs could end up different.)
    W = np.asarray(net.W, np.float32); K = max(1, int((W != 0).sum(1).max()))      # largest number of inputs to one node
    cl = np.argsort(W == 0, axis=1, kind="stable")[:, :K]; ro = np.arange(N)[:, None]   # nonzero inputs first; the rest have weight 0
    wt = torch.as_tensor(W[ro, cl], device=device)[:, :, None]
    rd = [torch.as_tensor((((q - D[ro, cl]) % LB) * N + cl).ravel(), device=device) for q in range(LB)]

    c_ee, c_ie, c_ii, r = g("c_ee"), g("c_ie"), g("c_ii"), g("r")
    a_e, th_e, a_i, th_i = p.a_e, p.th_e, p.a_i, p.th_i
    for k in ("a_e", "th_e", "a_i", "th_i"):
        assert k not in theta
    c_ei = g("c_ei") * (1.0 + (g("ei_gain") - 1.0) * motor)
    mts = 1.0 + (g("motor_tau_scale") - 1.0) * motor
    tau_e, tau_i = g("tau_e") * mts, g("tau_i") * mts
    Pd, Q, sigma, Gc = g("P"), g("Q"), g("sigma"), g("G")
    kd = g("k_d"); tau_S, tau_G = p.tau_S0 * kd, p.tau_G0 * kd
    kr = torch.stack([3.0 / (getattr(p, d) * kd) if nm in SCALED else torch.full((n,), 3.0 / getattr(p, d), device=device)
                      for nm, _, d in CHANNELS])[:, None]                          # (NC, 1, n)
    w_gs, w_cs, w_bc = g("w_gs") * g("loop_gain"), g("w_cs"), g("w_bc")
    da = g("da"); w_cd1, w_cd2 = g("w_cd1") * (1 + g("eps_d1") * da), g("w_cd2") * (1 - g("eps_d2") * da)
    h1, h2 = g("h_d1") * da, g("h_d2") * da
    w_d2g, w_d1i, w_si, w_gi, w_it, w_ct, w_tc = (g(k) for k in ("w_d2g", "w_d1i", "w_si", "w_gi", "w_it", "w_ct", "w_tc"))
    sb, sn, sd_ = g("sig_bg"), g("sig_new"), g("sig_d")
    gn = torch.stack([sb / tau_S, sb / tau_G, g("sig_slow") * math.sqrt(2.0 / p.tau_slow), sd_ / p.tau_D, sd_ / p.tau_D, sn / p.tau_I, sn / p.tau_T])
    ge = sigma / tau_e

    c0 = p.ctx_rate_scale * 0.05; base = dict(S=p.B_S, G=p.B_G, C=c0, D1=p.B_D1, D2=p.B_D2, I=p.B_I, T=p.B_T)
    E, I = torch.full((N, n), 0.05, device=device), torch.full((N, n), 0.05, device=device)
    buf = torch.full((LB * N, n), 0.05, device=device)
    Y = torch.zeros((NROW, n), device=device)
    for k, r_ in ROW.items():
        Y[r_] = base.get(k, 0.0)
    for k, (_, src, _) in enumerate(CHANNELS):
        Y[Z0 + 3 * k:Z0 + 3 * k + 3] = base[src]
    for k, v in enumerate((c0, p.B_S, c0, c0, p.B_T)):
        Y[M0 + k] = v
    z = lambda nm: Z0 + 3 * CH[nm] + 2
    zero5 = torch.zeros((5, n), device=device)

    def deriv(E, I, Y, q):
        net_in = (buf.index_select(0, rd[q]).view(N, K, n) * wt).sum(1) * Gc
        S, G, U, D1, D2, GI, TH = (Y[k] for k in range(7)); mc_, ms_, mcd, mct, mt_ = (Y[M0 + k] for k in range(5))
        bg_in = w_bc * ((Y[z("SC")] - ms_) / p.bg_scale) + w_tc * ((Y[z("TC")] - mt_) / p.th_scale)
        dE = (-E + (1.0 - r * E) * _sig_wc(c_ee * E - c_ei * I + Pd + net_in + bg_in * motor, a_e, th_e)) / tau_e
        dI = (-I + (1.0 - r * I) * _sig_wc(c_ie * E - c_ii * I + Q, a_i, th_i)) / tau_i
        uS = w_cs * (Y[z("CS")] - mc_) - w_gs * torch.exp(U) * (Y[z("GS")] - p.B_G)
        uG = p.w_sg * (Y[z("SG")] - p.B_S) - p.w_gg * (Y[z("GG")] - p.B_G) - w_d2g * (Y[z("D2G")] - p.B_D2)
        cd = Y[z("CD")] - mcd
        uI = -w_d1i * (Y[z("D1I")] - p.B_D1) + w_si * (Y[z("SI")] - p.B_S) - w_gi * (Y[z("GI")] - p.B_G)
        uT = -w_it * (Y[z("IT")] - p.B_I) + w_ct * (Y[z("CT")] - mct)
        ctx = p.ctx_rate_scale * E.index_select(0, mi).mean(0)
        rate = torch.stack([(_F(uS, p.M_S, p.B_S) - S) / tau_S, (_F(uG, p.M_G, p.B_G) - G) / tau_G, -U / p.tau_slow,
                            (_F(w_cd1 * cd + h1, p.M_D, p.B_D1) - D1) / p.tau_D, (_F(w_cd2 * cd - h2, p.M_D, p.B_D2) - D2) / p.tau_D,
                            (_F(uI, p.M_I, p.B_I) - GI) / p.tau_I, (_F(uT, p.M_T, p.B_T) - TH) / p.tau_T])
        src = torch.stack([ctx if s == "C" else Y[ROW[s]] for _, s, _ in CHANNELS])
        Zc = Y[Z0:M0].view(NC, 3, n)
        dZ = (kr * (torch.stack([src, Zc[:, 0], Zc[:, 1]], 1) - Zc)).reshape(3 * NC, n)
        return dE, dI, torch.cat([rate, dZ, zero5])

    assert n % copies == 0; n1 = n // copies
    nE, nB = torch.zeros((LB, N, n1), device=device), torch.zeros((LB, 7, n1), device=device)
    R = LB // every; recE, recB = torch.zeros((R, N, n), device=device), torch.zeros((R, 4, n), device=device)
    pick = torch.as_tensor([ROW["S"], ROW["G"], ROW["I"], ROW["T"]], device=device)
    hp = [(M0, "CS", p.hp_tau), (M0 + 1, "SC", p.hp_tau_bc), (M0 + 2, "CD", p.hp_tau), (M0 + 3, "CT", p.hp_tau), (M0 + 4, "TC", p.hp_tau_bc)]

    def block():
        for q in range(LB):
            nx = (q + 1) % LB
            for m, c, tc in hp:
                Y[m] += dt / tc * (Y[z(c)] - Y[m])
            e_, b_ = ge * nE[q].repeat(1, copies), gn * nB[q].repeat(1, copies)
            a = deriv(E, I, Y, q)
            Yp = Y + dt * a[2]; Yp[:7] += b_
            b = deriv(E + dt * a[0] + e_, I + dt * a[1], Yp, nx)
            E.add_(0.5 * dt * (a[0] + b[0]) + e_); I.add_(0.5 * dt * (a[1] + b[1]))
            Y.add_(0.5 * dt * (a[2] + b[2])); Y[:7] += b_
            buf[nx * N:(nx + 1) * N] = E
            if q % every == 0:                                                    # simulate_bgtc samples after the step at t = k x every
                recE[q // every].copy_(E); recB[q // every].copy_(Y.index_select(0, pick))

    graph = None
    if use_graph:
        snap = [v.clone() for v in (E, I, Y, buf)]
        with torch.no_grad():
            block()
            for v, s in zip((E, I, Y, buf), snap):
                v.copy_(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                block()
            for v, s in zip((E, I, Y, buf), snap):
                v.copy_(s)
    gen = torch.Generator(device=device).manual_seed(int(seed)); sq = math.sqrt(dt)
    hE, hB = np.empty((n, N, n_out), np.float16), np.empty((4, n, n_out), np.float32); E0, j, k0 = None, 0, n_tr // every
    t0 = time.time()
    with torch.no_grad():
        for bi in range(n_blocks):
            nE.normal_(generator=gen).mul_(sq); nB.normal_(generator=gen).mul_(sq)
            graph.replay() if graph is not None else block()
            lo = max(0, k0 - bi * R); hi = min(R, k0 + n_out - bi * R)            # which records of this block are kept
            if hi > lo:
                if E0 is None:
                    E0 = recE[lo].clone()
                hE[:, :, j:j + hi - lo] = (recE[lo:hi] - E0).half().permute(2, 1, 0).cpu().numpy()
                hB[:, :, j:j + hi - lo] = recB[lo:hi].permute(1, 2, 0).cpu().numpy(); j += hi - lo
            if verbose and (bi + 1) * 10 // n_blocks > bi * 10 // n_blocks:
                print(f"\r  {n} sims: {100 * (bi + 1) / n_blocks:3.0f}% ({time.time() - t0:.0f} s)", end="", flush=True)
    if verbose:
        print()
    del graph
    return dict(E16=hE, E0=E0.T.cpu().numpy(), S=hB[0], G=hB[1], I=hB[2], T=hB[3], fs=fs_out)
