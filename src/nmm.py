"""
Network neural mass model: Wilson-Cowan cortical nodes + one STN-GPe module.

Backend-agnostic: runs on PyTorch (GPU or CPU) or NumPy with the same code.
Every parameter may be a scalar or an array of shape (B,), so B simulations
(a parameter sweep, or a batch of prior draws for SBI) run in parallel.

Time is in seconds, rates are dimensionless (cortex) or spikes/s (STN, GPe).
Integration: stochastic Heun (default) or Euler-Maruyama, with ring buffers for delays.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

try:  # PyTorch is optional
    import torch
except ImportError:  # pragma: no cover
    torch = None


# --------------------------------------------------------------------------
# Backend shim: the few array operations the integrator needs
# --------------------------------------------------------------------------
class Backend:
    def __init__(self, name: str = "auto", device: str | None = None, seed: int = 0):
        if name == "auto":
            name = "torch" if torch is not None else "numpy"
        if name == "torch" and torch is None:
            raise ImportError("PyTorch is not installed; use Backend('numpy').")
        self.name = name
        if name == "torch":
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = torch.float32
            self.gen = torch.Generator(device=self.device).manual_seed(seed)
        else:
            self.device = "cpu"
            self.dtype = np.float32
            self.rng = np.random.default_rng(seed)

    # creation
    def asarray(self, x):
        if self.name == "torch":
            return torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)
        return np.asarray(x, dtype=self.dtype)

    def asindex(self, x):
        if self.name == "torch":
            return torch.as_tensor(np.asarray(x, dtype=np.int64), device=self.device)
        return np.asarray(x, dtype=np.int64)

    def zeros(self, shape):
        if self.name == "torch":
            return torch.zeros(shape, dtype=self.dtype, device=self.device)
        return np.zeros(shape, dtype=self.dtype)

    def randn(self, shape):
        if self.name == "torch":
            return torch.randn(shape, generator=self.gen, dtype=self.dtype, device=self.device)
        return self.rng.standard_normal(shape, dtype=self.dtype)

    # math
    def exp(self, x):
        return torch.exp(x) if self.name == "torch" else np.exp(x)

    def einsum(self, eq, *ops):
        return torch.einsum(eq, *ops) if self.name == "torch" else np.einsum(eq, *ops, optimize=True)

    def to_numpy(self, x):
        if self.name == "torch":
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def sync(self):
        if self.name == "torch" and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)       # the backend's own GPU, not the default one


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass
class Params:
    # Wilson-Cowan node (classic 1972 limit-cycle set; tau sets the frequency)
    c_ee: float = 16.0
    c_ei: float = 12.0
    c_ie: float = 15.0
    c_ii: float = 3.0
    a_e: float = 1.3
    th_e: float = 4.0
    a_i: float = 2.0
    th_i: float = 3.7
    r: float = 1.0
    tau_e: float = 0.010          # s
    tau_i: float = 0.010          # s
    P: float = 1.25               # external drive to E (sets the regime)
    Q: float = 0.0                # external drive to I
    sigma: float = 0.0            # noise SD on E input
    ei_gain: float = 1.0          # multiplies c_ei in motor nodes (M2 parameter)

    # network
    G: float = 0.0                # global cortico-cortical coupling (M1 parameter)
    velocity: float = 6.0         # m/s, conduction velocity for tract delays

    # STN-GPe module (sigmoid form of Nevado-Holgado et al. 2010)
    tau_s: float = 0.006          # s
    tau_g: float = 0.014          # s
    d_sg: float = 0.006           # s, STN -> GPe delay
    d_gs: float = 0.006           # s, GPe -> STN delay
    d_gg: float = 0.004           # s, GPe -> GPe delay
    M_s: float = 300.0
    B_s: float = 17.0
    M_g: float = 400.0
    B_g: float = 75.0
    w_sg: float = 2.0             # STN -> GPe
    w_gs: float = 1.5             # GPe -> STN
    w_gg: float = 0.5             # GPe -> GPe
    loop_gain: float = 1.0        # scales w_sg and w_gs (M3 parameter: PD > healthy)
    ctx_drive: float = 30.0       # constant excitatory input to STN (spikes/s)
    str_drive: float = 10.0       # constant striatal inhibition of GPe (spikes/s)
    sigma_bg: float = 0.0         # noise SD on STN input (spikes/s)

    # cortex <-> BG coupling
    w_cs: float = 0.0             # motor cortex E -> STN (hyperdirect), 0 = off
    d_cs: float = 0.0025          # s
    w_bc: float = 0.0             # BG -> motor cortex drive (via thalamus), 0 = off
    d_bc: float = 0.010           # s
    bg_ref: float = 20.0          # STN rate subtracted before driving cortex (spikes/s), if bg_hp_tau = 0
    bg_hp_tau: float = 0.5        # s; >0 removes the slow mean of STN rate (AC coupling), passes beta
    bg_scale: float = 50.0        # spikes/s that equal one unit of cortical input


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def _sig_wc(x, a, th, xp):
    """Wilson-Cowan sigmoid shifted so that S(0) = 0."""
    offset = 1.0 / (1.0 + (math.exp(a * th) if isinstance(a * th, float) else xp.exp(a * th)))
    return 1.0 / (1.0 + xp.exp(-a * (x - th))) - offset


def _sig_bg(x, M, B, xp):
    return M / (1.0 + (M - B) / B * xp.exp(-4.0 * x / M))


@dataclass
class Network:
    """Structure that does not change between simulations."""
    W: np.ndarray                                  # (N, N) coupling weights, row = target
    lengths_m: np.ndarray                          # (N, N) tract lengths in metres
    motor: list = field(default_factory=list)      # indices of nodes that exchange with BG

    @property
    def N(self):
        return self.W.shape[0]


def single_node_network() -> Network:
    return Network(W=np.zeros((1, 1)), lengths_m=np.zeros((1, 1)), motor=[0])


def simulate(net: Network, p: Params, overrides: dict | None = None, *, B: int = 1,
             T: float = 5.0, dt: float = 1e-4, fs_out: float = 250.0,
             backend: Backend | None = None, bg_on: bool = True, transient: float = 1.0,
             method: str = "heun"):
    """
    Run B simulations of length T (s), after a discarded transient (s).

    overrides: {param_name: array of shape (B,)} for parameters that vary across
               the batch; all others come from `p`.
    method: "heun" (stochastic Heun, 2nd order for the drift; default) or "euler".
    Returns dict with 'E' (B, N, n_out), 'S' (B, n_out), 'G' (B, n_out), 'fs'.
    """
    xp = backend or Backend("auto")
    ov = overrides or {}

    def par(name):
        v = ov.get(name, getattr(p, name))
        v = np.asarray(v, dtype=np.float32)
        if v.ndim == 0:
            return float(v)
        assert v.shape == (B,), f"{name}: expected shape ({B},), got {v.shape}"
        return xp.asarray(v)[:, None]                 # (B, 1) broadcasts over nodes

    def par_b(name):                                  # for BG scalars per batch: (B,)
        v = par(name)
        return v if isinstance(v, float) else v[:, 0]

    N = net.N
    W = xp.asarray(net.W)
    motor_mask = np.zeros(N, dtype=np.float32)
    motor_mask[net.motor] = 1.0
    motor_mask = xp.asarray(motor_mask)
    motor_mean_w = motor_mask / max(1.0, float(len(net.motor)))

    # delays in steps (cortico-cortical delays are fixed per network; velocity is not batched)
    vel = float(ov.get("velocity", p.velocity)) if np.ndim(ov.get("velocity", p.velocity)) == 0 else None
    if vel is None:
        raise ValueError("velocity cannot vary within a batch (it changes buffer layout).")
    D = np.maximum(np.rint(net.lengths_m / vel / dt).astype(np.int64), 1)   # >= 1 step (needed by Heun)
    steps = lambda s: max(1, int(round(s / dt)))
    k_sg, k_gs, k_gg = steps(p.d_sg), steps(p.d_gs), steps(p.d_gg)
    k_cs, k_bc = steps(p.d_cs), steps(p.d_bc)
    L = int(max(D.max(initial=0), k_cs, k_bc, k_sg, k_gs, k_gg)) + 1
    D_idx = xp.asindex(D)
    node_idx = xp.asindex(np.arange(N))

    # parameters
    c_ee, c_ei, c_ie, c_ii = par("c_ee"), par("c_ei"), par("c_ie"), par("c_ii")
    a_e, th_e, a_i, th_i, r = par("a_e"), par("th_e"), par("a_i"), par("th_i"), par("r")
    tau_e, tau_i, P, Q = par("tau_e"), par("tau_i"), par("P"), par("Q")
    sigma, ei_gain, G = par("sigma"), par("ei_gain"), par("G")
    c_ei_node = c_ei * (1.0 + (ei_gain - 1.0) * motor_mask)    # E/I gain only in motor nodes

    tau_s, tau_g = par_b("tau_s"), par_b("tau_g")
    M_s, B_s, M_g, B_g = par_b("M_s"), par_b("B_s"), par_b("M_g"), par_b("B_g")
    lg = par_b("loop_gain")
    w_sg, w_gs, w_gg = par_b("w_sg") * lg, par_b("w_gs") * lg, par_b("w_gg")
    ctx_drive, str_drive, sigma_bg = par_b("ctx_drive"), par_b("str_drive"), par_b("sigma_bg")
    w_cs, w_bc = par_b("w_cs"), par("w_bc")
    bg_ref, bg_scale = par_b("bg_ref"), par_b("bg_scale")
    hp_tau = float(p.bg_hp_tau)

    # state and ring buffers
    E = xp.zeros((B, N)) + 0.05
    I = xp.zeros((B, N)) + 0.05
    S = xp.zeros((B,)) + 15.0
    Gp = xp.zeros((B,)) + 60.0
    bufE = xp.zeros((B, L, N)) + 0.05
    bufS = xp.zeros((B, L)) + 15.0
    bufG = xp.zeros((B, L)) + 60.0
    S_slow = xp.zeros((B,)) + 15.0               # running mean of delayed STN rate

    n_trans = int(round(transient / dt))
    n_total = n_trans + int(round(T / dt))
    every = int(round(1.0 / (fs_out * dt)))
    n_out = (n_total - n_trans) // every
    outE = xp.zeros((B, N, n_out))
    outS = xp.zeros((B, n_out))
    outG = xp.zeros((B, n_out))
    sq = math.sqrt(dt)
    j = 0

    use_w_cs = not (isinstance(w_cs, float) and w_cs == 0.0)
    has_noise_e = not (isinstance(sigma, float) and sigma == 0.0)
    has_noise_s = not (isinstance(sigma_bg, float) and sigma_bg == 0.0)

    def deriv(E, I, S, Gp, rp, ref):
        """Right-hand side at the time whose buffer slot is rp; delayed values read from rp - k."""
        if N > 1:
            Edel = bufE[:, (rp - D_idx) % L, node_idx[None, :]]           # (B, N, N): E_j(t - D_ij)
            net_in = G * xp.einsum("ij,bij->bi", W, Edel)
        else:
            net_in = 0.0
        if bg_on:
            # mean motor E (0..1) scaled to spikes/s
            ctx_to_stn = w_cs * 100.0 * (bufE[:, (rp - k_cs) % L, :] * motor_mean_w).sum(-1) if use_w_cs else 0.0
            S_bc = bufS[:, (rp - k_bc) % L]
            bg_in = w_bc * ((S_bc - ref) / bg_scale)[:, None] * motor_mask
        else:
            ctx_to_stn, bg_in = 0.0, 0.0
        x_e = c_ee * E - c_ei_node * I + P + net_in + bg_in
        x_i = c_ie * E - c_ii * I + Q
        dE = (-E + (1.0 - r * E) * _sig_wc(x_e, a_e, th_e, xp)) / tau_e
        dI = (-I + (1.0 - r * I) * _sig_wc(x_i, a_i, th_i, xp)) / tau_i
        if bg_on:
            G_gs = bufG[:, (rp - k_gs) % L]
            S_sg = bufS[:, (rp - k_sg) % L]
            G_gg = bufG[:, (rp - k_gg) % L]
            dS = (_sig_bg(ctx_drive + ctx_to_stn - w_gs * G_gs, M_s, B_s, xp) - S) / tau_s
            dG = (_sig_bg(w_sg * S_sg - w_gg * G_gg - str_drive, M_g, B_g, xp) - Gp) / tau_g
        else:
            dS, dG = 0.0, 0.0
        return dE, dI, dS, dG

    for t in range(n_total):
        ptr = t % L
        nxt = (t + 1) % L

        # slow mean of delayed STN rate for AC coupling (updated once per step)
        if bg_on and hp_tau > 0:
            S_slow = S_slow + dt / hp_tau * (bufS[:, (ptr - k_bc) % L] - S_slow)
            ref = S_slow
        else:
            ref = bg_ref

        # additive noise increments, shared by both Heun stages
        nE = sq * sigma * xp.randn((B, N)) / tau_e if has_noise_e else 0.0
        nS = sq * sigma_bg * xp.randn((B,)) / tau_s if (bg_on and has_noise_s) else 0.0

        dE1, dI1, dS1, dG1 = deriv(E, I, S, Gp, ptr, ref)
        E_p = E + dt * dE1 + nE
        I_p = I + dt * dI1
        S_p = S + dt * dS1 + nS
        G_p = Gp + dt * dG1

        if method == "heun":
            # corrector: derivative at t+1; all delays >= 1 step, so delayed reads are already in the buffer
            dE2, dI2, dS2, dG2 = deriv(E_p, I_p, S_p, G_p, nxt, ref)
            E = E + 0.5 * dt * (dE1 + dE2) + nE
            I = I + 0.5 * dt * (dI1 + dI2)
            S = S + 0.5 * dt * (dS1 + dS2) + nS
            Gp = Gp + 0.5 * dt * (dG1 + dG2)
        else:
            E, I, S, Gp = E_p, I_p, S_p, G_p

        # write buffers: slot nxt holds time t+1
        bufE[:, nxt, :] = E
        if bg_on:
            bufS[:, nxt] = S
            bufG[:, nxt] = Gp

        if t >= n_trans and (t - n_trans) % every == 0 and j < n_out:
            outE[:, :, j] = E
            outS[:, j] = S
            outG[:, j] = Gp
            j += 1

    xp.sync()
    return {"E": xp.to_numpy(outE), "S": xp.to_numpy(outS), "G": xp.to_numpy(outG), "fs": fs_out}


# --------------------------------------------------------------------------
# Helpers for the sanity checks
# --------------------------------------------------------------------------
def peak_frequency(x, fs, fmin=2.0, fmax=60.0):
    """Peak frequency and peak-to-peak amplitude of each row of x (..., n)."""
    from scipy.signal import welch
    x = np.asarray(x, dtype=np.float64)
    f, pxx = welch(x - x.mean(-1, keepdims=True), fs=fs, nperseg=min(x.shape[-1], int(4 * fs)), axis=-1)
    band = (f >= fmin) & (f <= fmax)
    fpk = f[band][np.argmax(pxx[..., band], axis=-1)]
    ptp = x.max(-1) - x.min(-1)
    return fpk, ptp, f, pxx


def band_power_ratio(x, fs, band=(13.0, 30.0), ref=(2.0, 45.0)):
    from scipy.signal import welch
    f, pxx = welch(x - x.mean(-1, keepdims=True), fs=fs, nperseg=min(x.shape[-1], int(2 * fs)), axis=-1)
    b = (f >= band[0]) & (f <= band[1])
    rf = (f >= ref[0]) & (f <= ref[1])
    return pxx[..., b].sum(-1) / pxx[..., rf].sum(-1)


def placeholder_network(N: int = 68, seed: int = 0, density: float = 0.3, motor=(0, 1)) -> Network:
    """
    Random distance-based network on a sphere of radius 7 cm.
    PLACEHOLDER for speed tests only: replace with the HCP connectome on your parcellation.
    """
    rng = np.random.default_rng(seed)
    xyz = rng.standard_normal((N, 3))
    xyz = 0.07 * xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    Dm = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    Wr = np.exp(-Dm / 0.04) * (rng.random((N, N)) < density)
    Wr = np.triu(Wr, 1)
    Wr = Wr + Wr.T
    Wr /= Wr.sum(1, keepdims=True).mean()
    return Network(W=Wr, lengths_m=Dm * 1.5, motor=list(motor))


def network_from_positions(xyz_m: np.ndarray, names: list, motor_names: list, seed: int = 0,
                           density: float = 0.3, length_factor: float = 1.5) -> Network:
    """
    Distance-based PLACEHOLDER network on real region positions (e.g. DK-68 centroids, metres).
    Tract length = straight-line distance x length_factor. Replace W and lengths with the HCP connectome.
    """
    rng = np.random.default_rng(seed)
    N = len(names)
    Dm = np.linalg.norm(xyz_m[:, None] - xyz_m[None], axis=-1)
    Wr = np.exp(-Dm / 0.04) * (rng.random((N, N)) < density)
    Wr = np.triu(Wr, 1)
    Wr = Wr + Wr.T
    Wr /= Wr.sum(1, keepdims=True).mean()
    motor = [names.index(m) for m in motor_names]
    return Network(W=Wr, lengths_m=Dm * length_factor, motor=motor)
