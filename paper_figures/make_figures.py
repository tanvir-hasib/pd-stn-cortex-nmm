"""Draws the paper's figures (1-7 and S1-S5) into figures/paper/.

    python make_figures.py                         all figures
    python make_figures.py 2 5 S1                  some of them
    python make_figures.py --berlin "C:\\...\\41467_2025_58825_MOESM4_ESM.zip"      if the Berlin file is not found
"""
import argparse

import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import (BASE, CEIL, CEILC, CO, CTX, FACTOR, G, GREY, HALF, HERE, LBL, LEVO, LG, MK, NMC, ROOT, SCP, STN, W, Berlin, change, ci,
                    duesseldorf, duesseldorf_hemispheres, letters, load, minus, pick, style)

OUT = ROOT / "figures" / "paper"
BERLIN = dict(path=None, data=None)


def berlin():
    if BERLIN["data"] is None:
        BERLIN["data"] = Berlin(BERLIN["path"])
    return BERLIN["data"]


def triplet(r, m="change", lo="lo95", hi="hi95"):
    return r[m], r[lo], r[hi]


# ================================================================ Figure 1: the model
def brain(ax):
    """Left hemisphere of the fsaverage template, seen from the side, with the precentral region coloured."""
    import mne
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb
    from mne.surface import _get_ico_surface

    mne.set_log_level("ERROR")
    fs = mne.datasets.fetch_fsaverage(verbose=False)
    tris = _get_ico_surface(5)["tris"]
    n = 10242  # the first vertices of fsaverage form this coarser mesh
    v = mne.read_surface(f"{fs}/surf/lh.white")[0][:n]
    curv = mne.surface.read_curvature(f"{fs}/surf/lh.curv", binary=False)[:n]
    labs = mne.read_labels_from_annot("fsaverage", "aparc", hemi="lh", subjects_dir=str(fs)[: -len("fsaverage") - 1])
    labs = sorted([x for x in labs if not x.name.startswith(("unknown", "corpus"))], key=lambda x: x.name)
    region = np.full(n, -1)
    for i, x in enumerate(labs):
        region[x.vertices[x.vertices < n]] = i
    t = v[tris]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    if (normal[:, 0] * (t.mean(1)[:, 0] - v[:, 0].mean())).mean() < 0:
        normal = -normal
    seen = normal[:, 0] < 0.05
    t, normal, tr = t[seen], normal[seen], tris[seen]
    order = np.argsort(-t.mean(1)[:, 0])
    light = np.array([-0.75, 0.15, 0.65])
    shade = 0.55 + 0.45 * np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)
    r = region[tr[:, 0]]
    tint = np.random.default_rng(4).uniform(-0.045, 0.045, (35, 1))
    colour = np.clip(np.array([to_rgb("#DDE3EA")] * len(tr)) + tint[r], 0, 1)
    colour[r == [x.name for x in labs].index("precentral-lh")] = to_rgb("#F2A541")
    fold = np.where(curv[tr].mean(1) > 0, 0.9, 1.0)
    colour = np.clip(colour * shade[:, None] * fold[:, None], 0, 1)
    p = np.stack([-t[..., 1], t[..., 2]], -1)
    c = p.reshape(-1, 2)
    centre = (c.max(0) + c.min(0)) / 2
    ax.add_collection(PolyCollection((p - centre)[order], facecolors=colour[order], edgecolors=colour[order], linewidths=0.25, rasterized=True))
    return centre


def fig1():
    from scipy.signal import butter, sosfiltfilt

    x = np.load(HERE / "fig1_example.npz")
    fig = plt.figure(figsize=(W - 0.1, 5.9))
    exc, inh, route, box_c = "#33475B", "#8B2F3C", "#B07A00", "#5E7387"

    # a: circuit
    a = fig.add_axes([0.0, 0.36, 0.62, 0.62])
    a.set(xlim=(0, 10), ylim=(0, 9.2))
    a.axis("off")

    def box(cx, cy, w, t, c, fs=8, tc="white"):
        a.add_patch(mp.FancyBboxPatch((cx - w / 2, cy - 0.4), w, 0.8, boxstyle="round,pad=0.02,rounding_size=.22", fc=c, ec="none", zorder=3))
        a.text(cx, cy, t, ha="center", va="center", fontsize=fs, color=tc, zorder=4)

    def arrow(p, q, inhibits=False, c=None, lw=1.5):
        head = "-[,widthB=.38,lengthB=0" if inhibits else "-|>,head_width=.22,head_length=.42"
        a.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=head, color=c or (inh if inhibits else exc), lw=lw, shrinkA=0, shrinkB=0), zorder=2)

    def line(pts, c, lw=1.5):
        a.plot(*zip(*pts), color=c, lw=lw, solid_joinstyle="round", zorder=2)

    a.add_patch(mp.FancyBboxPatch((0.35, 7.0), 9.3, 1.95, boxstyle="round,pad=0.02,rounding_size=.3", fc=BASE, ec="none", zorder=0))
    a.text(0.55, 8.6, "Cortex, 68 coupled regions", fontsize=8, color=exc)
    box(5.4, 7.62, 8.0, "Motor cortex (excitatory–inhibitory nodes)", "#E08E2B", 8, "black")
    box(1.55, 5.35, 1.7, "Striatum\nD1", box_c, 7.5)
    box(3.75, 5.35, 1.7, "Striatum\nD2", box_c, 7.5)
    box(3.75, 3.1, 1.7, "GPe", box_c)
    box(6.4, 3.1, 1.7, "STN", STN)
    box(6.4, 1.0, 1.7, "GPi", box_c)
    box(8.95, 3.1, 1.6, "Thalamus\n(VL)", box_c, 7.5)
    arrow((1.55, 7.2), (1.55, 5.79))  # cortex -> striatum, STN
    arrow((3.75, 7.2), (3.75, 5.79))
    arrow((6.4, 7.2), (6.4, 3.54))
    a.text(6.5, 5.55, "Hyper-\ndirect", fontsize=7, color=GREY, va="center")
    arrow((3.75, 4.93), (3.75, 3.56), True)  # D2 -> GPe
    arrow((5.53, 3.33), (4.62, 3.33))  # STN -> GPe
    arrow((4.62, 2.87), (5.5, 2.87), True, "#C2185B", 2.6)  # GPe -> STN
    arrow((6.4, 2.68), (6.4, 1.44))  # STN -> GPi
    line([(1.55, 4.93), (1.55, 1.12)], inh)  # D1 -> GPi
    arrow((1.55, 1.12), (5.5, 1.12), True)
    line([(3.75, 2.68), (3.75, 0.78)], inh)  # GPe -> GPi
    arrow((3.75, 0.78), (5.5, 0.78), True)
    line([(7.27, 1.0), (8.95, 1.0)], route, 3.2)  # GPi -> thalamus -> cortex
    arrow((8.95, 1.0), (8.95, 2.63), True, route, 3.2)
    arrow((8.75, 3.54), (8.75, 7.2), False, route, 3.2)
    arrow((9.3, 7.2), (9.3, 3.54))  # cortex -> thalamus
    a.text(8.62, 4.75, "Route to\ncortex, $g$", fontsize=8, color="#7A5400", ha="right", va="center", fontweight="bold")
    a.text(5.07, 2.22, "Levodopa\nweakens", fontsize=7.5, color="#C2185B", ha="center", va="center", fontweight="bold")
    a.text(9.55, 8.6, "EEG, MEG, ECoG", fontsize=7.5, color=GREY, ha="right")
    a.text(7.36, 3.1, "LFP", fontsize=7.5, color=GREY, va="center")
    arrow((0.45, 0.18), (1.15, 0.18))
    a.text(1.25, 0.18, "Excitation", fontsize=7.5, va="center")
    arrow((3.2, 0.18), (3.9, 0.18), True)
    a.text(4.05, 0.18, "Inhibition", fontsize=7.5, va="center")

    # b: connectome, left hemisphere, strongest tenth of connections
    b = fig.add_axes([0.645, 0.50, 0.345, 0.44])
    centre = brain(b)
    names = [str(r) for r in x["roi"][:34]]
    w_left = x["W"][:34, :34]
    xy = np.stack([-x["xyz"][:34, 1], x["xyz"][:34, 2]], 1) * 1000 - centre
    iu = np.triu_indices(34, 1)
    w = w_left[iu]
    th = np.quantile(w, 0.9)
    for i, j, v in zip(*iu, w):
        if v >= th:
            b.plot(xy[[i, j], 0], xy[[i, j], 1], color=STN, lw=0.4 + 1.6 * (v - th) / (w.max() - th), alpha=0.55, solid_capstyle="round")
    s = w_left.sum(1)
    m = names.index("precentral-lh")
    b.scatter(xy[:, 0], xy[:, 1], s=8 + 34 * s / s.max(), color="white", ec=STN, lw=0.9, zorder=5)
    b.scatter(*xy[m], s=48, color="#E08E2B", ec="k", lw=0.8, zorder=6)
    b.annotate("Precentral region", xy[m], (-18, 66), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=0.7, color="k"), ha="center")
    b.set(xlim=(-92, 92), ylim=(-60, 74))
    b.set_aspect("equal")
    b.axis("off")
    b.text(0, -66, "Human Connectome Project,\nstrongest tenth of connections", fontsize=7.5, color=GREY, ha="center", va="top")

    # c: example traces, 13-35 Hz, 3 s from second 20
    fs = int(x["fs"])
    sos = butter(4, (13, 35), btype="band", fs=fs, output="sos")
    d = fig.add_axes([0.15, 0.075, 0.33, 0.215])
    for r, (key, name) in enumerate((("stn_trace", "STN"), ("m1_trace", "Motor cortex"))):
        y = [sosfiltfilt(sos, q.astype(float) - q.astype(float).mean())[20 * fs : 23 * fs] for q in x[key]]
        sd = np.std(np.concatenate(y))
        for q, c in enumerate(("OFF", "ON")):
            y0 = -(r * 2 + q) * 4.6 - r * 1.6
            d.plot(np.arange(3 * fs) / fs, y[q] / sd * 0.95 + y0, color=CO[c], lw=0.8)
            d.text(-0.06, y0, f"{name} {c}", ha="right", va="center", fontsize=7.5)
    d.set(xlim=(0, 3), xticks=[0, 1, 2, 3], yticks=[], xlabel="Time (s)")
    d.spines["left"].set_visible(False)

    # d: mean spectra over eight seeds
    e1, e2 = fig.add_axes([0.575, 0.075, 0.17, 0.215]), fig.add_axes([0.82, 0.075, 0.17, 0.215])
    k = (x["f"] >= 5) & (x["f"] <= 45)
    for e, key, t in ((e1, "stn_spectrum", "STN"), (e2, "m1_spectrum", "Motor cortex")):
        q = x[key][:, k]
        e.axvspan(13, 35, color=BASE, lw=0, zorder=0)
        e.plot(x["f"][k], q[0] - q[0].max(), color=CO["OFF"], lw=1.6, label="OFF")
        e.plot(x["f"][k], q[1] - q[0].max(), color=CO["ON"], lw=1.6, ls="--", label="ON")
        e.set(title=t, xlabel="Frequency (Hz)", xlim=(5, 45), xticks=[10, 20, 30, 40])
    e1.set_ylabel("Power (log$_{10}$, rel. to\nOFF peak)", labelpad=1)
    e2.legend(loc="upper right", fontsize=7.5)
    e1.set_ylim(-0.9, 0.1)
    e2.set_ylim(-3, 0.35)
    for px, py, letter in ((0.005, 0.965, "a"), (0.64, 0.965, "b"), (0.005, 0.30, "c"), (0.505, 0.30, "d")):
        fig.text(px, py, letter, fontsize=10.5, fontweight="bold")
    return fig


# ================================================================ Figure 2: size of the levodopa effect (notebooks 13c)
def fig2():
    r = load("13c_dose_response")
    sweep = sorted([q for q in r["sweep"] if q["condition"].startswith("f=")], key=lambda q: -float(q["condition"][2:]))
    f = np.array([float(q["condition"][2:]) for q in sweep])
    f[np.argmin(abs(f - FACTOR["fitted"]))] = FACTOR["fitted"]  # the condition name holds the rounded factor
    y, lo, hi = (np.array([q[k] for q in sweep]) for k in ("model_change", "rep_lo", "rep_hi"))
    obs, stn = r["observed_change"], duesseldorf("stn_beta_res")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.75), gridspec_kw=dict(width_ratios=[0.75, 1.15, 1.05]), layout="constrained")

    a = ax[0]
    for off, on in stn:
        a.plot([0, 1], [off, on], color=STN if on < off else LG, lw=0.8, alpha=0.65, marker="o", ms=2.5)
    half = stats.sem(stn, axis=0) * stats.t.ppf(0.975, len(stn) - 1)
    a.errorbar([-0.18, 1.18], stn.mean(0), yerr=half, fmt="D", color="k", ms=4, lw=1.2, capsize=0)
    a.set_xticks([0, 1], ["OFF", "ON"])
    a.set_xlim(-0.4, 1.4)
    a.set_ylabel("STN beta above background\n(log$_{10}$ units)")
    a.axhline(0, color=GREY, lw=0.6, ls=":")

    a = ax[1]
    a.axhspan(obs["lo"], obs["hi"], color=LG, alpha=0.45, lw=0)
    a.axhline(obs["median"], color="k", lw=0.9, ls="--")
    a.fill_between(f, lo, hi, color=STN, alpha=0.18, lw=0)
    a.plot(f, y, "-o", color=STN, ms=3.5, lw=1.3)
    for k in LEVO:
        a.plot([FACTOR[k]], [np.interp(FACTOR[k], f[::-1], y[::-1])], MK[k], color=LEVO[k], ms=8, mec="k", mew=0.7, zorder=5, label=LBL[k])
    a.set(xlim=(1.03, 0.27), ylim=(-0.16, 0.045), xlabel="Factor on GPe→STN coupling")
    a.set_ylabel("Change of STN beta, ON − OFF\n(log$_{10}$ units)")
    a.legend(loc="upper right", fontsize=7, handletextpad=0.3, borderaxespad=0)
    a.text(1.02, obs["median"] - 0.012, "Observed", fontsize=7)

    a = ax[2]
    names = dict(stn_alpha_res="Alpha power", stn_theta_res="Theta power", stn_beta_pk_f="Beta peak frequency (Hz)", stn_beta_pk_h="Beta peak height",
                 stn_burst_rate="Beta burst rate (per s)", stn_burst_dur="Beta burst duration (s)", stn_env_cv="Beta envelope variability", stn_ap_exp="Aperiodic exponent")
    n = len(names)
    for i, key in enumerate(names):
        q = pick(r["other_statistics"], statistic=key)
        c, h, yy = (q["obs_lo"] + q["obs_hi"]) / 2, (q["obs_hi"] - q["obs_lo"]) / 2, n - 1 - i
        a.plot([-1, 1], [yy, yy], color=LG, lw=5, solid_capstyle="butt", zorder=1)
        a.plot([(q["observed"] - c) / h], [yy], "|", color="k", ms=9, mew=1.4, zorder=3)
        a.plot([(q["model_at_match"] - c) / h], [yy], "s", color=LEVO["matched"], ms=5, mec="k", mew=0.6, zorder=4)
    a.set_yticks(range(n), list(names.values())[::-1])
    a.set_xticks([-1, 0, 1], ["lower", "middle", "upper"])
    a.set(xlim=(-1.35, 1.35), ylim=(-0.6, 8.6), xlabel="Position in the observed 95% interval")
    a.plot([], [], "|", color="k", ms=9, mew=1.4, label="Observed")
    a.plot([], [], "s", color=LEVO["matched"], mec="k", mew=0.6, ms=5, label="Model, matched")
    a.legend(loc="upper center", ncols=2, fontsize=7, columnspacing=1, handletextpad=0.2, borderaxespad=0)
    letters(ax, (-0.42, -0.3, -0.95))
    return fig


# ================================================================ Figure 3: coherence and the route fit (notebooks 14, 15)
def fig3():
    r14, r15 = load("14_coherence_target"), load("15_route")
    coh = duesseldorf_hemispheres("coh_beta")
    fig, ax = plt.subplots(1, 3, figsize=(W - 0.1, 2.8), gridspec_kw=dict(width_ratios=[0.95, 0.75, 1.2]), layout="constrained")
    states = (("MedOff", "OFF"), ("MedOn", "ON"))

    a = ax[0]
    for i, (med, c) in enumerate(states):
        v = np.sort(coh[med].dropna().values)
        q = pick(r14["group"], measure="|coherency|, selected sensor", med=med)
        a.plot(i + np.linspace(-0.24, 0.24, len(v)), v, "o", ms=2.8, color=CO[c], alpha=0.75, mew=0)
        a.plot([i - 0.32, i + 0.32], [q["observed"]] * 2, color="k", lw=1.6)
        a.plot([i - 0.38, i + 0.38], [q["chance"]] * 2, color=CEILC, lw=1.3, ls="--")
    a.plot([], [], color="k", lw=1.6, label="Median")
    a.plot([], [], color=CEILC, ls="--", lw=1.3, label="Chance level")
    a.legend(loc="upper left", fontsize=7.5, borderaxespad=0)
    a.set_xticks([0, 1], ["OFF", "ON"])
    a.set(ylim=(0, 0.62), xlim=(-0.5, 1.5), ylabel="STN–MEG beta coherence")

    a = ax[1]
    for i, (med, c) in enumerate(states):
        m, lo, hi = triplet(pick(r14["delay"], med=med), "median_delay", "lo", "hi")
        a.errorbar([m], [1 - i], xerr=[[m - lo], [hi - m]], fmt="o", color=CO[c], ms=5.5, lw=1.6)
    a.plot([0, 0], [-0.6, 1.35], color=GREY, lw=0.8, ls=":")
    a.set_yticks([1, 0], ["OFF", "ON"])
    a.set(ylim=(-0.6, 1.8), xlim=(-34, 18), xticks=[-30, -15, 0, 15], xlabel="Delay (ms)")
    a.text(-17, 1.42, "Cortex\nleads", fontsize=7.5, color=GREY, ha="center")
    a.text(9, 1.42, "STN\nleads", fontsize=7.5, color=GREY, ha="center")

    a = ax[2]
    rows = [(f"{n}, {s}", f"{k}_{s}") for n, k in (("Excess coherence", "excess"), ("Delay", "delay"), ("MEG beta", "meg_beta")) for s in ("OFF", "ON")]
    for i, (_, key) in enumerate(rows):
        q, y = pick(r15["F1_table"], target=key), 5 - i

        def at(v):
            return (v - q["lo"]) / (q["hi"] - q["lo"])

        a.plot([0, 1], [y, y], color=LG, lw=6, solid_capstyle="butt")
        a.plot([at(q["median"])], [y], "|", color="k", ms=10, mew=1.5)
        a.plot([at(q["best_model"])], [y + 0.16], "s", color=CTX, ms=4.6, mec="k", mew=0.5)
        a.plot([at(q["no_route"])], [y - 0.16], "o", color="white", ms=4.8, mec=CTX, mew=1.3)
    a.set_yticks(range(6), [q[0] for q in rows][::-1])
    a.set_xticks([0, 1], ["lower", "upper"])
    a.set(xlim=(-0.12, 1.12), ylim=(-0.6, 7.6), xlabel="Position in the observed 95% interval")
    h = [a.plot([], [], "|", color="k", ms=9, mew=1.5)[0], a.plot([], [], "s", color=CTX, mec="k", mew=0.5, ms=4.6)[0],
         a.plot([], [], "o", color="white", mec=CTX, mew=1.3, ms=4.8)[0]]
    a.legend(h, ["Observed", "Best model, with route", "Best model, no route"], loc="upper right", fontsize=7.5, handletextpad=0.2, borderaxespad=0, labelspacing=0.25)
    letters(ax, (-0.3, -0.25, -0.6))
    return fig


# ================================================================ Figure 4: scalp visibility (notebook 16b)
def fig4():
    """Planned test (g <= 1, notebook 16b) and later simulations (g = 2 and 4, notebook 22)."""
    r, n22 = load("16b_q1"), load("22_stronger_routes_and_scalp")
    gs = np.array([0.25, 0.5, 0.75, 1, 2, 4])
    q = {k: [pick(n22["covariance"], levodopa=k, g=g, covariance="Ledoit-Wolf") for g in gs] for k in LEVO}
    n = {k: [pick(n22["patients"], levodopa=k, g=g)["at_least_patients"] for g in gs] for k in LEVO}
    noise = [max(pick(n22["null"], levodopa=k, g=g)["null_95"] for k in LEVO) for g in gs]
    control = r["control"]["D"]
    fig, ax = plt.subplots(1, 3, figsize=(W - 0.1, 2.95), gridspec_kw=dict(width_ratios=[1.35, 0.95, 1]), layout="constrained")

    a = ax[0]
    for j, k in enumerate(LEVO):
        d, up = np.array([c["D"] for c in q[k]]), np.array([c["upper95"] for c in q[k]])
        a.errorbar(gs * 2 ** ((j - 1) * 0.13), d, yerr=[np.zeros(len(gs)), up - d], fmt=MK[k], color=LEVO[k], ms=5, mec="k", mew=0.5, lw=1.4, label=LBL[k])
    a.plot(gs, noise, color=GREY, ls=":", lw=1.4, label="Simulation noise")
    a.axhline(0.2, color="k", ls="--", lw=1)
    a.text(0.195, 0.208, "Threshold", fontsize=7.5)
    a.plot([0.5], [control], "D", color=CTX, ms=6, mec="k", mew=0.6)
    a.text(0.58, control - 0.009, "Cortical control", fontsize=7.5, color=CTX)
    a.set(ylim=(0, 0.72), ylabel="Scalp EEG change $D$")
    a.legend(loc="upper left", fontsize=7.5, ncols=2, columnspacing=1, handletextpad=0.3, borderaxespad=0, labelspacing=0.3)

    for k in LEVO:
        ax[1].plot(gs, [c["stn_beta_ratio"] for c in q[k]], "-" + MK[k], color=LEVO[k], ms=5, mec="k", mew=0.5, lw=1.2)
        ax[2].plot(gs, n[k], "-" + MK[k], color=LEVO[k], ms=5, mec="k", mew=0.5, lw=1.2)
    ax[1].axhline(1, color=GREY, lw=0.8, ls=":")
    ax[1].set(ylim=(0, 1.08), ylabel="STN beta power, ON / OFF")
    c = pick(n22["patients"], levodopa="cortical control")["at_least_patients"]
    ax[2].axhline(c, color=CTX, lw=1.1, ls="-.")
    ax[2].text(0.21, c * 1.15, "Cortical control", fontsize=7.5, color=CTX)
    ax[2].set_yscale("log")
    ax[2].set_ylim(6, 4000)
    ax[2].set_yticks([10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1k", "3k"])
    ax[2].set_ylabel("Smallest number of patients\n(80% power)")
    for a in ax:
        a.axvspan(1.41, 5.6, color=BASE, zorder=0, lw=0)
        a.set_xscale("log", base=2)
        a.set_xlim(0.18, 5.6)
        a.set_xticks(gs, ["0.25", "0.5", "", "1", "2", "4"])
        a.minorticks_off()
        a.set_xlabel("Route strength $g$")
    letters(ax, (-0.2, -0.28, -0.36))
    return fig


# ================================================================ Figure 5: how much reaches motor cortex (notebooks 21, 22)
def fig5():
    n21, n22 = load("21_ceiling_robustness"), load("22_stronger_routes_and_scalp")
    gs = np.array([1, 1.5, 2, 3, 4, 6, 8, 12])
    fig, ax = plt.subplots(1, 3, figsize=(W - 0.1, 3.0), gridspec_kw=dict(width_ratios=[1, 1.2, 1.1]), layout="constrained")

    a = ax[0]
    for g, c, mk in ((8, "#5E1F0C", "D"), (4, CTX, "s"), (1, "#E3A48F", "o")):
        r = pick(n22["A"], levodopa="strongest", g=g)
        y = [-r[k] for k in ("STN_pct", "GPi_pct", "thalamus_pct", "M1_pct")]
        a.plot(range(4), y, "-" + mk, color=c, ms=5, mec="k", mew=0.5, lw=1.3, label=f"$g$ = {g}")
    a.set_xticks(range(4), ["STN", "GPi", "Thala-\nmus", "Motor\ncortex"])
    a.set(ylim=(0, 40), xlim=(-0.35, 3.35), ylabel="Fall of beta power, 13–35 Hz (%)")
    a.legend(loc="lower left", fontsize=7.5, handletextpad=0.4, borderaxespad=0.2)

    a = ax[1]
    for k in ("matched", "strongest"):
        r = [pick(n22["A"], levodopa=k, g=g) for g in gs]
        y, lo, hi = (100 * np.array([x[c] for x in r]) for c in ("ratio", "ratio_lo", "ratio_hi"))
        a.errorbar(gs, y, yerr=[y - lo, hi - y], color=LEVO[k], lw=1.2, elinewidth=1.1)
        for g, v, x in zip(gs, y, r):
            a.plot([g], [v], MK[k], color=LEVO[k], mfc=LEVO[k] if x["intact"] else "white", ms=5, mec="k" if x["intact"] else LEVO[k], mew=0.5 if x["intact"] else 1.1, zorder=3)
    full = [r for r in n22["B"] if r["inhibition"] == "full range"]
    for rows, dx, mk, c in ((full, 1.13, "P", SCP), (n21["C"], 1.27, "X", NMC)):
        a.plot([r["g"] * dx for r in rows], [100 * r["ratio"] for r in rows], mk, color=c, ms=6, mec="k", mew=0.5, zorder=4)
    a.axhline(50, color="k", ls="--", lw=1)
    a.text(0.93, 51.3, "Half of the STN effect", fontsize=7.5)
    a.set(ylim=(0, 80), ylabel="Share of the STN effect in motor cortex (%)")
    h = [plt.Line2D([], [], color=LEVO[k], marker=MK[k], ms=5, mec="k", mew=0.5, label=k.capitalize()) for k in ("matched", "strongest")]
    h += [plt.Line2D([], [], color=c, marker=mk, ls="", ms=6, mec="k", mew=0.5, label=t) for mk, c, t in (("P", SCP, "Any inhibition"), ("X", NMC, "Random constants"))]
    a.legend(handles=h, loc="upper left", fontsize=7.5, ncols=2, columnspacing=0.8, handletextpad=0.3, borderaxespad=0, labelspacing=0.3)

    a = ax[2]
    for key, ls, mk, t in (("ceiling_high_pct", "--", "v", "20–30 Hz"), ("ceiling_full_pct", "-", "o", "13–35 Hz")):
        r = [pick(n22["A"], levodopa="strongest", g=g) for g in gs]
        y = [x[key] for x in r]
        a.plot(gs, y, ls=ls, color=CEILC, lw=1.3, label=f"Route ceiling, {t}")
        for g, v, x in zip(gs, y, r):
            a.plot([g], [v], mk, color=CEILC, mfc=CEILC if x["intact"] else "white", ms=5, mew=0.9)
        a.plot([1], [100 * (10 ** CEIL["high" if "high" in key else "full"] - 1)], "o", ms=11, mfc="none", mec="k", mew=0.9)
    a.text(1.28, -1.7, "fixed in advance", fontsize=7.5, va="center")
    a.set(ylim=(-20, 0), yticks=[0, -5, -10, -15, -20], ylabel="Change of motor-cortex beta (%)")
    a.legend(loc="lower left", fontsize=7.5, borderaxespad=0.1, handletextpad=0.4)
    for a in ax[1:]:
        a.set_xscale("log", base=2)
        a.set_xlim(0.85, 14.5)
        a.set_xticks(gs, ["1", "", "2", "", "4", "", "8", "12"])
        a.minorticks_off()
        a.set_xlabel("Route strength $g$")
    letters(ax, (-0.27, -0.22, -0.25), 1.0)
    return fig


# ================================================================ Figure 6: patients (notebooks 18, 19)
def forest(a, rows, ceilings):
    n = len(rows)
    for i, (_, (m, lo, hi), c, mk) in enumerate(rows):
        y = n - 1 - i
        a.plot([lo, hi], [y, y], color=c, lw=1.7)
        a.plot([m], [y], mk, color=c, ms=7 if mk == "D" else 5.5, mec="k", mew=0.5)
        a.plot([ceilings[i]] * 2, [y - 0.5, y + 0.5], color=CEILC, ls=(0, (3, 1.5)), lw=1.4)
    a.set_yticks(range(n), [r[0] for r in rows][::-1])
    a.plot([0, 0], [-0.5, n - 0.5], color=GREY, lw=0.8)
    a.plot([HALF] * 2, [-0.5, n - 0.5], color="k", ls=":", lw=1.1)
    a.set_xlabel("Change of beta, ON − OFF (log$_{10}$ units)")


def fig6():
    b = berlin()
    ds = dict(STN=duesseldorf("stn_beta_res"), cortex=duesseldorf("meg_beta_res"))
    be = {g: b.band(g, 13, 35) for g in ds}
    london, pooled, alt = load("18_london")["table"], load("19_three_cohorts")["pooled"], load("19_berlin")["alternatives"]
    n_ds, n_be, n_lo = len(ds["STN"]), len(be["STN"]), load("18_london")["patients"]
    n_all = n_ds + n_be + n_lo
    fig = plt.figure(figsize=(W - 0.12, 5.2))
    top = fig.add_gridspec(1, 3, left=0.085, right=0.99, top=0.95, bottom=0.605, wspace=0.36, width_ratios=[1, 1, 1.12])
    low = fig.add_gridspec(1, 2, left=0.185, right=0.99, top=0.455, bottom=0.085, wspace=0.5, width_ratios=[1.1, 1])
    a1, a2, a3 = [fig.add_subplot(top[0, i]) for i in range(3)]
    a4, a5 = [fig.add_subplot(low[0, i]) for i in range(2)]

    k = (b.F >= 5) & (b.F <= 45)
    for a, g, t in ((a1, "STN", "STN"), (a2, "cortex", "Cortex")):
        y = b.above(g)[..., k]
        for j, (c, ls) in enumerate((("OFF", "-"), ("ON", "--"))):
            m, s = y[:, j].mean(0), stats.sem(y[:, j], axis=0)
            a.plot(b.F[k], m, color=CO[c], lw=1.5, ls=ls, label=c)
            a.fill_between(b.F[k], m - s, m + s, color=CO[c], alpha=0.18, lw=0)
        a.axvspan(13, 35, color=BASE, zorder=0, lw=0)
        a.axhline(0, color=GREY, lw=0.6, ls=":")
        a.set(title=f"{t}, Berlin", xlabel="Frequency (Hz)", ylim=(-0.48, 0.6), yticks=[-0.4, -0.2, 0, 0.2, 0.4, 0.6], xlim=(4, 46), xticks=[10, 20, 30, 40])
    a1.set_ylabel("Power above background\n(log$_{10}$ units)", labelpad=1)
    a1.legend(loc="lower left", fontsize=7.5, ncols=2, columnspacing=1)

    for i, cohort in enumerate((ds, be)):
        for g, col, dx in (("STN", STN, -0.2), ("cortex", CTX, 0.2)):
            d = change(cohort[g])
            rank = np.argsort(np.argsort(d))
            a3.plot(i + dx + (rank / len(d) - 0.5) * 0.26, d, "o", ms=3, color=col, alpha=0.6, mew=0)
            m, lo, hi = ci(d)
            a3.errorbar([i + dx], [m], yerr=[[m - lo], [hi - m]], fmt="_", color="k", ms=11, mew=1.6, lw=1.3)
    a3.axhline(0, color=GREY, lw=0.6, ls=":")
    a3.set_xticks([0, 1], [f"Düsseldorf ({n_ds})", f"Berlin ({n_be})"])
    a3.set(xlim=(-0.5, 1.5), ylim=(-0.48, 0.24), title="13–35 Hz, each patient")
    a3.set_ylabel("Change, ON − OFF\n(log$_{10}$ units)", labelpad=1)
    a3.plot([], [], "o", color=STN, ms=4, label="STN")
    a3.plot([], [], "o", color=CTX, ms=4, label="Cortex")
    a3.legend(loc="lower right", fontsize=7.5, ncols=2, handletextpad=0.1, columnspacing=0.8)

    rows = []
    for name, g, lon, col in (("STN", "STN", "STN", STN), ("Cortex", "cortex", "M1", CTX)):
        rows += [(f"{name}  Düsseldorf ({n_ds})", ci(change(ds[g])), col, "o"),
                 (f"{name}  London ({n_lo})", triplet(pick(london, site=lon, band="full")), col, "o"),
                 (f"{name}  Berlin ({n_be})", ci(change(be[g])), col, "o"),
                 (f"{name}  pooled ({n_all})", triplet(pick(pooled, region=g), "pooled"), col, "D")]
    forest(a4, rows, [CEIL["full"]] * 8)
    a4.set(title="13–35 Hz", xlim=(-0.24, 0.14), ylim=(-0.6, 7.6))
    a4.axhline(3.5, color=LG, lw=0.8)
    rows = [(f"London ({n_lo})", triplet(pick(london, site="M1", band="high")), CTX, "o"),
            (f"Berlin ({n_be})", ci(change(b.band("cortex", 20, 30))), CTX, "o"),
            ("Berlin, relative power", triplet(alt[0]), CTX, "s"), ("Berlin, 5–60 Hz fit", triplet(alt[1]), CTX, "s")]
    forest(a5, rows, [CEIL["high"]] + [CEIL["full"]] * 3)  # notebook 19 used the lower of the two ceilings
    a5.set(title="Cortex, 20–30 Hz (primary band)", xlim=(-0.1, 0.145), ylim=(-1.9, 3.6))
    h = [plt.Line2D([], [], color=CEILC, ls="--", lw=1.4, label="Route ceiling at $g$ = 1"), plt.Line2D([], [], color="k", ls=":", lw=1.1, label="Half of Düsseldorf STN drop")]
    a5.legend(handles=h, loc="lower right", fontsize=7.5, borderaxespad=0)
    letters((a1, a2, a3, a4, a5), (-0.3, -0.2, -0.3, -0.45, -0.52), 1.03)
    return fig


# ================================================================ Figure 7: joint change (notebook 20)
def fig7():
    r, b = load("20_joint_change"), berlin()
    cohorts = [("Berlin", b.band("STN", 13, 35), b.band("cortex", 13, 35)), ("Düsseldorf", duesseldorf("stn_beta_res"), duesseldorf("meg_beta_res"))]
    fig, ax = plt.subplots(1, 3, figsize=(W - 0.1, 2.75), gridspec_kw=dict(width_ratios=[1.1, 0.95, 1.05]), layout="constrained")

    a = ax[0]
    for n, s, c in cohorts:
        x, y, main = change(s), change(c), n == "Berlin"
        a.plot(x, y, "D" if main else "o", ms=4.2, color=CTX if main else "white", mec=CTX if main else GREY, mew=0.9, label=n, zorder=3 if main else 2)
        if main:
            q, xx = stats.linregress(x, y), np.array([x.min(), x.max()])
            a.plot(xx, q.intercept + q.slope * xx, color=CTX, lw=1.2)
    a.axhline(0, color=GREY, lw=0.5)
    a.axvline(0, color=GREY, lw=0.5)
    a.set(xlabel="STN beta change (log$_{10}$ units)", ylabel="Cortical beta change (log$_{10}$ units)", ylim=(-0.135, 0.17))
    a.legend(loc="upper left", fontsize=7.5, handletextpad=0.1, borderaxespad=0)

    a = ax[1]
    rows = [(f"{lab} ({q['patients']})", triplet(q, "spearman"), c, mk) for lab, q, c, mk in (
        ("Berlin", pick(r["cohorts"], cohort="Berlin"), CTX, "o"), ("Düsseldorf", pick(r["cohorts"], cohort="ds004998"), GREY, "o"),
        ("London", pick(r["cohorts"], cohort="London"), GREY, "o"), ("Pooled", r["pooled"], "k", "D"))]
    for i, (_, (m, lo, hi), c, mk) in enumerate(rows):
        a.plot([lo, hi], [3 - i] * 2, color=c, lw=1.6)
        a.plot([m], [3 - i], mk, color=c, ms=6)
    a.axvline(0, color=GREY, lw=0.8, ls=":")
    a.set_yticks(range(4), [q[0] for q in rows][::-1])
    a.set(xlim=(-1, 1), xticks=[-1, -0.5, 0, 0.5, 1], ylim=(-0.5, 3.5), xlabel="Spearman correlation")

    a, ticks = ax[2], []
    g1 = pick(r["model_stn_to_cortex"], g=1.0)
    blocks = (("STN→cortex", (g1, r["favoured_stn_to_cortex"], r["berlin_slopes"]["ctx_per_stn"]), (5, 4, 3)),
              ("Cortex→STN", (r["model_cortex_to_stn"][0], r["favoured_cortex_to_stn"], r["berlin_slopes"]["stn_per_ctx"]), (1.6, 0.6, -0.4)))
    looks = (("model", "#9FC4BD", "o"), ("model, favoured", LEVO["matched"], "s"), ("Berlin", CTX, "D"))
    for name, slopes, ys in blocks:
        for q, y, (lab, c, mk) in zip(slopes, ys, looks):
            m, lo, hi = triplet(q, "slope")
            a.plot([lo, hi], [y, y], color=c, lw=1.8)
            a.plot([m], [y], mk, color=c, ms=5.5, mec="k", mew=0.5)
            ticks.append((y, f"{name}, {lab}" if lab == "model" else lab))
    a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    a.axvline(0, color=GREY, lw=0.8, ls=":")
    a.set(xlim=(-0.05, 1.12), ylim=(-0.9, 5.5), xlabel="Slope of the joint change")
    a.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0.00", "0.25", "0.50", "0.75", "1.00"])
    letters(ax, (-0.3, -0.5, -0.72))
    return fig


# ================================================================ Figure S1: admissible route settings (notebook 12b)
def figS1():
    sweep = load("12b_phase_a_dev1")["sweep"]
    taus, wi, wt = (sorted({q[k] for q in sweep}) for k in ("motor_tau", "w_it", "w_tc"))
    grid = {t: [[pick(sweep, motor_tau=t, w_it=i, w_tc=j) for j in wt] for i in wi] for t in taus}
    shift = {t: np.array([[q["peak_shift"] for q in row] for row in grid[t]]) for t in taus}
    ok = np.all([[[q["cell_ok"] for q in row] for row in grid[t]] for t in taus], axis=0)
    fig, ax = plt.subplots(1, 3, figsize=(W - 0.1, 2.75), layout="constrained")
    for a, t in zip(ax, taus):
        m = shift[t]
        im = a.imshow(m, cmap="RdBu", vmin=-6, vmax=6, origin="lower", aspect="auto")
        for i in range(len(wi)):
            for j in range(len(wt)):
                c = "white" if abs(m[i, j]) > 3.5 else "black"
                a.text(j, i, minus(m[i, j]).rstrip("0").rstrip(".") if m[i, j] else "0", ha="center", va="center", fontsize=7.5, color=c)
                if not ok[i, j]:
                    a.plot([j + 0.36], [i + 0.32], "x", color=c, ms=4, mew=1.2)
        a.set_xticks(range(len(wt)), [f"{v:g}" for v in wt])
        a.set_yticks(range(len(wi)), [f"{v:g}" for v in wi])
        a.set(title=f"Motor time scale {t:g}", xlabel="Thalamus→cortex gain")
    ax[0].set_ylabel("GPi→thalamus gain")
    fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01).set_label("Shift of the STN peak (Hz)")
    return fig


# ================================================================ Figure S2: parameter recovery (notebook 13b)
def figS2():
    r1 = load("13b_gate_r_dev2")["R1"]
    names = dict(w_GS="GPe→STN coupling", k_d="STN delay and time scale", log10_sig="Noise level", sig_slow="Slow gain fluctuation",
                 w_CS="Cortex→STN gain", route_g="Route strength", w_tc="Thalamus→cortex gain", motor_tau="Motor time scale")
    n = len(names)
    fig, ax = plt.subplots(1, 3, figsize=(W - 0.1, 2.6), sharey=True, layout="constrained")
    for a, key, limit, xlab, xr in zip(ax, ("R2", "coverage90", "sbc_ks_p"), (0.6, 0.9, 0.01), ("Recovery $R^2$", "Coverage of 90% intervals", "Calibration $p$"),
                                       ((-0.05, 1), (0.8, 1), (0.005, 1))):
        for i, p in enumerate(names):
            a.plot([pick(r1, param=p)[key]], [n - 1 - i], "o", ms=6, color=STN if i < 4 else "white", mec=STN, mew=1.3)  # filled: core parameters
        a.axvline(limit, color=CEILC, ls="--", lw=1.2)
        a.set(xlim=xr, xlabel=xlab, ylim=(-0.6, n - 0.4))
    ax[2].set_xscale("log")
    ax[2].set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    ax[0].set_yticks(range(n), list(names.values())[::-1])
    return fig


# ================================================================ Figure S3: planning of the Oxford test (notebooks 17, 17b)
def figS3():
    r17, tests = load("17_oxford_draft"), load("17b_oxford_decision")["tests"]
    fig, ax = plt.subplots(1, 3, figsize=(W - 0.1, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.15]), layout="constrained")
    a, size = ax[0], [0.5, 0.75, 1.0]
    for d, sty, c, lab in (("sandiego", "-o", SCP, "San Diego noise"), ("newmexico", "--s", NMC, "New Mexico noise")):
        a.plot(size, [pick(r17["power"], dataset=d, stn_effect=s, scalp_level=1.0, world="model")["both"] for s in size], sty, color=c, ms=5, label=lab)
    a.axhline(0.8, color="k", ls=":", lw=1)
    a.text(0.49, 0.82, "Adequate power", fontsize=7.5)
    a.set(ylim=(0, 1), xlim=(0.45, 1.05), xlabel="STN effect relative to Düsseldorf", ylabel="Power, 14 patients assumed")
    a.set_xticks(size, ["0.50", "0.75", "1.00"])
    a.legend(loc="upper left", bbox_to_anchor=(0, 0.76), fontsize=7.5)

    a = ax[1]
    bars = (("power_sandiego", SCP, "Power, San Diego noise"), ("power_newmexico", NMC, "Power, New Mexico noise"), ("false_pass", LG, "Highest false-pass rate"))
    for i, t in enumerate("AB"):
        for dx, (key, c, _) in zip((-0.25, 0, 0.25), bars):
            v = tests[t][key]
            a.bar(i + dx, v, width=0.23, color=c, edgecolor="k", lw=0.5)
            a.text(i + dx, v + 0.012, f"{v:.2f}", ha="center", fontsize=7)
    a.axhline(0.8, color="k", ls=":", lw=1)
    a.set(ylim=(0, 1), ylabel="Share of cohorts that pass, 6 patients")
    a.set_xticks([0, 1], ["STN against\nscalp", "Scalp only"])
    a.legend(handles=[mp.Patch(fc=c, ec="k", lw=0.5, label=lab) for _, c, lab in bars], loc="upper left", bbox_to_anchor=(0, 0.77), fontsize=7.5)

    a = ax[2]
    for i, key in enumerate(("stn_beta_change", "scalp_beta_change", "coherence_change")):
        for j, k in enumerate(LEVO):
            m, lo, hi = triplet(r17["predictions"][k][key], "median", "lo90", "hi90")
            y = (2 - i) * 4 - j
            a.plot([lo, hi], [y, y], color=LEVO[k], lw=1.6)
            a.plot([m], [y], MK[k], color=LEVO[k], ms=5, mec="k", mew=0.5, label=LBL[k] if i == 0 else None)
    a.axvline(0, color=GREY, lw=0.8, ls=":")
    a.set_yticks([7, 3, -1], ["STN\nbeta", "Scalp\nbeta", "STN–scalp\ncoherence"])
    a.set(ylim=(-3, 11.5), xlabel="Predicted change, ON − OFF")
    a.legend(loc="upper left", fontsize=7.5, borderaxespad=0, labelspacing=0.2)
    letters(ax, (-0.25, -0.25, -0.35))
    return fig




# ================================================================ Figure S4: ceiling fixed in advance (notebook 18)
def figS4():
    table = load("18_prediction")["table"]
    measures = {q["measure"] for q in table}
    bare = next(m for m in measures if "bare" in m)
    above = next(m for m in measures if "above" in m)
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.8), layout="constrained")
    for a, band, t in zip(ax[:2], ("high", "full"), ("20–30 Hz", "13–35 Hz")):
        for me, ls in ((bare, "-"), (above, ":")):
            for k in ("matched", "strongest"):
                y = [pick(table, band=band, measure=me, levodopa=k, g=g)["change"] for g in G]
                a.plot(G, y, ls=ls, marker=MK[k], color=LEVO[k], mfc=LEVO[k] if me == bare else "white", ms=5, mew=0.9, lw=1.2)
        a.axhline(CEIL[band], color=CEILC, ls="--", lw=1.3)
        a.axhline(0, color=GREY, lw=0.6)
        a.text(0.24, CEIL[band] - 0.00085, f"Route ceiling {minus(CEIL[band], 4)}", fontsize=7.5, color=CEILC)
        a.set(ylim=(-0.0138, 0.0012), xlim=(0.18, 1.07), xlabel="Route strength $g$", title=t)
        a.set_xticks(G, ["0.25", "0.50", "0.75", "1.00"])
    ax[0].set_ylabel("Change of motor-cortex beta\n(log$_{10}$ units)")
    h = [plt.Line2D([], [], color=LEVO[k], marker=MK[k], ms=5, label=f"{k.capitalize()}, {n}", **s) for k in ("matched", "strongest")
         for n, s in (("bare", {}), ("with background", dict(mfc="white", ls=":")))]
    fig.legend(handles=h, loc="outside lower left", ncols=2, fontsize=7.5, columnspacing=1.2, handletextpad=0.4)

    letters(ax, (-0.32, -0.2), 1.03)
    return fig


# ================================================================ Figure S5: one constant at a time (notebook 21)
def figS5():
    r = load("21_ceiling_robustness")
    rows = sorted(r["B"], key=lambda q: q["change"])
    names = {"D1 to GPi": "D1 to GPi", "Split: thalamus-cortex gain": "Split of $g$: gain thalamus→cortex"}
    fig, a = plt.subplots(figsize=(5.8, 6.6), layout="constrained")
    pc = lambda v: 100 * (10 ** v - 1)
    n = len(rows)
    for i, q in enumerate(rows):
        ref = q["setting"] == "reference"
        a.plot([pc(q["lo95"]), pc(q["hi95"])], [n - 1 - i] * 2, color="k" if ref else GREY, lw=1.4)
        a.plot([q["M1_pct"]], [n - 1 - i], "D" if ref else "o", color="k" if ref else CTX, ms=5.5 if ref else 4.5, mec="k", mew=0.5)
    lab = []
    for q in rows:
        t = "Constants of the paper" if q["setting"] == "reference" else q["setting"].replace(" to ", "→").replace(" x", " ×")
        for k, v in names.items():
            t = t.replace(k, v)
        lab.append(t[0].upper() + t[1:])
    a.set_yticks(range(n), lab[::-1])
    a.axvline(0, color=GREY, lw=0.8, ls=":")
    a.axvline(pc(CEIL["full"]), color=CEILC, ls="--", lw=1.3)
    a.axvline(pc(r["R2_limit"]), color="k", ls=":", lw=1.1)
    a.set(ylim=(-0.8, n + 1.1), xlim=(-6.5, 0.4), xlabel="Change of motor-cortex beta, 13–35 Hz (%)")
    a.text(pc(CEIL["full"]) + 0.07, n - 0.2, "Ceiling fixed in advance", fontsize=7.5, color=CEILC)
    a.text(pc(r["R2_limit"]) - 0.07, n + 0.25, "Twice\nthe ceiling", fontsize=7.5, ha="right", va="center")
    return fig


FIGURES = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7, "S1": figS1, "S2": figS2, "S3": figS3, "S4": figS4, "S5": figS5}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("which", nargs="*", help="1-7, S1-S5; all if left out")
    p.add_argument("--berlin", help="path of the Berlin Source Data zip (figures 6 and 7)")
    arg = p.parse_args(argv)
    BERLIN["path"] = arg.berlin
    OUT.mkdir(parents=True, exist_ok=True)
    for name in arg.which or FIGURES:
        style()
        fig = FIGURES[name.upper()]()
        fig.savefig(OUT / f"fig{name.upper()}.png")
        plt.close(fig)
        print("saved", OUT / f"fig{name.upper()}.png")


if __name__ == "__main__":
    main()
