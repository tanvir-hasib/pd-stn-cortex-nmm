"""The example run of Figure 1c,d: the whole-brain model at median OFF parameters, route strength 1, eight noise seeds.

An illustration only; it enters no test. Its output, fig1_example.npz, is in this folder, so the figures can be drawn
without running this script. Needs the fsaverage template (downloaded by MNE). Run: python simulate_fig1_example.py
"""
from pathlib import Path

import mne
import numpy as np

from common import FACTOR, HERE, ROOT
from bgtc import params_from_v51
from bgtc_net import simulate_net
from nmm_v51 import ParamsV51, load_hcp_dk68, network_from_connectome
from observation import MOTOR_DK
from ox_scalp import psd_epochs

SEEDS, FS = 8, 250

if __name__ == "__main__":
    mne.set_log_level("ERROR")
    sd = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent
    labels = [x for x in mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=sd) if not x.name.startswith(("unknown", "corpuscallosum"))]
    labels = sorted(labels, key=lambda x: (x.hemi, x.name))
    roi = [x.name for x in labels]
    assert len(roi) == 68
    surf = {h: mne.read_surface(sd / "fsaverage" / "surf" / f"{h}.white") for h in ("lh", "rh")}
    xyz = np.array([surf[x.hemi][0][x.vertices].mean(0) / 1000 for x in labels])
    net = network_from_connectome(load_hcp_dk68(ROOT / "data", roi), xyz, roi, MOTOR_DK)

    factors = [1.0, round(FACTOR["matched"], 3), round(FACTOR["strongest"], 3)]  # OFF, matched, strongest
    n = SEEDS * len(factors)

    def one(v):
        return np.full(n, v, np.float32)

    theta = dict(  # median OFF parameters; the GPe->STN factor is applied through loop_gain
        ei_gain=one(1), G=one(0.5), motor_tau_scale=one(0.6), w_bc=one(0), w_gs=one(1.89),
        loop_gain=np.repeat(factors, SEEDS).astype(np.float32), w_cs=one(1.46), k_d=one(0.83),
        sig_bg=one(10**-0.188), sig_slow=one(0.368), w_tc=one(1.14), w_it=one(1 / 1.14),
    )
    r = simulate_net(net, params_from_v51(ParamsV51(P=1.97)), theta, 60.0, transient=2.0, seed=1, copies=len(factors), device="cpu")

    names = list(np.array(roi)[net.motor])
    m1 = r["E16"][:, net.motor].astype(np.float32)[:, [names.index(q) for q in ("precentral-lh", "precentral-rh")]]
    stn = np.asarray(r["S"], np.float32)
    f, p_stn = psd_epochs(stn.astype(float))
    _, p_m1 = psd_epochs(m1.astype(float))
    p_m1 = p_m1.mean(1)

    def mean_log(p):  # OFF and matched levodopa, mean over seeds
        return np.log10(p[:, f > 0]).reshape(len(factors), SEEDS, -1).mean(1)[:2]

    seed = 2  # the seed whose traces are drawn
    np.savez_compressed(
        HERE / "fig1_example.npz", fs=FS, f=f[f > 0], stn_spectrum=mean_log(p_stn), m1_spectrum=mean_log(p_m1),
        stn_trace=np.stack([stn[q * SEEDS + seed] for q in (0, 1)]), m1_trace=np.stack([m1[q * SEEDS + seed].mean(0) for q in (0, 1)]),
        W=net.W, xyz=xyz, roi=np.array(roi),
    )
    print("saved", HERE / "fig1_example.npz")
