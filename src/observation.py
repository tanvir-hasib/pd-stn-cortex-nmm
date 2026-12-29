"""
Observation model: DK-68 region activity -> EEG sensors -> eLORETA -> parcel time series.

Region mapping is "aligned" (one equivalent dipole per region): every source in a region is
sign-flipped to the region's dominant orientation, so folded regions do not cancel themselves.
Parcels are unions of DK regions that the montage cannot separate (notebook 02 / 03).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import mne
from mne.minimum_norm import make_inverse_operator, apply_inverse_raw
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

MOTOR_DK = ["precentral-lh", "precentral-rh", "paracentral-lh", "paracentral-rh"]


# --------------------------------------------------------------------------
# Template head
# --------------------------------------------------------------------------
def standard_montage():
    """10-05 template positions (MNE >= 1.13 renamed standard_1005 to colin27_1005)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("colin27_1005", "standard_1005"):
            try:
                return mne.channels.make_standard_montage(name)
            except ValueError:
                continue
    raise RuntimeError("No 10-05 template montage found in this MNE version")


def make_info(ch_names, sfreq=250.0):
    """EEG info on template positions, with an average-reference projection."""
    info = mne.create_info(list(ch_names), sfreq, ch_types="eeg")
    info.set_montage(standard_montage())
    raw = mne.io.RawArray(np.zeros((len(ch_names), 10)), info, verbose=False)
    raw.set_eeg_reference("average", projection=True, verbose=False)
    return raw.info


def load_template(subjects_dir=None, spacing="ico4"):
    """fsaverage source space and the 68 Desikan-Killiany labels (sorted: lh then rh, by name)."""
    if subjects_dir is None:
        subjects_dir = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent
    subjects_dir = Path(subjects_dir)
    src = mne.setup_source_space("fsaverage", spacing=spacing, subjects_dir=subjects_dir,
                                 add_dist=False, verbose=False)
    labels = [l for l in mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=subjects_dir, verbose=False)
              if not l.name.startswith(("unknown", "corpuscallosum"))]
    labels = sorted(labels, key=lambda l: (l.hemi, l.name))
    assert len(labels) == 68, len(labels)
    return subjects_dir, src, labels


def forward_fixed(info, src, subjects_dir, head_model="bem"):
    """Fixed-orientation (cortical normal) EEG forward on fsaverage."""
    if head_model == "bem":
        bem = mne.read_bem_solution(Path(subjects_dir) / "fsaverage" / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif",
                                    verbose=False)
    else:  # fallback only: spheres fitted to the electrodes, enlarged so the template cortex fits inside
        radius, r0, _ = mne.bem.fit_sphere_to_headshape(info, dig_kinds=("eeg",), units="m", verbose=False)
        bem = mne.make_sphere_model(r0, radius * 1.3, info, verbose=False)
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False,
                                    mindist=5.0, verbose=False)
    return mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False)


def region_index(fwd, labels):
    """Indices (into the forward's source order) of the sources in each label."""
    s = fwd["src"]
    offs = [0, len(s[0]["vertno"])]
    out = []
    for lab in labels:
        h = 0 if lab.hemi == "lh" else 1
        verts = np.intersect1d(lab.vertices, s[h]["vertno"])
        out.append(offs[h] + np.searchsorted(s[h]["vertno"], verts))
    return out


def dominant_flip(normals):
    """+1/-1 per source so that all share the dominant orientation (as mne.label_sign_flip)."""
    if len(normals) == 0:
        return np.zeros(0)
    _, _, vt = np.linalg.svd(normals, full_matrices=False)
    f = np.sign(normals @ vt[0])
    f[f == 0] = 1.0
    if f.sum() < 0:
        f = -f
    return f


def inverse_kernel(info, fwd, method="eLORETA", lambda2=1.0 / 9.0):
    """Linear inverse operator (n_src, n_ch), average-reference projection included."""
    cov = mne.make_ad_hoc_cov(info, verbose=False)
    inv = make_inverse_operator(info, fwd, cov, loose=0.0, depth=None, fixed=True, verbose=False)
    n_ch = len(info["ch_names"])
    raw = mne.io.RawArray(np.eye(n_ch), info, verbose=False)
    stc = apply_inverse_raw(raw, inv, lambda2, method=method, verbose=False)
    return inv, stc.data


# --------------------------------------------------------------------------
# Region separability -> parcellation
# --------------------------------------------------------------------------
def region_leakage(R, idx, flips, aligned=True):
    """
    Column j: activity in region j (aligned or physical pattern) passed through the resolution
    matrix R and read out in every region with mean-flip; normalised by the column maximum.
    """
    n = len(idx)
    L = np.zeros((n, n))
    for j in range(n):
        x = np.zeros(R.shape[1])
        x[idx[j]] = flips[j] if aligned else 1.0
        est = R @ x
        read = np.array([abs(np.mean(flips[i] * est[idx[i]])) for i in range(n)])
        L[:, j] = read / read.max()
    return L


def separable_parcels(L, thr=0.5):
    """Average-linkage merge until no two parcels leak more than thr into each other (both ways)."""
    S = np.minimum(L, L.T)
    np.fill_diagonal(S, 1.0)
    D = np.clip(1.0 - S, 0.0, None)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    cl = fcluster(Z, t=1.0 - thr, criterion="distance")
    parcels = [list(np.where(cl == c)[0]) for c in np.unique(cl)]
    return sorted(parcels, key=lambda p: p[0])


# --------------------------------------------------------------------------
# Observation model
# --------------------------------------------------------------------------
class ObservationModel:
    def __init__(self, info, fwd, labels, parcels, method="eLORETA", lambda2=1.0 / 9.0):
        self.info = info
        self.ch_names = list(info["ch_names"])
        self.region_names = [l.name for l in labels]
        self.parcels = parcels
        self.parcel_names = ["+".join(self.region_names[i] for i in p) for p in parcels]
        nn = fwd["source_nn"]
        G = fwd["sol"]["data"]
        self.idx = region_index(fwd, labels)
        self.flips = [dominant_flip(nn[i]) for i in self.idx]
        # aligned region mapping: one equivalent dipole per region
        self.G_region = np.stack([(G[:, i] * f).sum(1) for i, f in zip(self.idx, self.flips)], axis=1)
        self.inv, K = inverse_kernel(info, fwd, method, lambda2)
        # parcel readout: mean-flip over all sources of the parcel's regions
        W = np.zeros((len(parcels), G.shape[1]))
        for p, regs in enumerate(parcels):
            v = np.concatenate([self.idx[r] for r in regs])
            W[p, v] = dominant_flip(nn[v]) / len(v)
        self.M = W @ K                                            # (n_parcels, n_ch)
        motor = [self.region_names.index(n) for n in MOTOR_DK]
        self.motor_parcels = sorted({p for p, regs in enumerate(parcels) for r in regs if r in motor})

    def sensors(self, E, noise_frac=0.3, rng=None):
        """E: (B, 68, T) region activity -> (B, n_ch, T) sensors with white noise per simulation."""
        rng = rng or np.random.default_rng()
        sens = np.einsum("cr,brt->bct", self.G_region, E - E.mean(-1, keepdims=True))
        sd = np.median(sens.std(-1), axis=1)[:, None, None]
        return sens + noise_frac * sd * rng.standard_normal(sens.shape)

    def parcel_ts(self, sens):
        """(B, n_ch, T) sensors -> (B, n_parcels, T) eLORETA parcel time series."""
        return np.einsum("pc,bct->bpt", self.M, sens)
