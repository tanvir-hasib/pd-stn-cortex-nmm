"""Style, file locations and saved results shared by the figure scripts.

Every number drawn in the figures is read from results/ or computed from the two source tables; none is typed in here.
"""
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from circuit_obs import aperiodic_fit  # noqa: E402

# ---------------------------------------------------------------- style
STN, CTX, SCP, CEILC, GREY = "#1F5C99", "#C4502E", "#7A4E9E", "#8A6A00", "#6B6B6B"
LG, BASE, NMC = "#C9CDD2", "#E9EDF2", "#5C7F2B"
CO = dict(OFF="#33475B", ON="#D9902F")
LEVO = dict(fitted="#7FB3A8", matched="#2F8577", strongest="#0F4A41")
MK = dict(fitted="o", matched="s", strongest="^")
W = 7.2  # width in inches


def style():
    mpl.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.fontsize": 7.5,
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "axes.linewidth": 0.6, "patch.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def letters(axes, xs, y=1.0):
    """Bold panel letters outside the top left corner of each panel."""
    for a, letter, x in zip(axes, "abcdefgh", xs):
        a.text(x, y, letter, transform=a.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")


def minus(v, digits=2):
    return f"{v:.{digits}f}".replace("-", "−")


# ---------------------------------------------------------------- saved results
def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def pick(rows, **want):
    """The single row of a saved table that matches."""
    hit = [r for r in rows if all(r[k] == v for k, v in want.items())]
    assert len(hit) == 1, f"{len(hit)} rows match {want}"
    return hit[0]


RANGE = load("13c_levodopa_range")
FACTOR = {k: RANGE[k] for k in LEVO}
LBL = {k: f"{k.capitalize()} (×{FACTOR[k]:.2f})" for k in LEVO}
PRED18 = load("18_prediction")
CEIL, HALF = PRED18["ceiling"], PRED18["half_stn_drop"]
G = np.array([0.25, 0.5, 0.75, 1.0])  # route strengths drawn


# ---------------------------------------------------------------- patient data
def ci(d):
    """Mean and 95% t interval over patients."""
    lo, hi = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
    return d.mean(), lo, hi


def change(v):
    return v[:, 1] - v[:, 0]


_DS = pd.read_csv(ROOT / "data" / "ds004998_statistics.csv")  # Duesseldorf, one row per recording (companion repository)


def duesseldorf(measure):
    """Patients x (OFF, ON): mean over the hemispheres recorded in both states."""
    t = _DS.pivot(index=["subject", "side"], columns="med", values=measure).dropna()
    return t.groupby("subject").mean()[["MedOff", "MedOn"]].values


def duesseldorf_hemispheres(measure):
    return _DS.pivot(index=["subject", "side"], columns="med", values=measure)


def find_berlin(path=None):
    """Source Data zip of Binns et al. (2025): given, or searched in the usual folders (as in notebook 19)."""
    if path is not None:
        assert Path(path).exists(), f"not found: {path}"
        return Path(path)
    for b in [ROOT / "data"] + [Path.home() / d for d in ("Downloads", "Desktop", "Documents")] + [ROOT] + list(ROOT.parents)[:3]:
        if b.exists():
            hit = [p for q in ("*.zip", "*/*.zip", "*/*/*.zip") for p in b.glob(q) if "58825_MOESM4" in p.name]
            if hit:
                return hit[0]
    raise SystemExit("Berlin file not found. Run again with: --berlin \"path to 41467_2025_58825_MOESM4_ESM.zip\"")


class Berlin:
    """Published spectra, patients x (OFF, ON) x frequencies, at both sites."""

    def __init__(self, path=None):
        csv.field_size_limit(10**9)
        z = zipfile.ZipFile(find_berlin(path))
        name = [n for n in z.namelist() if n.endswith("Fig2a_Power_OFF_ON_Levodopa.csv") and "__MACOSX" not in n][0]
        rows = list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))

        def num(s):
            return np.array([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)])

        self.F = num(rows[0]["freqs"])
        subjects = sorted({r["sub"] for r in rows})
        d = {(r["ch_regions"], r["sub"], r["med"]): num(r["power"]) for r in rows}
        self.P = {g: np.array([[d[g, s, m] for m in ("Off", "On")] for s in subjects]) for g in ("cortex", "STN")}

    def above(self, site, lo=5.0, hi=45.0):
        """log10 power above the aperiodic fit."""
        p = self.P[site]
        ap, off = aperiodic_fit(self.F, p, lo, hi, fs=500.0)
        return np.log10(p) - (off[..., None] - ap[..., None] * np.log10(self.F))

    def band(self, site, lo, hi):
        return self.above(site)[..., (self.F >= lo) & (self.F <= hi)].mean(-1)
