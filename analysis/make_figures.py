"""
Figures 1 and 3 of the letter, drawn one column wide (3.4 in, text at about 8 pt) into
paper/figures/. Figure 2 is drawn by analysis/discrimination.py --figure-only.

    python analysis/make_figures.py

Figure 1 (rates_vs_w.pdf) needs results/table.csv (analysis/collect.py). Figure 3
(tension_split.pdf) reads the real-data fits through analysis/tension.py, so it needs
the run outputs under runs/ and CLASS.
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest, chi2, ncx2  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "paper", "figures")
# figure width (in, one column), base / small / tiny font sizes (pt), legend columns
L = {"w": 3.4, "fs": 8, "small": 7, "tiny": 7, "ncol": 2}

# Okabe-Ito, colour-blind safe, fixed order
C = {"AIC": "#E69F00", "DIC": "#56B4E9", "dchi2": "#0072B2", "lnB": "#CC79A7",
     "BIC": "#009E73", "tension": "#D55E00", "grey": "#999999", "note": "#666666"}
# one marker per tool, so overlapping points stay distinguishable (DIC open)
MARKERS = {"AIC": "o", "DIC": "s", "dchi2": "D", "lnB": "^", "BIC": "v"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})


def ci(flags):
    flags = np.asarray(flags, bool)
    c = binomtest(int(flags.sum()), len(flags)).proportion_ci(method="exact")
    return flags.mean(), flags.mean() - c.low, c.high - flags.mean()


def theory(cut, shift):
    """Rate of delta chi2 > cut for a true w shifted by `shift` sigma_w (non-central chi2_1)."""
    lam = np.asarray(shift) ** 2
    return np.where(lam > 1e-12, ncx2.sf(cut, 1, np.maximum(lam, 1e-12)), chi2.sf(cut, 1))


def rates_vs_w():
    with open(os.path.join(ROOT, "results", "table.csv")) as f:
        rows = list(csv.DictReader(f))
    ws = sorted({float(r["w_true"]) for r in rows})
    rules = [("ΔAIC > 0 (cut 2)", "AIC", lambda r: float(r["delta_aic"]) > 0, 2.0),
             ("ΔDIC > 0 (cut ≈ 2)", "DIC", lambda r: float(r["delta_dic"]) > 0, None),
             ("Δχ² > 3.84", "dchi2", lambda r: float(r["delta_chi2"]) > 3.84, 3.84),
             ("ln B < 0 (cut 7.1)", "lnB", lambda r: float(r["lnB_sddr"]) < 0, 7.08),
             ("ΔBIC > 0, N = all (cut 7.4)", "BIC", lambda r: float(r["delta_bic_all"]) > 0, np.log(1671))]
    # x: the shift of the true w in units of that universe's own sigma_w (mean posterior
    # width over its mocks; it drifts from 0.029 to 0.033 with w), so the theory curve is
    # the same non-central chi2_1 with lambda = x^2 for every universe
    shift = {w: (w + 1) / np.mean([float(r["w_std"]) for r in rows if float(r["w_true"]) == w]) for w in ws}
    fig, ax = plt.subplots(figsize=(L["w"], 3.1))
    grid = np.linspace(-3.3, 3.3, 401)
    for k, (label, key, test, cut) in enumerate(rules):
        x, y, lo, hi = [], [], [], []
        for w in ws:
            p, a, b = ci([test(r) for r in rows if float(r["w_true"]) == w])
            x.append(shift[w] + (k - 2) * 0.04)
            y.append(100 * p), lo.append(100 * a), hi.append(100 * b)
        if cut is not None:
            ax.plot(grid, 100 * theory(cut, grid), color=C[key], lw=1, alpha=0.7)
        ax.errorbar(x, y, yerr=[lo, hi], fmt=MARKERS[key], ms=3.5, color=C[key], elinewidth=0.8,
                    capsize=0, label=label, mec=C[key] if key == "DIC" else "white",
                    mfc="white" if key == "DIC" else C[key], mew=0.8 if key == "DIC" else 0.5)
    ax.set_xlabel("shift of the true w, (w + 1) / σ_w   (in grey is the true w)", labelpad=15,
                  fontsize=L["small"])
    ax.set_ylabel("mocks favouring wCDM (%)")
    ax.set_xticks(range(-3, 4))
    for w in ws:            # true w under each group of points
        ax.annotate(f"{w:.2f}", (shift[w], 0), xycoords=("data", "axes fraction"), xytext=(0, -15),
                    textcoords="offset points", ha="center", va="top", fontsize=L["tiny"], color=C["note"])
    ax.set_ylim(0, 100)
    ax.axvline(0, color=C["grey"], lw=0.5, ls=":")
    fig.legend(loc="upper center", ncol=L["ncol"], bbox_to_anchor=(0.5, 1.0), fontsize=L["fs"],
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.savefig(os.path.join(OUT, "rates_vs_w.pdf"))


def tension_split():
    from analysis.tension import SAMPLES, split, tension

    names = ["Pantheon+", "Union3", "DES-Y5", "DES-Dovekie"]
    parts = []
    for n in names:
        sub, joint = SAMPLES[n]
        parts.append(split(tension(sub, joint, "lcdm"), tension(sub, joint, "wcdm")))
    fig, ax = plt.subplots(figsize=(L["w"], 2.3))
    seg = [("disagreement removed by w", "disagreement removed", C["dchi2"]),
           ("DESI alone", "DESI alone", "#8DAAD0"), ("supernovae alone", "SN alone", "#D6D1C4")]
    for i, p in enumerate(parts):
        left = 0
        for label, key, col in seg:
            v = p[key]
            ax.barh(i, v, left=left, color=col, edgecolor="white", lw=1, label=label if i == 0 else None)
            if v > 0.8:
                ax.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=L["small"],
                        color="white" if key == "disagreement removed" else "black")
            left += v
        ax.text(left + 0.15, i, f"{p['delta chi2 (joint)']:.2f}", va="center", fontsize=L["small"])  # the total
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Δχ² (ΛCDM − wCDM), joint fit")
    ax.set_xlim(0, 12.5)
    fig.legend(loc="upper center", fontsize=L["small"], ncol=L["ncol"], bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.savefig(os.path.join(OUT, "tension_split.pdf"))


if __name__ == "__main__":
    plt.rcParams["font.size"] = L["fs"]
    os.makedirs(OUT, exist_ok=True)
    rates_vs_w()
    tension_split()
