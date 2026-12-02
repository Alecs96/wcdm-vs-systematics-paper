"""
Systematic-error mocks against the linear-model prediction (early mocks with SH0ES;
not used in the letter).

    python analysis/systematic_mocks.py

Mocks: mocks/make_mocks.py sys-step / sys-sh0es (LCDM truth plus a supernova
offset, same noise as the w-1.00 mocks), fitted with
`mocks/fit_mock.py <label> <id> <model> minimize [--data desi|sn]`. The
w-1.00 mocks fitted the same way are the reference without an offset.

Per universe: the mean best-fit w, the rate at which each tool says wCDM (its
cut on delta chi2; ln B's cut is the real data's, 7.08), and how often
the DESI-supernova tension test flags the mock (best-fit statistic
chi2_both - chi2_DESI - chi2_SN in LCDM, p < 0.05 with 2 degrees of freedom:
H0 and Omega_m). Each is shown next to its prediction from the linear model
(analysis/systematics.py) for the same offset.

DIC and ln B need chains, run on a subset (`mpirun -n 4 python
mocks/fit_mock.py <label> <id> <model> mcmc`). For them the question is
whether they still act as fixed cuts on delta chi2 when the data carry an
offset: the residuals DIC - (delta chi2 - 2) and
ln B - (cut - delta chi2) / 2, with cut = 2 ln(prior width / (sqrt(2 pi) sigma_w))
per mock, compared with the same residuals on the w-1.00 mocks.
"""

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, chi2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

LABELS = ("w-1.00", "sys-step", "sys-sh0es")
CUTS = {"AIC/DIC": 2.0, "BIC, BAO": np.log(13), "dchi2 test": 3.84, "ln B": 7.08,
        "BIC, all": np.log(1671)}
TENSION_DOF = 2
CHAIN_MOCKS = 20          # mocks checked with chains (fewer if not all have chains)
FITS = {"both": "minimize", "DESI": "minimize_desi", "SN": "minimize_sn"}


def load(label):
    """chi2_min for every finished mock, model and data subset; best-fit w."""
    rows = []
    for folder in sorted(glob.glob(os.path.join(ROOT, "runs", label, "mock_*"))):
        row = {}
        for model in ("lcdm", "wcdm"):
            for name, sub in FITS.items():
                path = os.path.join(folder, model, sub, "result.json")
                if not os.path.exists(path):
                    break
                with open(path) as f:
                    r = json.load(f)
                row[f"{model} {name}"] = r["chi2_min"]
                if (model, name) == ("wcdm", "both"):
                    row["w"] = r["best_fit"]["w0_fld"]
        if len(row) == 7:
            rows.append(row)
    return rows


def predict(label):
    """Linear-model bias in w, lambda and tension non-centrality for this offset."""
    from analysis.fitcheck import STEPS
    from analysis.systematics import case, linear_model
    from mocks.make_mocks import SYSTEMATICS, load_universe, sn_offset, systematic_of, universe_supernovae

    jac, cov, nb, ns = linear_model(load_universe(label), universe_supernovae(label))
    delta = np.zeros(nb + ns + 1)
    if label in SYSTEMATICS:
        delta[nb:nb + ns] = sn_offset(systematic_of(label))
    desi = np.ones(nb + ns + 1, bool)
    desi[nb:nb + ns] = False
    return case(jac, cov, np.ones(nb + ns + 1, bool), desi, delta, list(STEPS).index("w0_fld"))


def rate(flags):
    flags = np.asarray(flags, bool)
    ci = binomtest(int(flags.sum()), len(flags)).proportion_ci(method="exact")
    return f"{100 * flags.mean():3.0f}% [{100 * ci.low:2.0f}-{100 * ci.high:3.0f}]"


def predicted_rate(cut, lam, dof=1):
    from scipy.stats import ncx2
    return 100 * (ncx2.sf(cut, dof, lam) if lam > 1e-12 else chi2.sf(cut, dof))


def chain_residuals(label, ids):
    """DIC and ln B against their delta chi2 relation, per mock with chains.

    Columns: the two residuals, the mock's ln B cut on delta chi2, whether the
    DIC and ln B verdicts differ from their delta chi2 cuts (1) or not (0), then
    the mock's id, delta chi2, delta DIC, ln B and (w_mean + 1) / sigma_w.
    """
    from analysis.collect import mock_row

    out = []
    for i in ids:
        folder = os.path.join(ROOT, "runs", label, f"mock_{i:03d}")
        if not all(os.path.exists(os.path.join(folder, m, "mcmc", "result.json")) for m in ("lcdm", "wcdm")):
            continue
        r = mock_row(label, i)
        cut = 2 * np.log((-0.3 + 3) / (np.sqrt(2 * np.pi) * r["w_std"]))   # prior on w [-3, -0.3]
        out.append((r["delta_dic"] - (r["delta_chi2"] - 2), r["lnB_sddr"] - (cut - r["delta_chi2"]) / 2, cut,
                    (r["delta_dic"] > 0) != (r["delta_chi2"] > 2), (r["lnB_sddr"] < 0) != (r["delta_chi2"] > cut),
                    i, r["delta_chi2"], r["delta_dic"], r["lnB_sddr"], (r["w_mean"] + 1) / r["w_std"]))
    return np.array(out)


def main():
    for label in LABELS:
        rows = load(label)
        if not rows:
            print(f"\n{label}: no finished mocks")
            continue
        p = predict(label)
        dchi2 = np.array([r["lcdm both"] - r["wcdm both"] for r in rows])
        tension = np.array([r["lcdm both"] - r["lcdm DESI"] - r["lcdm SN"] for r in rows])
        w = np.array([r["w"] for r in rows])
        print(f"\n=== {label}: {len(rows)} mocks (measured [95% range]   linear-model prediction)")
        print(f"  best-fit w        mean {w.mean():+.3f} +- {w.std(ddof=1) / np.sqrt(len(w)):.3f}"
              f"   predicted {-1 + p['bias_w']:+.3f}")
        print(f"  delta chi2        mean {dchi2.mean():.2f}   predicted {1 + p['lambda']:.2f}")
        for name, cut in CUTS.items():           # DIC and ln B: their delta chi2 cuts, not measured
            tag = " (dchi2-cut surrogate)" if name in ("AIC/DIC", "ln B") else ""
            print(f"  {name:16s}  {rate(dchi2 > cut)}   {predicted_rate(cut, p['lambda']):3.0f}%{tag}")
        print(f"  tension statistic mean {tension.mean():.2f}   predicted {TENSION_DOF + p['tension_lcdm']:.2f}")
        print(f"  tension flagged   {rate(chi2.sf(tension, TENSION_DOF) < 0.05)}"
              f"   {predicted_rate(chi2.isf(0.05, TENSION_DOF), p['tension_lcdm'], TENSION_DOF):3.0f}%")
        res = chain_residuals(label, range(CHAIN_MOCKS))
        if len(res):
            print(f"  with chains ({len(res)} mocks): DIC - (dchi2 - 2) {res[:, 0].mean():+.2f} +- {res[:, 0].std(ddof=1):.2f};"
                  f" ln B - (cut - dchi2)/2 {res[:, 1].mean():+.2f} +- {res[:, 1].std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
