"""
Fit check: do the real data look like a mock? Needs CLASS
(run where the real-data fits ran), plus results/table.csv for the null mocks.

    python analysis/fitcheck.py

1. Best-fit chi2 of the real data against its spread over the 200 null mocks.
2. The real supernova chi2 at the LCDM best fit (the w-1.00 universe), split
   into calibrators and Hubble-flow redshift bins. Each subset uses its own
   block of the covariance, so its chi2 should be about its number of points.
   "Error scale" = sqrt(chi2 / n): how large the real scatter is against the
   published error bars. The Hubble flow alone reproduces Keeley, Shafieloo &
   L'Huillier (arXiv:2212.07917): chi2 1387 for 1580 points, error bars ~7%
   too large.
3. What that does to the tools. Linear (Fisher) model of the fit around the
   w = -1 universe: if the true SN noise is the published one times the error
   scale of step 2, delta chi2 under pure noise is k times chi2 with 1 degree
   of freedom instead of 1 times, so the false-alarm rate of a cut c is
   P(chi2_1 > c / k). Checked by reproducing sigma_w of the real fit.
   In brackets, the same with the published errors taken as correct (k = 1).
   These are ideal rates, not the rates measured on the null mocks
   (results/rates.txt: Delta chi2 > 3.84 6.0%, ln B 2.0%).
"""

import csv
import os
import sys

import numpy as np
from scipy.stats import chi2, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mocks.make_mocks import fit_info, load_universe, predictions  # noqa: E402

TABLE = os.path.join(ROOT, "results", "table.csv")
LCDM_YAML = os.path.join(ROOT, "yamls", "lcdm.yaml")
Z_BINS = (0, 0.05, 0.1, 0.2, 0.4, 0.7, 3)
STEPS = {"H0": 0.05, "omega_b": 2e-5, "omega_cdm": 2e-4, "w0_fld": 0.005}
CUTS = {"AIC > 0": 2, "BIC > 0, N = BAO": np.log(13), "delta chi2 > 3.84": 3.84,
        "ln B < 0": 7.08, "BIC > 0, N = all": np.log(1671)}


def null_spread(real_chi2):
    with open(TABLE) as f:
        null = np.array([float(r["chi2_min_lcdm"]) for r in csv.DictReader(f)
                         if float(r["w_true"]) == -1.0])
    print(f"\n=== 1. Best-fit chi2, LCDM: real data {real_chi2:.1f}; "
          f"{len(null)} null mocks {null.mean():.1f} +- {null.std(ddof=1):.1f} "
          f"(lowest {null.min():.1f}): real data {(real_chi2 - null.mean()) / null.std(ddof=1):+.1f} sd")


def sn_residuals(params):
    """Real SN residuals at `params`, with M at its best value, as the likelihood
    computes them (its analytic marginalisation over M)."""
    from cobaya.model import get_model

    info = fit_info(LCDM_YAML)
    info.pop("sampler", None)
    model = get_model(info)
    chi2s = {k: -2 * v for k, v in model.loglikes(params, as_dict=True)[0].items()}
    sn = model.likelihood["sn.pantheonplusshoes"]
    cal = np.asarray(sn.is_calibrator, bool)
    mu = 5 * np.log10((1 + sn.zhel) * (1 + sn.zcmb) * sn.provider.get_angular_diameter_distance(sn.zcmb))
    mu[cal] = sn.ceph_dist[cal] - 25.0
    cov = np.array(sn.covs["mag"])
    d = sn.mag - mu
    w = np.linalg.solve(cov, np.ones_like(d))
    r = d - (w @ d) / w.sum()
    return chi2s, r, cov, np.asarray(sn.zcmb), cal


def subsets(z, cal):
    yield "calibrators", cal
    yield "Hubble flow, all", ~cal
    for lo, hi in zip(Z_BINS[:-1], Z_BINS[1:]):
        yield f"  z {lo}-{hi}", ~cal & (z >= lo) & (z < hi)
    yield "all", np.ones_like(cal)


def split(r, cov, z, cal):
    print(f"\n=== 2. Real SN chi2 at the LCDM best fit, by subset")
    print(f"  {'subset':20s} {'n':>5s} {'chi2':>8s} {'gap':>8s} {'error scale':>12s}")
    scale = np.ones(len(r))
    for name, mask in subsets(z, cal):
        rs = r[mask]
        x, n = rs @ np.linalg.solve(cov[np.ix_(mask, mask)], rs), mask.sum()
        print(f"  {name:20s} {n:5d} {x:8.1f} {(x - n) / np.sqrt(2 * n):+7.1f}sd {np.sqrt(x / n):12.3f}")
        if name == "calibrators" or name.startswith("  z"):
            scale[mask] = np.sqrt(x / n)
    return scale


def fisher(params, sn_scales):
    print(f"\n=== 3. Effect on the tools (linear model around w = -1)")
    names = list(STEPS)

    def vector(p):
        pr = predictions(p)
        return np.concatenate([pr[k][0] for k in ("bao", "sn", "bbn")]), pr

    _, pr = vector(params)
    nb, ns = len(pr["bao"][0]), len(pr["sn"][0])
    cols = []
    for k in names:
        up, down = dict(params), dict(params)
        up[k] += STEPS[k]
        down[k] -= STEPS[k]
        cols.append((vector(up)[0] - vector(down)[0]) / (2 * STEPS[k]))
    offset = np.zeros(nb + ns + 1)
    offset[nb:nb + ns] = 1                       # the SN magnitude M
    jac = np.column_stack(cols + [offset])
    cov = np.zeros((nb + ns + 1,) * 2)
    cov[:nb, :nb], cov[nb:nb + ns, nb:nb + ns], cov[-1, -1] = pr["bao"][1], pr["sn"][1], pr["bbn"][1][0, 0]
    icov = np.linalg.inv(cov)
    finv = np.linalg.inv(jac.T @ icov @ jac)
    iw = names.index("w0_fld")
    print(f"  sigma_w of the linear model: {np.sqrt(finv[iw, iw]):.4f}")

    for title, s in [("SN errors scaled by the all-SN value", np.full(ns, sn_scales["all"])),
                     ("SN errors scaled per subset", sn_scales["per point"])]:
        d = np.ones(nb + ns + 1)
        d[nb:nb + ns] = s
        var = (finv @ jac.T @ icov @ (d[:, None] * cov * d[None, :]) @ icov @ jac @ finv)[iw, iw]
        k = var / finv[iw, iw]
        print(f"  {title}: delta chi2 under noise = {k:.3f} x chi2_1")
        for rule, c in CUTS.items():
            a = np.sqrt(c)
            found = norm.sf((a - 2) / np.sqrt(k)) + norm.cdf((-a - 2) / np.sqrt(k))
            print(f"    {rule:18s} cut {c:4.2f}: false alarms {100 * chi2.sf(c / k, 1):4.1f}% "
                  f"(published errors {100 * chi2.sf(c, 1):4.1f}%), found at 2 sigma {100 * found:3.0f}% "
                  f"(published errors {100 * (norm.sf(a - 2) + norm.cdf(-a - 2)):3.0f}%)")


def main():
    params = {k: v for k, v in load_universe("w-1.00").items() if k != "w0_fld"}
    chi2s, r, cov, z, cal = sn_residuals(params)
    null_spread(sum(chi2s.values()))
    print("  by likelihood: " + ", ".join(f"{k} {v:.1f}" for k, v in chi2s.items()))
    per_point = split(r, cov, z, cal)
    all_scale = np.sqrt(r @ np.linalg.solve(cov, r) / len(r))
    fisher(load_universe("w-1.00"), {"all": all_scale, "per point": per_point})


if __name__ == "__main__":
    main()
