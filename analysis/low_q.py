"""
Why is the real Q_wCDM so small? Exploratory checks on the real data without
SH0ES (DESI + BBN + Pantheon+), where Q_wCDM = 0.02: only about 1% of
consistent datasets agree that closely.

    python analysis/low_q.py

1. Where each dataset alone puts (Omega_m, w) in wCDM, from the real
   one-dataset chains (runs/tension), and their difference in units of its
   error: the Gaussian version of Q.
2. The supernova covariance changed in plausible ways, the real data refitted
   jointly and supernovae alone with the multi-start minimiser
   (mocks/fit_mock.py; DESI alone does not depend on it): Q in both models,
   the best-fit w, the supernova chi2, and the chance of a Q_wCDM this small
   for consistent datasets (chi2 with 2 degrees of freedom).
   Fits go to runs/low_q/<variant>/. Shrinking only the diagonal is not an
   option: by 2% it already makes the covariance invalid (not positive
   definite), as many supernovae are observed by several surveys.
"""

import json
import os
import sys

import numpy as np
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("COBAYA_NOMPI", "1")

from analysis.collect import BURN_IN  # noqa: E402

OUT = os.path.join(ROOT, "runs", "low_q")
REAL = os.path.join(ROOT, "runs", "real_noSH0ES_minimize")
VARIANTS = {
    "published covariance": {},
    "errors 6% smaller": {"cov_scale": 0.94 ** 2},
    "errors 10% larger": {"cov_scale": 1.10 ** 2},
    "step z = 0.1, 0.02 mag": {"step_sigma": 0.02},
    "step z = 0.1, 0.05 mag": {"step_sigma": 0.05},
}


def chain_constraints(folder):
    from getdist import chains, loadMCSamples

    chains.print_load_details = False
    s = loadMCSamples(os.path.join(folder, "chain"), settings={"ignore_rows": BURN_IN})
    names = ["Omega_m", "w0_fld"]
    return np.array([s.mean(n) for n in names]), s.cov(names)


def parameter_view():
    desi = chain_constraints(os.path.join(ROOT, "runs", "tension", "bao_bbn", "wcdm", "mcmc"))
    sn = chain_constraints(os.path.join(ROOT, "runs", "tension", "pantheonplus", "wcdm", "mcmc"))
    print("=== 1. wCDM, each dataset alone (chain means +- errors)")
    for name, (mean, cov) in (("DESI + BBN", desi), ("Pantheon+", sn)):
        err = np.sqrt(np.diag(cov))
        print(f"  {name:11s} Omega_m = {mean[0]:.3f} +- {err[0]:.3f}   w = {mean[1]:+.3f} +- {err[1]:.3f}"
              f"   correlation {cov[0, 1] / (err[0] * err[1]):+.2f}")
    diff, cov = desi[0] - sn[0], desi[1] + sn[1]
    q = float(diff @ np.linalg.solve(cov, diff))
    print(f"  difference: Omega_m {diff[0]:+.3f}, w {diff[1]:+.3f}; Gaussian Q = {q:.3f}"
          f" (chance of one this small, chi2_2: {100 * chi2.cdf(q, 2):.1f}%)")


def refit(variant, settings):
    from mocks.fit_mock import keep_only, run_minimize, seed_points
    from mocks.make_mocks import fit_info, load_universe, model_yaml

    base = os.path.join(OUT, variant.replace(" ", "_").replace(",", ""))
    for data in (None, "sn"):
        for model in ("lcdm", "wcdm"):
            out_dir = os.path.join(base, model, "minimize" + (f"_{data}" if data else ""))
            if os.path.exists(os.path.join(out_dir, "result.json")):
                continue
            os.makedirs(out_dir, exist_ok=True)
            info = fit_info(model_yaml(model, "pantheonplus"))
            info["likelihood"]["sn.pantheonplus"].update(settings)
            if data:
                keep_only(info, data)
            run_minimize(info, out_dir, seed_points(model, data, base, load_universe("nosh-w-1.00")), seed=1)
    return base


def load(folder, model, sub):
    with open(os.path.join(folder, model, sub, "result.json")) as f:
        return json.load(f)


def main():
    parameter_view()
    print("\n=== 2. Supernova covariance changed; real data refitted (DESI alone unchanged)")
    print(f"  {'variant':24s} {'w':>7s} {'chi2_SN':>8s} {'dchi2':>6s} {'Q_LCDM':>7s} {'Q_wCDM':>7s} {'P(Q_wCDM this small)':>21s}")
    for variant, settings in VARIANTS.items():
        base = REAL if not settings else refit(variant, settings)
        r = {(m, s): load(base if s != "minimize_desi" else REAL, m, s)
             for m in ("lcdm", "wcdm") for s in ("minimize", "minimize_desi", "minimize_sn")}
        q = {m: r[(m, "minimize")]["chi2_min"] - r[(m, "minimize_desi")]["chi2_min"]
             - r[(m, "minimize_sn")]["chi2_min"] for m in ("lcdm", "wcdm")}
        print(f"  {variant:24s} {r[('wcdm', 'minimize')]['best_fit']['w0_fld']:+7.3f}"
              f" {r[('wcdm', 'minimize_sn')]['chi2_min']:8.1f}"
              f" {r[('lcdm', 'minimize')]['chi2_min'] - r[('wcdm', 'minimize')]['chi2_min']:6.2f}"
              f" {q['lcdm']:7.2f} {q['wcdm']:7.3f} {100 * chi2.cdf(max(q['wcdm'], 0), 2):20.1f}%")


if __name__ == "__main__":
    main()
