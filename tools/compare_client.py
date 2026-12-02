"""
Compare CLiENT with the true-likelihood results for one model on the real data:
the posterior, and the statistical tools computed from each.

    python tools/compare_client.py lcdm          (run with the CLiENT environment)

Needs, under runs/real/<model>/: the MCMC chains and best fit (mcmc/), and a
CLiENT run sampled at T = 1 (client/<date>_<model>/posterior_T1.npy).

The emulator is trained on Cobaya's log-POSTERIOR, which includes the flat
priors' constant. That constant differs between models, so it is removed
before any chi2 is formed: chi2 = -2 (emulator - log prior).
"""

import glob
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from getdist import MCSamples, chains, loadMCSamples
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "client"))
from likelihood.cobaya_wrapper import CobayaLikelihood
from likelihood.surrogate import EmulatedLikelihood

chains.print_load_details = False
logging.getLogger().setLevel(logging.ERROR)
BURN_IN = 0.3                     # as in tools/summary.py
W_PRIOR_WIDTH = 2.7               # flat prior on w: [-3, -0.3]


def load_emulator(run_dir, true):
    models = os.path.join(run_dir, "trained_models")
    it = max(int(f.split("_it_")[1].split(".")[0])
             for f in os.listdir(models) if f.endswith(".keras"))
    emu = EmulatedLikelihood(
        os.path.join(models, f"trained_model_it_{it}.keras"),
        os.path.join(run_dir, "scalers", f"x_scaler_it_{it}.pkl"),
        os.path.join(run_dir, "scalers", f"y_scaler_it_{it}.pkl"),
    )
    emu.true_likelihood = true
    emu._copy_parameters_from_true_likelihood()
    return emu, it


def density_at(values, weights, x, lo, hi):
    """Posterior density (normalised to unit area) of one parameter at x."""
    s = MCSamples(samples=values[:, None], weights=weights, names=["p"],
                  ranges={"p": [lo, hi]}, settings={"ignore_rows": 0})
    d = s.get1DDensity("p")
    d.normalize("integral")
    return float(d.Prob(x))


def main(model):
    base = os.path.join(ROOT, "runs", "real", model)
    true = CobayaLikelihood(os.path.join(ROOT, "yamls", f"{model}.yaml"))
    cmodel = true.cobaya_model
    names = list(cmodel.parameterization.sampled_params())

    def true_chi2(x):
        return -2 * cmodel.logposterior(dict(zip(names, x))).loglike

    # flat priors: the log prior is the same constant everywhere inside the box
    centre = np.mean(cmodel.prior.bounds(), axis=1)
    log_prior = float(cmodel.prior.logp(centre))

    run_dir = sorted(glob.glob(os.path.join(base, "client", f"*_{model}")))[-1]
    emu, it = load_emulator(run_dir, true)

    def emu_chi2(x):
        x = np.atleast_2d(x)
        return -2 * (emu.predict(x).ravel() - log_prior)

    # --- posteriors ---------------------------------------------------------
    mc = loadMCSamples(os.path.join(base, "mcmc", "chain"), settings={"ignore_rows": BURN_IN})
    t1 = np.load(os.path.join(run_dir, "posterior_T1.npy"))
    t1_names = open(os.path.join(run_dir, "posterior_T1.names")).read().split()
    assert t1_names == names, (t1_names, names)

    print(f"\n=== {model}: CLiENT (iteration {it}) vs MCMC")
    print(f"{'parameter':12s} {'MCMC':>22s} {'CLiENT':>22s} {'shift/sigma':>12s} {'width ratio':>12s}")
    for i, n in enumerate(names):
        m, s = mc.mean(n), mc.std(n)
        me, se = t1[:, i].mean(), t1[:, i].std()
        print(f"{n:12s} {m:>12.5g} +/- {s:<7.2g} {me:>12.5g} +/- {se:<7.2g} "
              f"{(me - m) / s:>12.2f} {se / s:>12.2f}")

    # --- accuracy where the posterior lives ---------------------------------
    rng = np.random.default_rng(0)
    draws = t1[rng.choice(len(t1), 200, replace=False)]
    diff = emu_chi2(draws) - np.array([true_chi2(x) for x in draws])
    print(f"\nemulator chi2 error over 200 posterior draws: mean {diff.mean():+.3f}, "
          f"spread (std) {diff.std():.3f}, mean |.| {np.abs(diff).mean():.3f}, "
          f"max |.| {np.abs(diff).max():.3f}")
    print("  (a constant offset leaves the posterior untouched but enters chi2_min, AIC,"
          " BIC and DIC in full; the spread is what distorts the posterior)")

    # --- best fit -------------------------------------------------------------
    with open(os.path.join(base, "mcmc", "chain.minimum.txt")) as f:
        cols = f.readline().lstrip("#").split()
        row = dict(zip(cols, map(float, f.readline().split())))
    x_true = np.array([row[n] for n in names])
    chi2_true = row["chi2"]
    scale = np.array([mc.std(n) for n in names])
    res = minimize(lambda u: emu_chi2(x_true + u * scale)[0], np.zeros(len(names)),
                   method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 4000})
    x_emu = x_true + res.x * scale
    print(f"\nchi2_min  true (minimiser): {chi2_true:.3f}")
    print(f"          emulator, at its own minimum: {res.fun:.3f}  "
          f"(true chi2 there: {true_chi2(x_emu):.3f})")

    # --- DIC = Dbar + pD, pD = Dbar - D(mean) -------------------------------
    w = mc.weights
    dbar = np.average(mc.getParams().chi2, weights=w)
    mean_mc = np.array([mc.mean(n) for n in names])
    pd = dbar - true_chi2(mean_mc)
    dbar_e = emu_chi2(t1).mean()
    pd_e = dbar_e - emu_chi2(t1.mean(axis=0))[0]
    print(f"\nDIC  MCMC:   Dbar {dbar:.3f}  pD {pd:.3f}  DIC {dbar + pd:.3f}")
    print(f"     CLiENT: Dbar {dbar_e:.3f}  pD {pd_e:.3f}  DIC {dbar_e + pd_e:.3f}")

    # --- Savage-Dickey (wCDM only) -----------------------------------------
    if "w0_fld" in names:
        i = names.index("w0_fld")
        p_mc = density_at(mc.getParams().w0_fld, w, -1.0, -3, -0.3)
        p_e = density_at(t1[:, i], np.ones(len(t1)), -1.0, -3, -0.3)
        print(f"\nSavage-Dickey ln B (LCDM over wCDM): MCMC {np.log(p_mc * W_PRIOR_WIDTH):.3f}, "
              f"CLiENT {np.log(p_e * W_PRIOR_WIDTH):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
