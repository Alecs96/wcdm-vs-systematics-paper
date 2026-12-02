#!/usr/bin/env python
"""
Sample the trained CLiENT surrogate at T = 1 to get the physical posterior.

CLiENT's pipeline trains the emulator, but the chains it saves along the way are
TEMPERED (T = 7 by default) -- deliberately broadened so the training explores
beyond the bulk of the posterior. They are not the answer. This script runs
emcee on the trained surrogate at T = 1, which is.

    python sample_posterior.py results/<run_dir> [--iter N]

Also checks the surrogate against the true likelihood at the best-fit point, so
the emulator error is stated rather than assumed.
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import emcee

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from likelihood.surrogate import EmulatedLikelihood
from likelihood.cobaya_wrapper import CobayaLikelihood


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--iter", type=int, default=None, help="which iteration's model")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--walkers", type=int, default=64)
    ap.add_argument("--burn", type=int, default=4000)
    ap.add_argument("--yaml", default=None, help="cobaya yaml, for the accuracy check")
    ap.add_argument("--n_std", type=float, default=None,
                    help="restrict to the training box (CLiENT's n_std); needs --yaml")
    a = ap.parse_args()

    md = os.path.join(a.run_dir, "trained_models")
    its = sorted(int(f.split("_it_")[1].split(".")[0])
                 for f in os.listdir(md) if f.endswith(".keras"))
    it = a.iter if a.iter is not None else max(its)
    print(f"using iteration {it} of {its}")

    emu = EmulatedLikelihood(
        os.path.join(md, f"trained_model_it_{it}.keras"),
        os.path.join(a.run_dir, "scalers", f"x_scaler_it_{it}.pkl"),
        os.path.join(a.run_dir, "scalers", f"y_scaler_it_{it}.pkl"),
    )

    # parameter names and bounds come from the cobaya model
    true = CobayaLikelihood(a.yaml) if a.yaml else None
    if true is not None:
        if a.n_std is not None:              # the emulator knows nothing outside it
            true.restrict_prior(n_std=a.n_std)
        emu.true_likelihood = true
        emu._copy_parameters_from_true_likelihood()
    info = emu.get_parameter_info()
    varying = info["varying"]
    names = list(varying.keys())
    lo = np.array([varying[n]["range"][0] for n in names], dtype=float)
    hi = np.array([varying[n]["range"][1] for n in names], dtype=float)
    ndim = len(names)
    print("parameters:", ", ".join(names))

    # start from the training chain's last position, which is already in the bulk
    import glob
    chains = sorted(glob.glob(os.path.join(a.run_dir, "training_chains", "*.h5")))
    back = emcee.backends.HDFBackend(chains[-1], read_only=True)
    last = back.get_chain()[-1]
    p0 = last[np.random.choice(len(last), a.walkers)]
    p0 += 1e-4 * np.random.randn(*p0.shape) * (hi - lo)
    p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)

    def logpost(x):
        x = np.atleast_2d(x)
        return emu.logpost_array(x)          # T = 1: no tempering

    print(f"\nsampling the surrogate at T=1: {a.walkers} walkers x {a.steps} steps")
    sam = emcee.EnsembleSampler(a.walkers, ndim, logpost, vectorize=True)
    sam.run_mcmc(p0, a.steps, progress=False)
    ch = sam.get_chain(discard=a.burn, flat=True)
    print(f"  acceptance {np.mean(sam.acceptance_fraction):.3f}, "
          f"{ch.shape[0]} samples after burn-in")
    try:
        print(f"  autocorr time max {np.max(sam.get_autocorr_time(quiet=True)):.0f}")
    except Exception:
        pass

    print("\nPOSTERIOR (surrogate, T=1)")
    print("=" * 58)
    for i, n in enumerate(names):
        m, s = ch[:, i].mean(), ch[:, i].std()
        q = np.percentile(ch[:, i], [16, 50, 84])
        print(f"  {n:<12} {m:>10.4f} +/- {s:<9.4f}  [68%: {q[0]:.4f}, {q[2]:.4f}]")
    print("=" * 58)

    np.save(os.path.join(a.run_dir, "posterior_T1.npy"), ch)
    with open(os.path.join(a.run_dir, "posterior_T1.names"), "w") as f:
        f.write("\n".join(names))
    print(f"\nsaved {a.run_dir}/posterior_T1.npy")

    # how good is the surrogate where it matters?
    if true is not None:
        best = ch[np.argmax([logpost(x) for x in ch[::max(1, len(ch)//2000)]])
                  * max(1, len(ch)//2000)]
        idx = np.random.choice(len(ch), 40, replace=False)
        d = []
        for x in ch[idx]:
            pos = dict(zip(names, x))
            d.append(emu._loglkl(pos) - true._loglkl(pos))
        d = np.array(d) * -2          # as delta chi2
        print(f"\nSURROGATE ACCURACY over 40 posterior draws:")
        print(f"  mean |delta chi2| = {np.mean(np.abs(d)):.3f}   "
              f"max = {np.max(np.abs(d)):.3f}   (paper quotes ~0.5)")


if __name__ == "__main__":
    main()
