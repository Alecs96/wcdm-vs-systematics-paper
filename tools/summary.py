"""
Summarise MCMC runs: did the chains converge, and what do they say.

    python tools/summary.py runs/real/lcdm/mcmc runs/real/wcdm/mcmc

For each run folder it prints the last convergence values (R-1 for the means and
for the 95% limits), the number of samples, mean +/- standard deviation of every
sampled parameter, and the lowest chi2 the chains visited. That chi2 is only an
upper bound on the best fit; if the minimiser has run, its result is printed too.

The best-fit chi2 is read from the 'chi2' column of chain.minimum.txt, never
from the 'chi-sq' header of chain.minimum: that header also contains the flat
priors' normalisation, which differs between models (wCDM has the extra w
range) and would shift Delta-AIC by ~2.
"""

import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from getdist import chains, loadMCSamples

chains.print_load_details = False          # no file-by-file printout
logging.getLogger().setLevel(logging.ERROR)

BURN_IN = 0.3            # fraction of each chain discarded as warm-up
RMINUS1_STOP = 0.01      # thresholds set in the yamls
RMINUS1_CL_STOP = 0.2


def last_convergence(folder):
    """Last (R-1 means, R-1 limits) written to cobaya's .progress file."""
    with open(os.path.join(folder, "chain.progress")) as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]
    if not rows:
        return None, None
    last = rows[-1]   # columns: N, timestamp, acceptance_rate, Rminus1, Rminus1_cl
    return float(last[3]), float(last[4])


def summarise(folder):
    print(f"=== {folder}")
    if not os.path.isfile(os.path.join(folder, "chain.1.txt")):
        print("no chains yet\n")
        return

    r, r_cl = last_convergence(folder)
    if r is None:
        print("chains started, no convergence check yet")
    else:
        done = r < RMINUS1_STOP and r_cl < RMINUS1_CL_STOP
        print(f"R-1 means  = {r:.4f}   (stop below {RMINUS1_STOP})")
        print(f"R-1 limits = {r_cl:.4f}   (stop below {RMINUS1_CL_STOP})")
        print("CONVERGED" if done else "NOT CONVERGED YET")

    samples = loadMCSamples(os.path.join(folder, "chain"),
                            settings={"ignore_rows": BURN_IN})
    names = [p.name for p in samples.paramNames.names
             if not p.isDerived and p.name not in ("weight", "minuslogpost")]
    print(f"samples after warm-up: {samples.numrows}")
    for name in names:
        print(f"  {name:10s} = {samples.mean(name):.5g} +/- {samples.std(name):.2g}")
    chi2 = samples.getParams().chi2
    print(f"lowest chi2 visited: {np.min(chi2):.3f}")
    best_fit(folder, names)
    print()


def best_fit(folder, names):
    """Print the minimiser's result, if there is one."""
    path = os.path.join(folder, "chain.minimum.txt")
    if not os.path.isfile(path):
        print("best fit: not computed yet (run slurm/minimize.sbatch)")
        return
    with open(path) as f:
        columns = f.readline().lstrip("#").split()
        values = [float(v) for v in f.readline().split()]
    row = dict(zip(columns, values))
    print(f"best fit (minimiser): chi2 = {row['chi2']:.3f}")
    for name in names:
        print(f"  {name:10s} = {row[name]:.5g}")
    for column in columns:
        # one entry per likelihood; skip cobaya's per-type sums (BAO, SN)
        if column.startswith("chi2__") and column not in ("chi2__BAO", "chi2__SN"):
            print(f"  {column[6:]:22s} chi2 = {row[column]:.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for folder in sys.argv[1:]:
        summarise(folder.rstrip("/"))
