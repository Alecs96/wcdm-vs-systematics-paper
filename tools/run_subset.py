"""
Fit one model to a subset of its data, for the tension between datasets.

    mpirun -n 4 python tools/run_subset.py yamls/lcdm.yaml runs/tension/bao_bbn/lcdm \\
        --keep bao.desi_dr2 bbn
    mpirun -n 4 python tools/run_subset.py yamls/lcdm.yaml runs/tension/pantheonplusshoes/lcdm \\
        --keep sn.pantheonplusshoes --fix omega_b=0.02218
    mpirun -n 4 python tools/run_subset.py yamls/lcdm_union3.yaml runs/tension/union3/lcdm \\
        --keep sn.union3 --fix H0=68 omega_b=0.02218
    python tools/run_subset.py ... --minimize       (after the chains, for the best fit)

The model yaml is used unchanged except for the likelihoods dropped and the
parameters fixed, so each model is still defined in one place. Chains go to
<output folder>/mcmc/chain, as for the full runs. Re-running resumes.

--fix is for parameters the subset cannot see. Supernovae alone measure only
Omega_m (and w), plus H0 with SH0ES: omega_b and omega_cdm enter only through
their sum, and without SH0ES H0 is absorbed by the supernova magnitude. Left
free, these directions are flat across the whole prior and the chains take hours
to cover them. Fixing them changes neither the likelihood nor, since the prior
is flat across the narrow measured range, the posterior of what is measured, so
the suspiciousness (which uses only the chi2 values) is unchanged.
"""

import argparse
import os

from cobaya.run import run
from cobaya.yaml import yaml_load_file


def main():
    ap = argparse.ArgumentParser(description="One model fitted to a subset of its data.")
    ap.add_argument("yaml")
    ap.add_argument("out_dir")
    ap.add_argument("--keep", nargs="+", required=True, help="likelihoods to keep")
    ap.add_argument("--fix", nargs="*", default=[], help="name=value")
    ap.add_argument("--minimize", action="store_true")
    a = ap.parse_args()

    info = yaml_load_file(a.yaml)
    missing = set(a.keep) - set(info["likelihood"])
    if missing:
        raise SystemExit(f"{a.yaml} has no likelihood {', '.join(sorted(missing))}")
    info["likelihood"] = {k: v for k, v in info["likelihood"].items() if k in a.keep}
    if "bbn" not in info["likelihood"]:
        info["params"].pop("omega_b_bbn")   # only the BBN term reads it
    for item in a.fix:
        name, value = item.split("=")
        info["params"][name] = float(value)
    info["output"] = os.path.join(a.out_dir, "mcmc", "chain")
    info["resume"] = not a.minimize   # the minimiser cannot resume; it reruns
    run(info, minimize=a.minimize)


if __name__ == "__main__":
    main()
