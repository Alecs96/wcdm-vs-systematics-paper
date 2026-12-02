"""
Find the true universes of the mocks and write them to mocks/universes.yaml.

    python mocks/find_universes.py
    python mocks/find_universes.py --supernovae pantheonplus     # nosh-* universes

For each true w, the universe is the best fit of the REAL data with w held at
that value: "the universe most like ours, given that w". For w = -1 this is
the LCDM best fit. Holding the other parameters at their LCDM values instead
would make the signal universes fit the real data much worse than w alone
explains (for w = -0.91: chi2 +52 instead of +17), so their mocks would differ
from the null ones by more than w.

The w values are 1, 2 and 3 sigma(w) on both sides of -1, with
sigma(w) = 0.031 from the real-data MCMC.

With --supernovae pantheonplus the real data are DESI + BBN + Pantheon+
without SH0ES, and the universes are LCDM and w = -0.91 (the size of the real
Pantheon+ shift), labelled nosh-w-1.00 and nosh-w-0.91. Each run updates only
its own entries in mocks/universes.yaml.
"""

import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mocks.make_mocks import UNIVERSES, fit_info, model_yaml  # noqa: E402

W_VALUES = {"pantheonplusshoes": [-1.09, -1.06, -1.03, -1.00, -0.97, -0.94, -0.91],
            "pantheonplus": [-1.00, -0.91]}
PREFIX = {"pantheonplusshoes": "", "pantheonplus": "nosh-"}
SEED = 1


def best_fit_at(w, supernovae):
    """Best fit of the real data with w fixed; returns parameters and chi2."""
    from cobaya.run import run

    info = fit_info(model_yaml("wcdm", supernovae))     # real data, through the mock wrappers
    info["params"]["w0_fld"] = w
    info["sampler"] = {"minimize": {"best_of": 4, "seed": SEED}}
    _, sampler = run(info)
    best = sampler.products()["minimum"]
    point = {p: float(best[p]) for p in ("H0", "omega_b", "omega_cdm")}
    return point, float(best["chi2"])


def main():
    ap = argparse.ArgumentParser(description="Find the mock universes.")
    ap.add_argument("--supernovae", choices=list(W_VALUES), default="pantheonplusshoes")
    a = ap.parse_args()
    universes = {}
    if os.path.exists(UNIVERSES):
        with open(UNIVERSES) as f:
            universes = yaml.safe_load(f) or {}
    for w in W_VALUES[a.supernovae]:
        point, chi2 = best_fit_at(w, a.supernovae)
        label = f"{PREFIX[a.supernovae]}w{w:.2f}"
        universes[label] = {**point, "w0_fld": w, "chi2_real_data": round(chi2, 3)}
        if a.supernovae != "pantheonplusshoes":
            universes[label]["supernovae"] = a.supernovae
        print(f"{label}: {point}  chi2 of the real data = {chi2:.3f}")
    with open(UNIVERSES, "w") as f:
        f.write("# True universes of the mocks: best fit of the real data with w held\n"
                "# fixed. Written by mocks/find_universes.py; do not edit by hand.\n")
        yaml.safe_dump(universes, f, sort_keys=False)
    print(f"written {UNIVERSES}")


if __name__ == "__main__":
    main()
