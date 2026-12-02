"""
Bayesian evidence of one model with PolyChord (nested sampling).

    mpirun -n 8 python tools/run_polychord.py yamls/wcdm.yaml runs/real/wcdm/polychord
    mpirun -n 8 python tools/run_polychord.py yamls/wcdm.yaml OUT --repeats 2d --seed 2

The model yaml is used unchanged; only its sampler is replaced, so each model is
defined in exactly one place. The evidence, ln Z with its error, ends up in
<output folder>/chain.logZ. Re-running the same command resumes an interrupted
run.

Settings:
  nlive    500. The error on ln Z shrinks like 1/sqrt(nlive): ~0.15 per model
           here, ~0.2 on a Bayes factor.
  repeats  slice-sampling steps per new point, in units of the number of
           sampled parameters d. Default 5d, PolyChord's own default. Cobaya's
           default is 2d; on the real data 2d gave a Bayes factor 0.46 +/- 0.21
           above Savage-Dickey (2026-10-12), which this setting tests.
  seed     fixed, so a run can be reproduced exactly.
"""

import argparse
import os
import sys

from cobaya.run import run
from cobaya.yaml import yaml_load_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mocks.fit_mock import POLYCHORD  # noqa: E402  one place for the settings


def main():
    ap = argparse.ArgumentParser(description="PolyChord evidence for one model.")
    ap.add_argument("yaml")
    ap.add_argument("out_dir")
    ap.add_argument("--repeats", default=POLYCHORD["num_repeats"])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    info = yaml_load_file(a.yaml)
    info["sampler"] = {"polychord": {
        **POLYCHORD,
        "num_repeats": a.repeats,
        "seed": a.seed,
    }}
    info["output"] = os.path.join(a.out_dir, "chain")
    info["resume"] = True
    run(info)


if __name__ == "__main__":
    main()
