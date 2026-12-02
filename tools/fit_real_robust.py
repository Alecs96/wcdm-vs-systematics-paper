"""
The real data without SH0ES (DESI + BBN + one supernova sample), fitted with
the mocks' multi-start minimiser (mocks/fit_mock.py: random and seeded starts),
jointly and per dataset, in both models. For Pantheon+ this is the real point
that analysis/discrimination.py compares with the mocks, computed exactly as
for them; for the other samples it gives the tension table (analysis/tension.py)
the same method throughout.

    python tools/fit_real_robust.py [pantheonplus|union3|desy5|desdovekie]

Writes runs/<folder>/<model>/minimize[_desi|_sn]/result.json (folders in
SAMPLES). The truth seed of the mocks is replaced by the nosh-w-1.00 universe
(the real LCDM best fit with Pantheon+), which is only a starting point here.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("COBAYA_NOMPI", "1")

from cobaya.yaml import yaml_load_file  # noqa: E402

from mocks.fit_mock import keep_only, run_minimize, seed_points  # noqa: E402
from mocks.make_mocks import fit_info, load_universe, model_yaml  # noqa: E402

# sample: output folder under runs/. Pantheon+ goes through the mocks' likelihood
# wrappers (fit_info with no mock file reads the real data), as its mocks do.
SAMPLES = {"pantheonplus": "real_noSH0ES_minimize", "union3": "real_union3_minimize",
           "desy5": "real_desy5_minimize", "desdovekie": "real_desdovekie_minimize"}


def model_info(model, sample):
    if sample == "pantheonplus":
        return fit_info(model_yaml(model, "pantheonplus"))
    return yaml_load_file(os.path.join(ROOT, "yamls", f"{model}_{sample}.yaml"))


def main():
    sample = sys.argv[1] if len(sys.argv) > 1 else "pantheonplus"
    if sample not in SAMPLES:
        sys.exit(f"sample must be one of {list(SAMPLES)}")
    out = os.path.join(ROOT, "runs", SAMPLES[sample])
    start = load_universe("nosh-w-1.00")
    for data in (None, "sn", "desi"):                  # joint fits first: they seed the others
        for model in ("lcdm", "wcdm"):
            out_dir = os.path.join(out, model, "minimize" + (f"_{data}" if data else ""))
            if os.path.exists(os.path.join(out_dir, "result.json")):
                continue
            os.makedirs(out_dir, exist_ok=True)
            info = model_info(model, sample)
            if data:
                keep_only(info, data)
            run_minimize(info, out_dir, seed_points(model, data, out, start), seed=1)
            print(f"{out_dir}: done")


if __name__ == "__main__":
    main()
