"""
Where does each supernova offset push w in a fit of the supernovae alone?
Mocks without SH0ES, minimiser fits (the same runs as analysis/discrimination.py).

    python analysis/sn_only_w.py          # writes results/sn_only_w.txt

Per set: median and 16-84% range of the supernova-only best-fit w, next to the
joint (DESI + BBN + supernovae) best-fit w. Quoted in Section 4 of the letter:
the offsets all move the joint w to about -0.91, but the supernovae alone move
above -1 for the z = 0.1 step and below it for the drift and the z = 0.4 step.
Set RUNS to read the run outputs from another folder (default: runs/).
"""

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get("RUNS", os.path.join(ROOT, "runs"))
OUT = os.path.join(ROOT, "results", "sn_only_w.txt")

SETS = {"nosh-w-1.00": "LCDM", "nosh-w-0.91": "real w = -0.91",
        "nosh-step": "step at z = 0.1", "nosh-z2": "z^2 drift",
        "nosh-linear": "linear in z", "nosh-step04": "step at z = 0.4"}


def best_w(path):
    with open(path) as f:
        return json.load(f)["best_fit"]["w0_fld"]


def set_values(label):
    sn, joint = [], []
    for i in range(200):
        base = os.path.join(RUNS, label, f"mock_{i:03d}", "wcdm")
        a, b = (os.path.join(base, sub, "result.json") for sub in ("minimize_sn", "minimize"))
        if os.path.exists(a) and os.path.exists(b):
            sn.append(best_w(a))
            joint.append(best_w(b))
    return np.array(sn), np.array(joint)


def main():
    lines = ["Best-fit w in wCDM, mocks without SH0ES: supernovae alone and joint fit",
             f"{'set':<18}{'n':>5}{'SN-only median':>16}{'16-84%':>18}{'joint median':>14}"]
    for label, name in SETS.items():
        sn, joint = set_values(label)
        lo, hi = np.percentile(sn, [16, 84])
        lines.append(f"{name:<18}{len(sn):>5}{np.median(sn):>16.2f}"
                     f"{f'[{lo:.2f}, {hi:.2f}]':>18}{np.median(joint):>14.3f}")
    text = "\n".join(lines) + "\n"
    with open(OUT, "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
