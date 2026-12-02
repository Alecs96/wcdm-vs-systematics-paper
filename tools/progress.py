"""
How far the mock fits have got.

    python tools/progress.py            # every universe
    python tools/progress.py w-1.00     # one universe

For each universe, model and method: mocks made, runs finished (result.json),
runs started but unfinished (running, queued after a crash, or failed: check the
log), and finished runs that did not converge (they are kept but flagged).
"""

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(labels):
    print(f"{'universe':9s} {'model':5s} {'method':10s} {'mocks':>6s} {'done':>6s} "
          f"{'unfinished':>11s} {'not converged':>14s}")
    for label in labels:
        mocks = sorted(glob.glob(os.path.join(ROOT, "runs", label, "mock_*")))
        for model in ("lcdm", "wcdm"):
            for method in ("mcmc", "client", "polychord"):
                folders = [os.path.join(m, model, method) for m in mocks
                           if os.path.isdir(os.path.join(m, model, method))]
                if not folders:
                    continue
                results = [os.path.join(f, "result.json") for f in folders]
                done = [r for r in results if os.path.exists(r)]
                bad = [r for r in done if json.load(open(r)).get("converged") is False]
                print(f"{label:9s} {model:5s} {method:10s} {len(mocks):6d} {len(done):6d} "
                      f"{len(folders) - len(done):11d} {len(bad):14d}")
                for r in bad:
                    print(f"    not converged: {os.path.relpath(os.path.dirname(r), ROOT)}")
                unfinished = [f for f in folders if not os.path.exists(os.path.join(f, "result.json"))]
                if len(unfinished) <= 10:           # many unfinished = runs in progress
                    for f in unfinished:
                        print(f"    unfinished:    {os.path.relpath(f, ROOT)}")


if __name__ == "__main__":
    labels = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "runs", "w*")))
    main(labels)
