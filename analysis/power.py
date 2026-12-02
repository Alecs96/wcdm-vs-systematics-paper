"""
Which tool finds a real signal most often, when all are allowed the same
false-alarm rate, from results/table.csv.

    python analysis/power.py

Each tool's usual cut gives it its own false-alarm rate (AIC 16%, ln B 1%), so
comparing their detection rates mixes how cautious a tool is with how well it
separates signal from noise. Here every tool's cut is moved until exactly a
fraction ALPHA of the 200 null mocks pass it; the detection rate on the signal
mocks at that cut is the tool's power.

Scores, larger meaning "more wCDM": delta chi2, delta DIC, -ln B (Savage-Dickey).
AIC and BIC are delta chi2 minus a constant, so they rank the mocks exactly as
delta chi2 does and have the same power at any false-alarm rate; so does the
suspiciousness, to 0.999 correlation. Only DIC and ln B can differ.

The difference in power from delta chi2 is given with a 95% range from
resampling the mocks (null and signal together), because it is noisy: both the
cut (from 200 null mocks) and the rate (from 50 signal mocks) carry noise, but
the tools are scored on the same mocks, so most of it cancels in the difference.
"""

import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(ROOT, "results", "table.csv")
ALPHA = (0.05, 0.10)
SCORES = {"delta chi2": lambda r: float(r["delta_chi2"]),
          "delta DIC": lambda r: float(r["delta_dic"]),
          "-ln B": lambda r: -float(r["lnB_sddr"])}
RESAMPLES = 2000


def power(null, signal, alpha):
    cut = np.quantile(null, 1 - alpha)
    return np.mean(signal > cut)


def main():
    with open(TABLE) as f:
        rows = list(csv.DictReader(f))
    score = {name: {} for name in SCORES}
    for r in rows:
        for name, f in SCORES.items():
            score[name].setdefault(r["label"], []).append(f(r))
    score = {n: {l: np.array(v) for l, v in s.items()} for n, s in score.items()}
    signals = sorted((l for l in score["delta chi2"] if l != "w-1.00"), key=lambda l: abs(float(l[1:]) + 1))
    rng = np.random.default_rng(1)
    n_null = len(score["delta chi2"]["w-1.00"])

    for alpha in ALPHA:
        print(f"\nFalse-alarm rate fixed at {100 * alpha:.0f}% for every tool")
        print(f"{'true w':8s}" + "".join(f"{n:>14s}" for n in SCORES)
              + "".join(f"{n + ' - dchi2':>24s}" for n in list(SCORES)[1:]))
        for label in signals:
            n_sig = len(score["delta chi2"][label])
            p = {n: power(score[n]["w-1.00"], score[n][label], alpha) for n in SCORES}
            diffs = {n: [] for n in list(SCORES)[1:]}
            for _ in range(RESAMPLES):
                i, j = rng.integers(n_null, size=n_null), rng.integers(n_sig, size=n_sig)
                base = power(score["delta chi2"]["w-1.00"][i], score["delta chi2"][label][j], alpha)
                for n in diffs:
                    diffs[n].append(power(score[n]["w-1.00"][i], score[n][label][j], alpha) - base)
            ranges = {n: np.percentile(d, [2.5, 97.5]) for n, d in diffs.items()}
            print(f"{label[1:]:8s}" + "".join(f"{100 * p[n]:13.0f}%" for n in SCORES)
                  + "".join(f"{100 * (p[n] - p['delta chi2']):+9.0f}% [{100 * lo:+4.0f}, {100 * hi:+4.0f}]"
                            for n, (lo, hi) in ranges.items()))


if __name__ == "__main__":
    main()
