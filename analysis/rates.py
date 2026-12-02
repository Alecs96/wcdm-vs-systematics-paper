"""
How often each tool prefers wCDM, per universe, from results/table.csv.

    python analysis/rates.py

On the null mocks (true w = -1) these are false-alarm rates; on the signal
mocks, detection rates. Each tool is read at the threshold commonly used in the
literature, and at its plain "which is better" sign. The bracket is the exact
(Clopper-Pearson) 95% range of the true rate: unlike sqrt(p (1 - p) / n), it
stays honest when a count is 0 or close to it (0 of 200 means "below 1.8%").

  delta chi2 > 3.84    Wilks' theorem promises 5% under the null
  delta AIC  > 0, > 2  lower AIC; "meaningful" difference (Burnham & Anderson)
  delta BIC  > 0, > 2  "positive evidence" (Kass & Raftery); N = all data or BAO only
  delta DIC  > 0, > 2  read like AIC
  ln B       < 0, < -1 Bayes factor for wCDM; -1: "substantial" on Jeffreys' scale
  suspiciousness p < 0.05  the Bayes ratio without its prior part (metrics.suspiciousness),
                       from the DIC columns; for Gaussian posteriors the delta chi2 test
"""

import csv
import os
import sys

import numpy as np
from scipy.stats import binomtest, chi2 as chi2_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.metrics import suspiciousness  # noqa: E402

TABLE = os.path.join(ROOT, "results", "table.csv")

def suspiciousness_p(r):
    fit = lambda m: {"Dbar": float(r[f"dic_{m}"]) - float(r[f"pD_{m}"]), "pV": float(r[f"pV_{m}"])}
    return suspiciousness(fit("lcdm"), [fit("wcdm")])["p"]


# (name, column or function of a row, test, equivalent delta chi2 cut given (n_all, n_bao), or None).
# For the chi2-based tools the null false-alarm rate follows from Wilks' theorem
# (delta chi2 ~ chi2 with 1 dof): the "ideal" column. DIC and ln B have none.
RULES = [
    ("delta chi2 > 3.84 (Wilks 95%)", "delta_chi2", lambda x: x > 3.84, lambda n, b: 3.84),
    ("delta AIC > 0", "delta_aic", lambda x: x > 0, lambda n, b: 2),
    ("delta AIC > 2", "delta_aic", lambda x: x > 2, lambda n, b: 4),
    ("delta BIC > 0, N = all", "delta_bic_all", lambda x: x > 0, lambda n, b: np.log(n)),
    ("delta BIC > 2, N = all", "delta_bic_all", lambda x: x > 2, lambda n, b: 2 + np.log(n)),
    ("delta BIC > 0, N = BAO", "delta_bic_bao", lambda x: x > 0, lambda n, b: np.log(b)),
    ("delta BIC > 2, N = BAO", "delta_bic_bao", lambda x: x > 2, lambda n, b: 2 + np.log(b)),
    ("delta DIC > 0", "delta_dic", lambda x: x > 0, None),
    ("delta DIC > 2", "delta_dic", lambda x: x > 2, None),
    ("ln B < 0 (Savage-Dickey)", "lnB_sddr", lambda x: x < 0, None),
    ("ln B < -1 (Savage-Dickey)", "lnB_sddr", lambda x: x < -1, None),
    ("suspiciousness p < 0.05", suspiciousness_p, lambda x: x < 0.05, None),
]


def rate(flags):
    flags = np.asarray(flags, dtype=bool)
    ci = binomtest(int(flags.sum()), len(flags)).proportion_ci(method="exact")
    return flags.mean(), ci.low, ci.high


def main():
    with open(TABLE) as f:
        rows = list(csv.DictReader(f))
    labels = sorted({r["label"] for r in rows}, key=lambda l: float(l[1:]))
    for label in labels:
        sub = [r for r in rows if r["label"] == label]
        w_true = float(sub[0]["w_true"])
        kind = "FALSE-ALARM rates (true w = -1)" if w_true == -1 else f"DETECTION rates (true w = {w_true})"
        print(f"\n=== {label}: {len(sub)} mocks — {kind}")
        n_all, n_bao = int(sub[0]["n_all"]), int(sub[0]["n_bao"])
        print(f"  {'rule':32s} {'measured [95% range]':>21s}" + ("   ideal (Wilks)" if w_true == -1 else ""))
        for name, column, test, cut in RULES:
            values = np.array([column(r) if callable(column) else float(r[column]) for r in sub])
            p, low, high = rate(test(values))
            ideal = (f"   {100 * chi2_dist.sf(cut(n_all, n_bao), 1):5.1f}%"
                     if cut and w_true == -1 else "")
            print(f"  {name:32s} {100 * p:5.1f}% [{100 * low:4.1f}, {100 * high:4.1f}]{ideal}")
        dchi2 = np.array([float(r["delta_chi2"]) for r in sub])
        pd_w = np.array([float(r["pD_wcdm"]) - float(r["pD_lcdm"]) for r in sub])
        print(f"  mean delta chi2 {dchi2.mean():.2f} (Wilks under the null: 1);"
              f" mean extra pD of wCDM {pd_w.mean():.2f} (1 extra parameter)")
        bad = sum(r["converged_lcdm"] != "True" or r["converged_wcdm"] != "True" for r in sub)
        if bad:
            print(f"  note: {bad} mocks with a non-converged chain are included")


if __name__ == "__main__":
    sys.exit(main())
