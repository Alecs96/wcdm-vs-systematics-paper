"""
All five statistical tools for one mock, printed.

    python analysis/summarise_mock.py w-1.00 0

The numbers are those collect.py writes to results/table.csv (same function);
this prints them for one mock. Needs both models' MCMC runs; PolyChord is shown
when present.
"""

import os
import sys

from scipy.stats import chi2 as chi2_dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.collect import mock_row  # noqa: E402


def main(label, mock_id):
    r = mock_row(label, mock_id)
    print(f"\n=== {label}, mock {mock_id}   (positive differences: wCDM preferred;"
          f" positive ln B: LCDM preferred)")
    print(f"w (wCDM posterior):      {r['w_mean']:.4f} +/- {r['w_std']:.4f}   (true {r['w_true']})")
    print(f"delta chi2:              {r['delta_chi2']:8.3f}   Wilks p-value "
          f"{chi2_dist.sf(r['delta_chi2'], 1):.3f}")
    print(f"delta AIC:               {r['delta_aic']:8.3f}")
    print(f"delta BIC, N = {r['n_all']}:     {r['delta_bic_all']:8.3f}")
    print(f"delta BIC, N = {r['n_bao']} (BAO):  {r['delta_bic_bao']:8.3f}")
    print(f"delta DIC:               {r['delta_dic']:8.3f}   "
          f"(pD: LCDM {r['pD_lcdm']:.2f}, wCDM {r['pD_wcdm']:.2f})")
    print(f"ln B, Savage-Dickey:     {r['lnB_sddr']:8.3f}")
    if "lnB_polychord" in r:
        err = r["lnB_polychord_error"]
        print(f"ln B, PolyChord:         {r['lnB_polychord']:8.3f} +/- {err:.3f}   "
              f"(difference to Savage-Dickey: {(r['lnB_polychord'] - r['lnB_sddr']) / err:+.1f} sigma)")
    print(f"chain best vs minimiser: LCDM +{r['chi2_chain_best_lcdm'] - r['chi2_min_lcdm']:.3f}, "
          f"wCDM +{r['chi2_chain_best_wcdm'] - r['chi2_min_wcdm']:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]))
