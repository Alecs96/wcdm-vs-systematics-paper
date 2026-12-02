"""
How the arbitrary analysis choices (the prior width, how the data are counted) change each tool's
verdict, from results/table.csv and results/variants.csv (analysis/variants.py).

    python analysis/choices.py

1. N in BIC: all measurements or the BAO points only. The cut on delta chi2 is
   ln N, so the two disagree whenever ln 13 < delta chi2 < ln 1671. Choosing N
   is choosing a prior: BIC's cut equals the Bayes factor's (section 3) for a
   flat prior on w of width sqrt(2 pi N) sigma_w.
2. Best fit from the minimiser or from the best chain point: the chain's best
   point is never better than the true minimum, so chi2 differences shift.
3. Prior width on w: ln B for flat priors [-1.5, -0.5] and [-1.2, -0.8],
   rescaled exactly from the [-3, -0.3] runs (metrics.lnB_narrower_prior).
   Delta chi2, AIC and BIC do not depend on the prior; the Bayes factor does
   (Lindley). Its cut on delta chi2 is about 2 ln(prior width / (sqrt(2 pi) sigma_w)).
   Where PolyChord also ran with a narrower prior (fit_mock.py --w-prior), its
   ln B is compared with the rescaled PolyChord ln B of the wide prior.
4. Chain length: DIC and Savage-Dickey from the first 10/25/50% of each chain,
   compared with the full chain.

ln B is infinite on mocks where no chain sample lands near w = -1; differences
of ln B skip those. Rates carry exact (Clopper-Pearson) 95% ranges, as in
analysis/rates.py.
"""

import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis import metrics  # noqa: E402
from analysis.rates import rate  # noqa: E402

TABLE = os.path.join(ROOT, "results", "table.csv")
VARIANTS = os.path.join(ROOT, "results", "variants.csv")
WIDE = (-3.0, -0.3)                             # the prior of the runs (yamls/wcdm.yaml)
NARROW = {"w1.5": (-1.5, -0.5), "w1.2": (-1.2, -0.8)}
FRACTIONS = (10, 25, 50)                        # compared with 100


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def col(rows, name):
    return np.array([float(r[name]) for r in rows])


def by_universe(rows):
    labels = sorted({r["label"] for r in rows}, key=lambda l: float(l[1:]))
    return [(label, [r for r in rows if r["label"] == label]) for label in labels]


def show(p):
    value, low, high = p
    return f"{100 * value:5.1f}% [{100 * low:4.1f}, {100 * high:4.1f}]"


def gap(a, b):
    """|a - b| where both are finite (ln B is infinite far in the tail)."""
    ok = np.isfinite(a) & np.isfinite(b)
    return np.abs(a[ok] - b[ok])


def bic_n(rows):
    n_all, n_bao = int(rows[0]["n_all"]), int(rows[0]["n_bao"])
    print(f"\n=== 1. N in BIC: all data (N = {n_all}, cut {np.log(n_all):.2f}) "
          f"or BAO only (N = {n_bao}, cut {np.log(n_bao):.2f})")
    sigma_w = np.median(col(rows, "w_std"))
    print(f"  same cut as a Bayes factor with a prior on w of width sqrt(2 pi N) sigma_w: "
          f"{np.sqrt(2 * np.pi * n_all) * sigma_w:.2f} (all), {np.sqrt(2 * np.pi * n_bao) * sigma_w:.2f} (BAO); "
          f"our runs: {WIDE[1] - WIDE[0]:.1f}")
    print(f"  {'universe':9s} {'BIC>0, N = all':>22s} {'BIC>0, N = BAO':>22s} {'verdicts differ':>22s}")
    for label, sub in by_universe(rows):
        a, b = col(sub, "delta_bic_all") > 0, col(sub, "delta_bic_bao") > 0
        print(f"  {label:9s} {show(rate(a)):>22s} {show(rate(b)):>22s} {show(rate(a != b)):>22s}")


def prior_width(rows, extra):
    width = WIDE[1] - WIDE[0]
    sigma_w = np.median(col(rows, "w_std"))
    print(f"\n=== 3. Prior width on w (Savage-Dickey; rate of ln B < 0)")
    infinite = [f'{r["label"]} #{r["mock"]}' for r in rows if not np.isfinite(float(r["lnB_sddr"]))]
    if infinite:
        print(f"  note: ln B = -inf on {len(infinite)} mocks {infinite}: no chain sample near w = -1, so ln B is"
              " only known to be very negative (verdict: wCDM)")
    print(f"  cut on delta chi2, theory 2 ln(width / (sqrt(2 pi) sigma_w)), sigma_w = {sigma_w:.3f}; "
          f"measured: 2 x median(ln B + delta chi2 / 2) on the null mocks")
    priors = {"[-3, -0.3]": (WIDE, None)} | {f"[{lo}, {hi}]": ((lo, hi), name) for name, (lo, hi) in NARROW.items()}
    lnB = {}
    for title, ((lo, hi), name) in priors.items():
        lnB[title] = np.array([
            float(r["lnB_sddr"]) if name is None else
            metrics.lnB_narrower_prior(float(r["lnB_sddr"]), float(extra[(r["label"], r["mock"])][f"frac_inside_{name}"]),
                                       width, hi - lo)
            for r in rows])
    null = col(rows, "w_true") == -1
    dchi2 = col(rows, "delta_chi2")
    for title, ((lo, hi), _) in priors.items():
        theory = 2 * np.log((hi - lo) / (np.sqrt(2 * np.pi) * sigma_w))
        measured = 2 * np.median(lnB[title][null] + dchi2[null] / 2)
        print(f"  prior {title:12s} cut: theory {theory:4.2f}, measured {measured:4.2f}")
    print(f"  {'universe':9s}" + "".join(f"{t:>22s}" for t in priors) + f"{'delta chi2 > 3.84':>22s}")
    labels = np.array([r["label"] for r in rows])
    for label, _ in by_universe(rows):
        here = labels == label
        print(f"  {label:9s}" + "".join(f"{show(rate(v[here] < 0)):>22s}" for v in lnB.values())
              + f"{show(rate(dchi2[here] > 3.84)):>22s}")
    print("  (delta chi2, AIC and BIC are the same for every prior width)")
    polychord_check(rows, extra)


def polychord_check(rows, extra):
    """PolyChord ln B with a narrower prior against the rescaled wide one."""
    def evidence(row, folder):
        path = os.path.join(ROOT, "runs", row["label"], f"mock_{int(row['mock']):03d}", folder, "result.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            r = json.load(f)
        return r["logZ"], r["logZ_error"]

    for name, (lo, hi) in NARROW.items():
        for r in rows:
            simple, wide = evidence(r, "lcdm/polychord"), evidence(r, "wcdm/polychord")
            narrow = evidence(r, f"wcdm/polychord_w{lo:g}_{hi:g}")
            if not (simple and wide and narrow):
                continue
            frac = float(extra[(r["label"], r["mock"])][f"frac_inside_{name}"])
            lnB_wide = simple[0] - wide[0]
            predicted = metrics.lnB_narrower_prior(lnB_wide, frac, WIDE[1] - WIDE[0], hi - lo)
            measured = simple[0] - narrow[0]
            sigma = np.hypot(wide[1], narrow[1])            # the shared LCDM run cancels
            print(f"  PolyChord, {r['label']} mock {r['mock']}, prior [{lo}, {hi}]: ln B {measured:+.2f}, "
                  f"rescaled from the wide prior ({lnB_wide:+.2f}) {predicted:+.2f}; "
                  f"difference {measured - predicted:+.2f} +/- {sigma:.2f}")


def best_fit(rows):
    print("\n=== 2. Best fit from the minimiser or from the best chain point")
    for model in ("lcdm", "wcdm"):
        gap = col(rows, f"chi2_chain_best_{model}") - col(rows, f"chi2_min_{model}")
        print(f"  {model}: chain best minus true minimum of chi2: median {np.median(gap):.3f}, "
              f"95th percentile {np.percentile(gap, 95):.3f}, most negative {gap.min():.3f}")
    d_min = col(rows, "delta_chi2")
    d_chain = col(rows, "chi2_chain_best_lcdm") - col(rows, "chi2_chain_best_wcdm")
    shift = d_chain - d_min
    print(f"  delta chi2 from chain points minus from the minimiser: mean {shift.mean():+.3f}, "
          f"spread {shift.std(ddof=1):.3f}")
    print(f"  {'universe':9s} {'d chi2 > 3.84, minimiser':>26s} {'d chi2 > 3.84, chain':>22s} {'verdicts differ':>22s}")
    labels = np.array([r["label"] for r in rows])
    for label, _ in by_universe(rows):
        here = labels == label
        a, b = d_min[here] > 3.84, d_chain[here] > 3.84
        print(f"  {label:9s} {show(rate(a)):>26s} {show(rate(b)):>22s} {show(rate(a != b)):>22s}")
    n_all, n_bao = int(rows[0]["n_all"]), int(rows[0]["n_bao"])
    names = [f'{r["label"]} #{r["mock"]}' for r in rows]
    for rule, cut in (("delta chi2 > 3.84", 3.84), ("AIC > 0", 2.0),
                      ("BIC > 0, N = all", np.log(n_all)), ("BIC > 0, N = BAO", np.log(n_bao))):
        flips = [names[i] for i in np.flatnonzero((d_min > cut) != (d_chain > cut))]
        print(f"  {rule:18s} verdicts that change with chain points: {len(flips)} {flips if flips else ''}")
    negative = d_min < 0
    print(f"  minimiser precision: {negative.sum()} mocks with delta chi2 below 0, "
          f"down to {d_min.min():.3f} (wCDM stopped just short of the LCDM minimum)")


def chain_length(rows, extra):
    print("\n=== 4. Chain length: DIC and Savage-Dickey from the first part of each chain")
    v = [extra[(r["label"], r["mock"])] for r in rows]
    full_dic, full_lnB = col(v, "delta_dic_100"), col(v, "lnB_sddr_100")
    print(f"  check, 100% against the table: largest difference delta DIC "
          f"{gap(full_dic, col(rows, 'delta_dic')).max():.3f}, ln B {gap(full_lnB, col(rows, 'lnB_sddr')).max():.3f}")
    print("  change against the full chain, median and 95th percentile; ln B in units of delta chi2 (x 2),")
    print("  to compare with DIC on one scale. Flip rates also depend on how many mocks sit near each cut.")
    print(f"  {'chain':6s} {'|d delta DIC|':>14s} {'DIC>0 flips':>22s} {'|2 d ln B|':>14s} {'ln B<0 flips':>22s}")
    for p in FRACTIONS:
        dic, lnB = col(v, f"delta_dic_{p}"), col(v, f"lnB_sddr_{p}")
        d1, d2 = gap(dic, full_dic), 2 * gap(lnB, full_lnB)
        print(f"  {p:4d}%  {np.median(d1):6.2f} {np.percentile(d1, 95):6.2f} {show(rate((dic > 0) != (full_dic > 0))):>22s}"
              f"  {np.median(d2):6.2f} {np.percentile(d2, 95):6.2f} {show(rate((lnB < 0) != (full_lnB < 0))):>22s}")
    near_dic = np.mean(np.abs(full_dic) < np.median(gap(col(v, "delta_dic_10"), full_dic)))
    near_lnB = np.mean(np.abs(full_lnB) < np.median(gap(col(v, "lnB_sddr_10"), full_lnB)))
    print(f"  mocks closer to the cut than the typical 10% change: DIC {100 * near_dic:.1f}%, ln B {100 * near_lnB:.1f}%")


def main():
    rows = load(TABLE)
    print(f"{TABLE}: {len(rows)} mocks")
    bic_n(rows)
    best_fit(rows)
    if not os.path.exists(VARIANTS):
        print(f"\n(sections 2 and 4 need {VARIANTS}: run analysis/variants.py first)")
        return
    extra = {(r["label"], r["mock"]): r for r in load(VARIANTS)}
    missing = [r for r in rows if (r["label"], r["mock"]) not in extra]
    if missing:
        print(f"\n({len(missing)} mocks not yet in {VARIANTS}: sections 2 and 4 use the other {len(rows) - len(missing)})")
        rows = [r for r in rows if (r["label"], r["mock"]) in extra]
    prior_width(rows, extra)
    chain_length(rows, extra)


if __name__ == "__main__":
    sys.exit(main())
