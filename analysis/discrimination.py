"""
Can the DESI-supernova tension left in wCDM tell a real w from a supernova
systematic error? Mocks without SH0ES, minimiser fits (mocks/queue_nosh.sh).

    python analysis/discrimination.py            # tables
    python analysis/discrimination.py --figure   # also results/discrimination.pdf (larger) and
                                                 # paper/figures/discrimination.pdf (letter, one column)
    python analysis/discrimination.py --figure-only   # the two figures, no tables

Six sets of 200 mocks of DESI + BBN + Pantheon+ without SH0ES:
  nosh-w-1.00  LCDM
  nosh-w-0.91  a real w = -0.91, the size of the real Pantheon+ shift
  nosh-step    LCDM + a -0.0365 mag step at z = 0.1 (biases w by +0.09)
  nosh-z2      LCDM + -0.117 z^2 mag              (biases w by +0.09)
  nosh-linear  LCDM + -0.0738 z mag               (biases w by +0.09)
  nosh-step04  LCDM + a -0.0551 mag step at z = 0.4 (biases w by +0.09)
The offsets were sized with the linear model (analysis/systematics.py,
EPS_NOSH) and frozen before any of their mocks was fitted (linear and step04
added later, 15 Nov 2026). The offset sets share the null set's DESI data, so
they reuse its DESI-alone fits. The figure shows the first four sets.

Per mock: best-fit w, delta chi2 = chi2_LCDM - chi2_wCDM, and the tension
statistic Q = chi2_both - chi2_DESI - chi2_SN in each model.

1. Fit health: how many minimiser starts reached the lowest chi2, negative Q
   (impossible for exact minima), failed starts; the omega_b-free check.
2. Calibration: with no tension, Q_LCDM follows chi2 with 1 degree of freedom
   (Omega_m) and Q_wCDM with 2 (Omega_m, w); a real w leaves Q_wCDM untouched.
   Each set's mean against the linear-model prediction d + lambda.
3. Discrimination. Question: a preference for w != -1 is seen; is it a shift
   shared by both datasets (a real w) or a supernova offset? Reference: the
   real-w set. For each score (Q_wCDM; as baselines delta chi2 and Q_LCDM),
   the threshold that ALPHA of the real-w mocks exceed, and the rate at which
   each offset set exceeds it. Ranges: 95% bootstrap, both sets resampled.
   Also Q_wCDM against the fixed cut chi2_2(95%) = 5.99, and the area under
   the ROC curve (0.5: no discrimination). A rate of 0 of n is given as its
   95% upper bound.
4. The real data, fitted the same way (tools/fit_real_robust.py): where they
   fall among the sets in the (best-fit w, Q_wCDM) plane.
5. Chain audit (mocks with MCMC runs, `mocks/queue_nosh.sh chains`): do DIC
   and the Savage-Dickey ln B still act as fixed cuts on delta chi2 here?
   Residuals DIC - (delta chi2 - 2) and ln B - (cut - delta chi2) / 2, as in
   analysis/systematic_mocks.py. Needs CLASS (about 3 s per mock).
"""

import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, chi2, ncx2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SETS = {"nosh-w-1.00": "LCDM", "nosh-w-0.91": "real w = -0.91",
        "nosh-step": "step at z = 0.1", "nosh-z2": "z^2 drift",
        "nosh-linear": "linear in z", "nosh-step04": "step at z = 0.4"}
REFERENCE = "nosh-w-0.91"
OFFSETS = ("nosh-step", "nosh-z2", "nosh-linear", "nosh-step04")
SHARED_DESI = {o: "nosh-w-1.00" for o in OFFSETS}
FIGURE_SETS = ("nosh-w-1.00", "nosh-w-0.91", "nosh-step", "nosh-z2")
FIGURE_LABELS = {"nosh-w-1.00": "ΛCDM", "nosh-w-0.91": "true w = −0.91", "nosh-step": "step at z = 0.1",
                 "nosh-z2": "z² drift"}
DOF = {"lcdm": 1, "wcdm": 2}
ALPHA = 0.05
BOOTSTRAP = 2000
REAL = os.path.join(ROOT, "runs", "real_noSH0ES_minimize")
FITS = {"both": "minimize", "DESI": "minimize_desi", "SN": "minimize_sn"}


def load_result(path):
    with open(path) as f:
        return json.load(f)


def mock_numbers(folder, desi_folder):
    """Statistics of one mock, or None if a fit is missing."""
    r = {}
    for model in ("lcdm", "wcdm"):
        for name, sub in FITS.items():
            base = desi_folder if name == "DESI" else folder
            path = os.path.join(base, model, sub, "result.json")
            if not os.path.exists(path):
                return None
            r[(model, name)] = load_result(path)
    out = {"w": r[("wcdm", "both")]["best_fit"]["w0_fld"],
           "dchi2": r[("lcdm", "both")]["chi2_min"] - r[("wcdm", "both")]["chi2_min"],
           # the third part of Eq. (2): how much freeing w improves the supernova fit alone
           "dchi2_sn": r[("lcdm", "SN")]["chi2_min"] - r[("wcdm", "SN")]["chi2_min"]}
    for model in ("lcdm", "wcdm"):
        out[f"Q_{model}"] = (r[(model, "both")]["chi2_min"] - r[(model, "DESI")]["chi2_min"]
                             - r[(model, "SN")]["chi2_min"])
    out["agreeing_starts_min"] = min(x["starts_within_0.05"] for x in r.values())
    out["failed_starts"] = sum(len(x.get("starts_failed", [])) for x in r.values())
    return out


def load_set(label):
    rows = []
    for i in range(200):
        folder = os.path.join(ROOT, "runs", label, f"mock_{i:03d}")
        desi = os.path.join(ROOT, "runs", SHARED_DESI.get(label, label), f"mock_{i:03d}")
        r = mock_numbers(folder, desi)
        if r:
            rows.append({"mock": i, **r})
    return rows


def column(rows, key):
    return np.array([r[key] for r in rows])


def rate_text(flags):
    flags = np.asarray(flags, bool)
    k, n = int(flags.sum()), len(flags)
    ci = binomtest(k, n).proportion_ci(method="exact")
    if k == 0:
        return f"0/{n} (< {100 * ci.high:.1f}%)"
    return f"{100 * k / n:5.1f}% [{100 * ci.low:.0f}-{100 * ci.high:.0f}]"


def threshold(reference, alpha=ALPHA):
    """The value that a fraction alpha of the reference scores exceed."""
    return float(np.quantile(reference, 1 - alpha))


def detection(reference, offset, rng):
    """Rate of offset mocks above the reference's ALPHA threshold, with a bootstrap range."""
    rate = float(np.mean(offset > threshold(reference)))
    boot = [np.mean(rng.choice(offset, len(offset)) > threshold(rng.choice(reference, len(reference))))
            for _ in range(BOOTSTRAP)]
    return rate, np.percentile(boot, [2.5, 97.5])


def auc(reference, offset):
    """Probability that an offset mock scores above a real-w mock (ties count half)."""
    diff = offset[:, None] - reference[None, :]
    return float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))


def auc_range(reference, offset, rng):
    boot = [auc(rng.choice(reference, len(reference)), rng.choice(offset, len(offset)))
            for _ in range(BOOTSTRAP // 4)]
    return np.percentile(boot, [2.5, 97.5])


def linear_predictions():
    """Linear-model lambda of delta chi2, Q_LCDM and Q_wCDM for each set (needs CLASS)."""
    from analysis.fitcheck import STEPS
    from analysis.systematics import case, setup
    from mocks.make_mocks import sn_likelihood, sn_shape, systematic_of

    jac, cov, sn_rows, _, _ = setup("without SH0ES")
    iw = list(STEPS).index("w0_fld")
    keep, desi = np.ones(len(sn_rows), bool), ~sn_rows
    sn = sn_likelihood("pantheonplus")
    out = {"nosh-w-1.00": np.zeros(len(sn_rows)), "nosh-w-0.91": jac[:, iw] * 0.09}
    for label in OFFSETS:
        s = systematic_of(label)
        delta = np.zeros(len(sn_rows))
        delta[sn_rows] = s["eps"] * sn_shape(s, sn)
        out[label] = delta
    pred = {}
    for label, delta in out.items():
        c = case(jac, cov, keep, desi, delta, iw)
        pred[label] = {"dchi2": c["lambda"], "Q_lcdm": c["tension_lcdm"], "Q_wcdm": c["tension_wcdm"],
                       "w": -1 + c["bias_w"]}
    return pred


def real_point():
    if not os.path.exists(os.path.join(REAL, "wcdm", "minimize_desi", "result.json")):
        return None
    r = {(m, n): load_result(os.path.join(REAL, m, sub, "result.json"))["chi2_min"]
         for m in ("lcdm", "wcdm") for n, sub in FITS.items()}
    return {"w": load_result(os.path.join(REAL, "wcdm", "minimize", "result.json"))["best_fit"]["w0_fld"],
            "dchi2": r[("lcdm", "both")] - r[("wcdm", "both")],
            "Q_lcdm": r[("lcdm", "both")] - r[("lcdm", "DESI")] - r[("lcdm", "SN")],
            "Q_wcdm": r[("wcdm", "both")] - r[("wcdm", "DESI")] - r[("wcdm", "SN")]}


def omega_b_check():
    diffs = []
    for i in range(50):
        for model in ("lcdm", "wcdm"):
            base = os.path.join(ROOT, "runs", "nosh-w-1.00", f"mock_{i:03d}", model)
            a, b = (os.path.join(base, f, "result.json") for f in ("minimize_sn", "minimize_sn_wbfree"))
            if os.path.exists(a) and os.path.exists(b):
                diffs.append(load_result(a)["chi2_min"] - load_result(b)["chi2_min"])
    return np.array(diffs)


FIGURES = {   # path: (width in, height in, base font pt, legend font pt, legend columns)
    os.path.join(ROOT, "results", "discrimination.pdf"): (5.2, 3.8, 10, 7.5, 3),
    os.path.join(ROOT, "paper", "figures", "discrimination.pdf"): (3.4, 3.0, 8, 7, 2),
}


def figure(data, real):
    for path, layout in FIGURES.items():
        draw_figure(data, real, path, *layout)


def draw_figure(data, real, path, width, height, fs, legend_fs, ncol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = fs
    colours = {"nosh-w-1.00": "#999999", "nosh-w-0.91": "#0072B2", "nosh-step": "#E69F00", "nosh-z2": "#CC79A7"}
    fig, ax = plt.subplots(figsize=(width, height))
    for label in FIGURE_SETS:
        rows = data[label]
        ax.scatter(column(rows, "w"), column(rows, "Q_wcdm"), s=7, alpha=0.6,     # true values, no floor
                   color=colours[label], label=FIGURE_LABELS[label], lw=0)
    if real:
        ax.scatter([real["w"]], [real["Q_wcdm"]], marker="*", s=110, color="black",
                   label="real data (Pantheon+)", zorder=5)
    # the matched threshold of the headline numbers: flags 5% of the real-w mocks
    cut = threshold(column(data["nosh-w-0.91"], "Q_wcdm"))
    ax.axhline(cut, color="#222222", lw=1.1, ls="--", zorder=4)
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    for txt, dy, va in (("threshold", 2, "bottom"), (f"{cut:.2f}", -2, "top")):   # word above, value below
        ax.annotate(txt, (0.02, cut), xycoords=("axes fraction", "data"), xytext=(7, dy),   # 7 pt in from the axis
                    textcoords="offset points", ha="left", va=va, fontsize=legend_fs + 0.5,
                    fontweight="bold", color="#222222", zorder=6, path_effects=halo)
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.004)
    ax.set_xlabel("best-fit w (joint fit)")
    ax.set_ylabel(r"$Q_{w\mathrm{CDM}}$ (DESI–supernova tension)")
    ax.spines[["top", "right"]].set_visible(False)
    leg = fig.legend(fontsize=legend_fs, frameon=False, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    handles = getattr(leg, "legend_handles", None) or leg.legendHandles
    for h, t in zip(handles, leg.get_texts()):          # legend dots larger than the plot's dots
        h.set_sizes([110 if t.get_text().startswith("real data") else 36])
        h.set_alpha(1)
    fig.tight_layout(rect=(0, 0, 1, 0.86 if ncol == 3 else 0.8))
    fig.savefig(path)
    plt.close(fig)
    print(f"\nfigure: {path}")


def main():
    rng = np.random.default_rng(1)
    data = {label: load_set(label) for label in SETS}
    if "--figure-only" in sys.argv:
        figure(data, real_point())
        return
    print("mocks with every fit:", {k: len(v) for k, v in data.items()})
    if not all(len(v) >= 20 for v in data.values()):
        print("too few finished mocks for the tables")
        return

    print("\n=== 1. Fit health")
    for label, rows in data.items():
        neg = column(rows, "Q_lcdm").min(), column(rows, "Q_wcdm").min()
        weak = int(np.sum(column(rows, "agreeing_starts_min") < 2))
        print(f"  {label:12s} fits where < 2 starts reached the minimum: {weak:3d}/{len(rows)};"
              f" lowest Q: LCDM {neg[0]:+.3f}, wCDM {neg[1]:+.3f};"
              f" failed starts {int(column(rows, 'failed_starts').sum())}")
    d = omega_b_check()
    if len(d):
        print(f"  omega_b free vs fixed in supernova-only fits ({len(d)} fits):"
              f" chi2 difference max |{np.abs(d).max():.4f}|, mean {d.mean():+.4f}")

    print("\n=== 2. Calibration: mean of each statistic (linear-model prediction: noise + lambda)")
    try:
        pred = linear_predictions()
    except Exception as e:                      # CLASS unavailable: tables without predictions
        print(f"  (no linear-model predictions: {e})")
        pred = {}
    print(f"  {'set':12s} {'n':>4s} {'mean w':>14s} {'mean dchi2':>15s} {'mean Q_LCDM':>15s} {'mean Q_wCDM':>15s}")
    for label, rows in data.items():
        p = pred.get(label)
        cells = [f"{column(rows, 'w').mean():+.3f}" + (f" ({p['w']:+.3f})" if p else "")]
        for key, dof in (("dchi2", 1), ("Q_lcdm", 1), ("Q_wcdm", 2)):
            cells.append(f"{column(rows, key).mean():5.2f}" + (f" ({dof + p[key]:5.2f})" if p else ""))
        print(f"  {label:12s} {len(rows):4d} " + " ".join(f"{c:>15s}" for c in cells))
    null = data["nosh-w-1.00"]
    print(f"  null false-alarm rates: Q_LCDM p < 0.05 {rate_text(chi2.sf(column(null, 'Q_lcdm'), 1) < 0.05)},"
          f" Q_wCDM p < 0.05 {rate_text(chi2.sf(column(null, 'Q_wcdm'), 2) < 0.05)},"
          f" dchi2 > 3.84 {rate_text(column(null, 'dchi2') > 3.84)}")

    print(f"\n=== 3. Is it a real w or a supernova offset? Reference: {REFERENCE} "
          f"(threshold: {100 * ALPHA:.0f}% of real-w mocks above it)")
    ref = data[REFERENCE]
    print(f"  {'score':10s} {'threshold':>9s}" + "".join(f"{SETS[o] + ' flagged':>30s}" for o in OFFSETS)
          + "".join(f"{'AUC ' + o[5:]:>20s}" for o in OFFSETS))
    for key, name in (("Q_wcdm", "Q_wCDM"), ("dchi2_sn", "dchi2 SN"), ("dchi2", "delta chi2"),
                      ("Q_lcdm", "Q_LCDM")):
        r = column(ref, key)
        line = f"  {name:10s} {threshold(r):9.2f}"
        for o in OFFSETS:
            x = column(data[o], key)
            rate, (lo, hi) = detection(r, x, rng)
            line += f"{f'{100 * rate:5.1f}% [{100 * lo:.0f}-{100 * hi:.0f}]':>30s}"
        for o in OFFSETS:
            x = column(data[o], key)
            lo, hi = auc_range(r, x, rng)
            line += f"{f'{auc(r, x):.2f} [{lo:.2f}-{hi:.2f}]':>20s}"
        print(line)
    # the two scores that work, side by side: paired bootstrap of the difference in detection rate
    # (the same resampled mocks for both scores, since both come from the same fits)
    t_q, t_sn = threshold(column(ref, "Q_wcdm")), threshold(column(ref, "dchi2_sn"))
    line = "  Q_wCDM minus dchi2 SN, flagged rate (paired bootstrap):"
    for o in OFFSETS:
        q, sn = column(data[o], "Q_wcdm"), column(data[o], "dchi2_sn")
        diffs = []
        for _ in range(BOOTSTRAP):
            i, j = rng.integers(0, len(ref), len(ref)), rng.integers(0, len(q), len(q))
            rq, rs = column(ref, "Q_wcdm")[i], column(ref, "dchi2_sn")[i]
            diffs.append(np.mean(q[j] > threshold(rq)) - np.mean(sn[j] > threshold(rs)))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        line += f" {SETS[o]} {100 * (np.mean(q > t_q) - np.mean(sn > t_sn)):+.1f} pts [{100 * lo:+.0f} to {100 * hi:+.0f}],"
    print(line.rstrip(","))
    lc = column(data["nosh-w-1.00"], "Q_wcdm")
    print(f"  cross-check of the matched threshold {t_q:.2f} on the LCDM mocks without offset"
          f" (the noise the offsets are built on): {rate_text(lc > t_q)};"
          f" chi2_2 predicts {100 * chi2.sf(t_q, 2):.1f}%")
    cut = chi2.isf(0.05, 2)
    print(f"  fixed cut Q_wCDM > {cut:.2f}: real w {rate_text(column(ref, 'Q_wcdm') > cut)}, "
          + ", ".join(f"{SETS[o]} {rate_text(column(data[o], 'Q_wcdm') > cut)}" for o in OFFSETS))
    sel = {label: [r for r in data[label] if r["dchi2"] > 3.84] for label in (REFERENCE,) + OFFSETS}
    q = {label: column(rows, "Q_wcdm") for label, rows in sel.items()}
    print(f"  only mocks with dchi2 > 3.84 (n: " + ", ".join(f"{SETS[k]} {len(v)}" for k, v in sel.items()) + ")")
    print(f"    fixed cut {cut:.2f}: " + ", ".join(f"{SETS[k]} {rate_text(v > cut)}" for k, v in q.items()))
    t = threshold(q[REFERENCE])
    line = f"    threshold recalibrated on this subset ({t:.2f}; real w above it {100 * np.mean(q[REFERENCE] > t):.1f}%):"
    for o in OFFSETS:
        rate, (lo, hi) = detection(q[REFERENCE], q[o], rng)    # bootstrap re-estimates the threshold too
        line += f" {SETS[o]} {100 * rate:5.1f}% [{100 * lo:.0f}-{100 * hi:.0f}],"
    print(line.rstrip(","))
    if pred:
        print("  linear-model prediction for the fixed cut: "
              + ", ".join(f"{SETS[label]} {100 * ncx2.sf(cut, 2, max(pred[label]['Q_wcdm'], 1e-9)):.0f}%"
                          for label in (REFERENCE,) + OFFSETS))

    real = real_point()
    if real:
        print(f"\n=== 4. Real data (Pantheon+ without SH0ES, same minimiser): w = {real['w']:+.3f},"
              f" delta chi2 = {real['dchi2']:.2f}, Q_LCDM = {real['Q_lcdm']:.2f}, Q_wCDM = {real['Q_wcdm']:.2f}")
        for label, rows in data.items():
            q = column(rows, "Q_wcdm")
            print(f"  {label:12s} mocks with Q_wCDM <= real: {rate_text(q <= max(real['Q_wcdm'], 0))}")
    print("\n=== 5. Chain audit: DIC - (dchi2 - 2) and ln B - (cut - dchi2)/2 (0 if they are cuts on dchi2)")
    from analysis.systematic_mocks import chain_residuals
    for label in SETS:
        res = chain_residuals(label, range(10))
        if len(res) == 0:
            print(f"  {label:12s} no mocks with chains yet")
            continue
        finite = res[np.isfinite(res[:, 1])]
        print(f"  {label:12s} {len(res):2d} mocks: DIC {res[:, 0].mean():+.2f} +- {res[:, 0].std(ddof=1) if len(res) > 1 else 0:.2f};"
              f" ln B {finite[:, 1].mean() if len(finite) else float('nan'):+.2f}"
              f" +- {finite[:, 1].std(ddof=1) if len(finite) > 1 else 0:.2f}"
              f" ({len(res) - len(finite)} infinite); ln B cut {res[:, 2].min():.2f}-{res[:, 2].max():.2f};"
              f" verdicts differing from the cut: DIC {int(res[:, 3].sum())}, ln B {int(res[:, 4].sum())};"
              f" largest |ln B residual| {np.abs(finite[:, 1]).max():.2f}")
        for row in res[(res[:, 3] > 0) | (res[:, 4] > 0) | (np.abs(res[:, 1]) > 1)]:
            print(f"    mock {int(row[5])}: dchi2 {row[6]:.2f}, delta DIC {row[7]:+.2f}, ln B {row[8]:+.2f},"
                  f" (w_mean + 1) / sigma_w {row[9]:+.1f}, residuals DIC {row[0]:+.2f}, ln B {row[1]:+.2f}")
    if "--figure" in sys.argv:
        figure(data, real)


if __name__ == "__main__":
    main()
