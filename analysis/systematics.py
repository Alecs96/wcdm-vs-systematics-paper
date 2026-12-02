"""
Can a supernova systematic error fake w != -1? A prediction from the linear
(Fisher) model of the fit, before any mocks. Needs CLASS.

    python analysis/systematics.py

The true universe is LCDM (the w-1.00 mock universe). A systematic error
eps * shape(z) is added to the supernova magnitudes, with three shapes:

  step      high-redshift supernovae (z > 0.1) offset against low-redshift ones,
            as from a calibration offset between surveys (cf. DES-Y5 -> Dovekie)
  linear    an offset growing with redshift, eps * z, as from evolution
  SH0ES     the Cepheid-calibrated distances offset: a wrong H0 calibration

In the linear model a data offset delta shifts the best fit by
(J^T C^-1 J)^+ J^T C^-1 delta (J: how the data change with each parameter,
C: data covariance), and the delta chi2 between LCDM and wCDM becomes a
non-central chi2 with 1 degree of freedom and non-centrality
lambda = (bias in w / sigma_w)^2. So each tool's rate of saying "wCDM" follows
from its cut c on delta chi2: P(noncentral chi2_1(lambda) > c). The DESI-SN
tension statistic of analysis/tension.py works the same way, with
non-centrality chi2_both - chi2_DESI - chi2_SN of the offset alone, and d
degrees of freedom (1 without SH0ES, 2 with).

Each case is run with SH0ES (the w-1.00 universe and Pantheon+SH0ES) and
without (the nosh-w-1.00 universe and Cobaya's Pantheon+ likelihood: 1590
supernovae, magnitude free). The "eps to match" column is the offset whose
lambda equals the real data's delta chi2 for that choice: the size of
systematic error that would explain the real-data preference on its own.

Without SH0ES the script also prints the residual-tension table: for truths
that all bias w by W_BIAS (a real w, and offsets of several shapes sized to
match), the non-centrality of the tension statistic in LCDM and in wCDM, and
how often Q_wCDM <= 1 (2 degrees of freedom: Omega_m and w). A real w leaves
no tension in wCDM; an offset leaves what w cannot absorb. EPS_NOSH holds the
sizes used for the nosh-* offset mocks (from that table), each frozen before
its mocks were fitted: nosh-step and nosh-z2 first, nosh-linear and nosh-step04
later (15 Nov 2026).
"""

import os
import sys

import numpy as np
from scipy.stats import chi2, ncx2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.fitcheck import STEPS  # noqa: E402
from mocks.make_mocks import load_universe, predictions, sn_likelihood  # noqa: E402

Z_STEP = 0.1
SHAPES = {"step": lambda z: (z > Z_STEP).astype(float), "linear": lambda z: z}
W_BIAS = 0.09            # the real Pantheon+ shift of w without SH0ES
TENSION_SHAPES = {"step z = 0.1": lambda z: (z > 0.1).astype(float), "linear": lambda z: z,
                  "step z = 0.4": lambda z: (z > 0.4).astype(float), "z2": lambda z: z ** 2}
# mag per unit shape, biasing w by W_BIAS in the nosh-w-1.00 linear model (printed by main),
# keyed by the mock set (mocks/make_mocks.py, SYSTEMATICS)
EPS_NOSH = {"nosh-step": -0.0365, "nosh-z2": -0.1170, "nosh-linear": -0.0738, "nosh-step04": -0.0551}
EPS = (0.01, 0.02, 0.04)                               # mag
# cut on delta chi2 per tool; ln B's moves with sigma_w (real-data values)
CUTS = {"AIC/DIC": 2.0, "BIC, BAO": np.log(13), "dchi2 test": 3.84}
CUTS_DATA = {"with SH0ES": {"ln B": 7.08, "BIC, all": np.log(1671)},
             "without SH0ES": {"ln B": 6.6, "BIC, all": np.log(1604)}}
REAL_DCHI2 = {"with SH0ES": 1.47, "without SH0ES": 4.65}
SETUPS = {"with SH0ES": ("w-1.00", "pantheonplusshoes"), "without SH0ES": ("nosh-w-1.00", "pantheonplus")}


def sn_info(supernovae="pantheonplusshoes"):
    sn = sn_likelihood(supernovae)
    z = np.asarray(sn.zcmb)
    return z, np.asarray(getattr(sn, "is_calibrator", np.zeros(len(z), bool)), bool)


def linear_model(params, supernovae="pantheonplusshoes"):
    """Data vector derivatives J (columns: STEPS parameters, then M) and covariance C,
    over [BAO, SN, BBN]."""
    def vector(p):
        pr = predictions(p, supernovae)
        return np.concatenate([pr[k][0] for k in ("bao", "sn", "bbn")]), pr

    _, pr = vector(params)
    nb, ns = len(pr["bao"][0]), len(pr["sn"][0])
    cols = []
    for k in STEPS:
        up, down = dict(params), dict(params)
        up[k] += STEPS[k]
        down[k] -= STEPS[k]
        cols.append((vector(up)[0] - vector(down)[0]) / (2 * STEPS[k]))
    m = np.zeros(nb + ns + 1)
    m[nb:nb + ns] = 1
    cov = np.zeros((nb + ns + 1,) * 2)
    cov[:nb, :nb], cov[nb:nb + ns, nb:nb + ns] = pr["bao"][1], pr["sn"][1]
    cov[-1, -1] = pr["bbn"][1][0, 0]
    return np.column_stack(cols + [m]), cov, nb, ns


def fit(jac, icov, delta):
    """Best-fit parameter shift and chi2_min for a noiseless data offset. Columns are
    rescaled before the pseudo-inverse, which handles parameters a subset cannot see."""
    scale = np.sqrt(np.einsum("ij,jk,ki->i", jac.T, icov, jac))
    scale[scale == 0] = 1
    j = jac / scale
    fisher_inv = np.linalg.pinv(j.T @ icov @ j, rcond=1e-10, hermitian=True)
    shift = fisher_inv @ j.T @ icov @ delta
    return shift / scale, float(delta @ icov @ delta - (j @ shift) @ icov @ delta), fisher_inv / np.outer(scale, scale)


def case(jac, cov, keep, desi, delta, iw):
    """Bias in w, delta chi2 (LCDM - wCDM) and tension non-centrality in LCDM."""
    j, c, d = jac[keep], cov[np.ix_(keep, keep)], delta[keep]
    a, b = desi[keep], ~desi[keep]
    lcdm = [i for i in range(jac.shape[1]) if i != iw]
    out = {}
    for model, cols in (("lcdm", lcdm), ("wcdm", list(range(jac.shape[1])))):
        chis = {}
        for name, rows in (("both", np.ones(len(d), bool)), ("DESI", a), ("SN", b)):
            icov = np.linalg.inv(c[np.ix_(rows, rows)])
            shift, chis[name], finv = fit(j[np.ix_(rows, cols)], icov, d[rows])
            if model == "wcdm" and name == "both":
                out["bias_w"], out["sigma_w"] = shift[iw], np.sqrt(finv[iw, iw])
        out[f"chi2_{model}"] = chis["both"]
        out[f"tension_{model}"] = chis["both"] - chis["DESI"] - chis["SN"]
    out["lambda"] = out["chi2_lcdm"] - out["chi2_wcdm"]
    return out


def rate(cut, lam, dof=1):
    return 100 * (ncx2.sf(cut, dof, lam) if lam > 1e-12 else chi2.sf(cut, dof))


def setup(title):
    """Linear model of one setup, plus the rows and redshifts needed to build offsets."""
    label, supernovae = SETUPS[title]
    z, cal = sn_info(supernovae)
    jac, cov, nb, ns = linear_model(load_universe(label), supernovae)
    n = nb + ns + 1
    sn_rows = np.zeros(n, bool)
    sn_rows[nb:nb + ns] = True
    cal_rows = np.zeros(n, bool)
    cal_rows[nb:nb + ns] = cal
    z_full = np.zeros(n)
    z_full[nb:nb + ns] = z
    return jac, cov, sn_rows, cal_rows, z_full


def tension_table(iw):
    """Residual tension without SH0ES, for truths that all bias w by W_BIAS."""
    jac, cov, sn_rows, cal_rows, z_full = setup("without SH0ES")
    keep, desi = np.ones(len(z_full), bool), ~sn_rows
    print(f"\n=== without SH0ES: truths that bias w by {W_BIAS:+.2f}; tension non-centralities")
    print(f"  {'truth':14s} {'eps (mag)':>10s} {'bias w':>7s} {'lambda dchi2':>13s} {'lam Q_LCDM':>11s}"
          f" {'lam Q_wCDM':>11s} {'P(Q_wCDM<=1)':>13s}")
    # a real w: the data offset is the change of the prediction, J_w * W_BIAS
    rows = {"real w": (jac[:, iw] * W_BIAS, None)}
    for name, f in TENSION_SHAPES.items():
        unit = np.where(sn_rows & ~cal_rows, f(z_full), 0.0)
        eps = W_BIAS / case(jac, cov, keep, desi, unit, iw)["bias_w"]
        rows[name] = (eps * unit, eps)
    for name, (delta, eps) in rows.items():
        r = case(jac, cov, keep, desi, delta, iw)
        lam_w = max(r["tension_wcdm"], 0.0)
        p = ncx2.cdf(1, 2, lam_w) if lam_w > 1e-9 else chi2.cdf(1, 2)
        print(f"  {name:14s} {'' if eps is None else f'{eps:+.4f}':>10s} {r['bias_w']:+7.3f} {r['lambda']:13.2f}"
              f" {r['tension_lcdm']:11.2f} {r['tension_wcdm']:11.2f} {100 * p:12.1f}%")
    print("  eps: mag per unit shape (step: the step; linear: per unit z; z2: per unit z^2).")


def main():
    iw = list(STEPS).index("w0_fld")
    for title in SETUPS:
        jac, cov, sn_rows, cal_rows, z_full = setup(title)
        n = len(z_full)
        keep, desi = np.ones(n, bool), ~sn_rows
        shapes = {name: np.where(sn_rows & ~cal_rows, f(z_full), 0.0) for name, f in SHAPES.items()}
        if title == "with SH0ES":
            shapes["SH0ES"] = cal_rows.astype(float)
        dof = 2 if title == "with SH0ES" else 1
        cuts = {**CUTS, **CUTS_DATA[title]}
        print(f"\n=== {title}: truth LCDM, supernova offset eps * shape")
        print(f"  {'shape':7s} {'eps':>5s} {'bias w':>7s} {'lambda':>7s}"
              + "".join(f"{k:>11s}" for k in cuts)
              + f"{'tension':>9s}{'flagged':>9s}{'gof dchi2':>10s}")
        for shape, unit in shapes.items():
            if shape == "SH0ES" and title == "without SH0ES":
                continue
            per_unit = case(jac, cov, keep, desi, unit, iw)
            eps_match = np.sqrt(REAL_DCHI2[title] / per_unit["lambda"])
            for eps in EPS + (eps_match,) if shape != "SH0ES" else (0.05, 0.10, 0.15, eps_match):
                r = case(jac, cov, keep, desi, eps * unit, iw)
                flag = rate(chi2.isf(0.05, dof), r["tension_lcdm"], dof)
                tag = " match" if eps == eps_match else ""
                print(f"  {shape:7s} {eps:5.3f} {r['bias_w']:+7.3f} {r['lambda']:7.2f}"
                      + "".join(f"{rate(c, r['lambda']):10.0f}%" for c in cuts.values())
                      + f"{r['tension_lcdm']:9.2f}{flag:8.0f}%{r['chi2_lcdm']:10.2f}{tag}")
        print(f"  sigma_w {r['sigma_w']:.4f}. Rates: how often each tool says wCDM (truth LCDM).")
        print("  tension: non-centrality of the DESI-SN statistic in LCDM; flagged: p < 0.05.")
        print("  gof dchi2: how much worse the LCDM fit gets (the fit check's view).")
    tension_table(iw)


if __name__ == "__main__":
    main()
