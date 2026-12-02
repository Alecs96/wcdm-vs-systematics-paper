"""
Forecast: what would cosmic chronometers (CC) add? Linear model only, no chains.

    python analysis/cc_forecast.py

Adds the 15 CC H(z) points of Moresco et al. (data/cc/, covariance as in
Moresco et al. 2020) to the linear model of the fit (analysis/systematics.py)
and compares, with and without CC:

1. sigma_w, with and without SH0ES;
2. without SH0ES, the discrimination forecast: for a real w = -0.91, the
   0.036 mag step at z = 0.1 and the z^2 drift (the mocks' sizes, EPS_NOSH),
   the bias in w, the noise-free delta chi2 (lambda) and the rate at which
   Q_LCDM (d = 1) and Q_wCDM (d = 2) pass their fixed 5% cuts. CC join the
   DESI side (they do not depend on the supernova offset);
3. CC alone in flat LCDM: which Omega_m they prefer, against DESI's 0.298 and
   the supernovae's 0.33-0.36.

Three CC covariances: the full one; the diagonal only (drops the correlated IMF
and SPS terms; the errors keep statistics and metallicity); and that diagonal
halved (variances halved, errors / sqrt 2: roughly twice as many independent
points, an optimistic bound).
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("COBAYA_NOMPI", "1")

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import chi2, ncx2  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.fitcheck import STEPS  # noqa: E402
from analysis.systematics import EPS_NOSH, SETUPS, W_BIAS, case, linear_model, sn_info  # noqa: E402
from mocks.make_mocks import load_universe, model_yaml  # noqa: E402

C_KMS = 299792.458
CC = os.path.join(ROOT, "data", "cc")


def cc_data():
    """z, H(z) and the three covariances."""
    z, hz, err = np.genfromtxt(os.path.join(CC, "HzTable_MM_BC03.dat"), comments="#",
                               usecols=(0, 1, 2), unpack=True, delimiter=",")
    zm, imf, _, _, sps_ooo = np.genfromtxt(os.path.join(CC, "data_MM20.dat"), comments="#", unpack=True)
    diag = np.diag(err ** 2)
    syst = sum(np.outer(hz * np.interp(z, zm, f) / 100, hz * np.interp(z, zm, f) / 100) for f in (imf, sps_ooo))
    return z, hz, {"full": diag + syst, "diagonal": diag, "diagonal / 2": diag / 2}


def hubble(params, z, supernovae):
    """H(z) in km/s/Mpc from CLASS, with the same settings as the fits."""
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(model_yaml("wcdm", supernovae))
    info.pop("sampler", None)
    model = get_model(info)
    model.logposterior(params)
    cls = model.theory["classy"].classy
    return np.array([cls.Hubble(zi) * C_KMS for zi in z])


def cc_jacobian(params, z, supernovae):
    cols = []
    for k in STEPS:
        up, down = dict(params), dict(params)
        up[k] += STEPS[k]
        down[k] -= STEPS[k]
        cols.append((hubble(up, z, supernovae) - hubble(down, z, supernovae)) / (2 * STEPS[k]))
    return np.column_stack(cols + [np.zeros(len(z))])          # last column: M, unseen by CC


def extend(jac, cov, jcc, ccov):
    n, m = len(jac), len(jcc)
    big = np.zeros((n + m, n + m))
    big[:n, :n], big[n:, n:] = cov, ccov
    return np.vstack([jac, jcc]), big


def rate(cut, dof, lam):
    return 100 * (ncx2.sf(cut, dof, lam) if lam > 1e-9 else chi2.sf(cut, dof))


def cc_alone(z, hz, cov):
    """Flat LCDM fit of CC alone (H0, Omega_m free); 68% range of Omega_m from the
    profile (chi2 within 1 of the minimum, H0 refitted)."""
    icov = np.linalg.inv(cov)

    def c2(p):
        r = hz - p[0] * np.sqrt(p[1] * (1 + z) ** 3 + 1 - p[1])
        return r @ icov @ r

    best = minimize(c2, [68, 0.3], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
    grid = np.linspace(0.05, 0.8, 1501)
    prof = np.array([minimize(lambda h: c2([h[0], om]), [best.x[0]], method="Nelder-Mead").fun for om in grid])
    inside = grid[prof <= best.fun + 1]
    return best.x, inside.min(), inside.max()


def main():
    z, hz, covs = cc_data()
    iw = list(STEPS).index("w0_fld")

    print("=== 1. sigma_w from the linear model")
    for title, (label, supernovae) in SETUPS.items():
        params = load_universe(label)
        jac, cov, nb, ns = linear_model(params, supernovae)
        jcc = cc_jacobian(params, z, supernovae)
        keep = np.ones(len(jac), bool)
        desi = np.ones(len(jac), bool)
        desi[nb:nb + ns] = False
        base = case(jac, cov, keep, desi, np.zeros(len(jac)), iw)["sigma_w"]
        line = f"  {title:14s} DESI + SN + BBN: {base:.4f}"
        for name, ccov in covs.items():
            j2, c2 = extend(jac, cov, jcc, ccov)
            k2, d2 = np.ones(len(j2), bool), np.append(desi, np.ones(len(z), bool))
            s = case(j2, c2, k2, d2, np.zeros(len(j2)), iw)["sigma_w"]
            line += f";  + CC ({name}): {s:.4f} ({100 * (1 - s / base):.1f}% smaller)"
        print(line)

    print("\n=== 2. Without SH0ES: discrimination forecast (CC on the DESI side)")
    label, supernovae = SETUPS["without SH0ES"]
    params = load_universe(label)
    jac, cov, nb, ns = linear_model(params, supernovae)
    jcc = cc_jacobian(params, z, supernovae)
    zs, cal = sn_info(supernovae)
    sn_rows = np.zeros(len(jac), bool)
    sn_rows[nb:nb + ns] = True
    zf = np.zeros(len(jac))
    zf[nb:nb + ns] = zs
    calf = np.zeros(len(jac), bool)
    calf[nb:nb + ns] = cal
    truths = {"real w = -0.91": jac[:, iw] * W_BIAS,
              "step z = 0.1": np.where(sn_rows & ~calf, (zf > 0.1).astype(float), 0) * EPS_NOSH["nosh-step"],
              "z^2 drift": np.where(sn_rows & ~calf, zf ** 2, 0) * EPS_NOSH["nosh-z2"]}
    variants = {"no CC": None, **covs}
    print(f"  {'truth':16s} {'data':14s} {'bias w':>7s} {'lambda dchi2':>13s} {'P(dchi2>3.84)':>14s}"
          f" {'Q_LCDM flag':>12s} {'Q_wCDM flag':>12s}")
    for tname, delta in truths.items():
        for vname, ccov in variants.items():
            if ccov is None:
                j2, c2, d2, desi = jac, cov, delta, ~sn_rows
            else:
                j2, c2 = extend(jac, cov, jcc, ccov)
                if tname.startswith("real"):        # a real w also shifts H(z)
                    d2 = np.append(delta, jcc[:, iw] * W_BIAS)
                else:                               # a supernova offset leaves CC untouched
                    d2 = np.append(delta, np.zeros(len(z)))
                desi = np.append(~sn_rows, np.ones(len(z), bool))
            r = case(j2, c2, np.ones(len(j2), bool), desi, d2, iw)
            print(f"  {tname:16s} {vname:14s} {r['bias_w']:+7.3f} {r['lambda']:13.2f}"
                  f" {rate(3.84, 1, r['lambda']):13.0f}% {rate(chi2.isf(0.05, 1), 1, r['tension_lcdm']):11.0f}%"
                  f" {rate(chi2.isf(0.05, 2), 2, r['tension_wcdm']):11.0f}%")

    print("\n=== 3. CC alone, flat LCDM (H0, Omega_m free; 1-sigma from the profile)")
    for name, ccov in covs.items():
        (h0, om), lo, hi = cc_alone(z, hz, ccov)
        print(f"  {name:14s} H0 = {h0:.1f}, Omega_m = {om:.3f} (68%: {lo:.3f} to {hi:.3f})")
    print("  for comparison: DESI (BAO + BBN) 0.298 +- 0.008; supernovae alone 0.33-0.36")


if __name__ == "__main__":
    main()
