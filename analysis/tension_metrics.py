"""
Robustness check of the dataset tension Q: two other measures of the
DESI-supernova disagreement on the real data (Leizerovich, Landau & Scoccola
2024, arXiv:2312.08542; CosmoVerse White Paper 2025, arXiv:2504.01669, 3.1.8).

    python analysis/tension_metrics.py

Our Q (analysis/tension.py) is the "goodness-of-fit loss" Q_DMAP:
chi2_both - chi2_DESI - chi2_SN at the best fits. It asks how much worse one
shared fit is than two separate fits. The measures here ask instead how far
apart the two datasets put the shared parameters (Omega_m, plus H0 with SH0ES,
plus w in wCDM), using the chains of each dataset alone:

  Q_DM   (parameter difference): (mean_A - mean_B)^T (C_A + C_B)^-1 (mean_A - mean_B),
         a chi2 with nu = number of shared parameters if both posteriors are Gaussian;
  EPS    (exact parameter shift): the distribution of the difference theta_A - theta_B
         of independent samples, smoothed with a kernel density; the probability of
         a shift is the mass of that distribution where its density is higher than at
         zero difference. No Gaussian assumption.

For Gaussian posteriors, flat priors and a linear model, Q_DM equals Q_DMAP.
Every probability is turned into an equivalent number of sigma, N = sqrt(2) erfinv(P).
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("COBAYA_NOMPI", "1")

import numpy as np  # noqa: E402
from scipy.special import erfinv  # noqa: E402
from scipy.stats import chi2 as chi2_dist  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.collect import BURN_IN  # noqa: E402
from analysis.tension import SAMPLES, tension  # noqa: E402

N_EPS = 20_000           # sample pairs for the parameter-shift density
N_EVAL = 40_000          # pairs where it is evaluated
MIN_TAIL = 10            # fewer evaluated pairs than this beyond zero shift: tail not resolved,
                         # resolution sqrt(2) erfinv(1 - MIN_TAIL / N_EVAL) = 3.66 sigma
N_BOOT = 20              # block resamplings, for the numerical spread
BLOCK = 20               # rows per block, inside each chain; the integrated autocorrelation
                         # time is 2-4 rows (rows / effective samples)
W_EDGES = (-3.0, -0.3)   # prior on w
RNG = np.random.default_rng(1)


def shared(subset, model):
    return ["Omega_m"] + (["H0"] if subset == "pantheonplusshoes" else []) + (["w0_fld"] if model == "wcdm" else [])


def samples(folder, names, burn=BURN_IN):
    """Posterior samples (after burn-in) of the named parameters, their weights, and
    the chain each row belongs to."""
    from getdist import chains, loadMCSamples

    chains.print_load_details = False
    s = loadMCSamples(os.path.join(folder, "chain"), settings={"ignore_rows": burn})
    chain = np.concatenate([np.full(len(c.weights), k) for k, c in enumerate(s.getSeparateChains())])
    assert len(chain) == len(s.weights)
    return np.column_stack([s.samples[:, s.index[n]] for n in names]), s.weights, chain


def sigma(p):
    """Equivalent two-sided Gaussian number of sigma: the N with P(|x| < N) = p for a
    unit Gaussian. For the chi2 statistics p = 1 - (p-value), so a p-value of 8.5% gives
    1.72 sigma; it is not a probability that the disagreement is real."""
    return float(np.sqrt(2) * erfinv(min(p, 1 - 1e-16)))


def q_dm(a, wa, b, wb):
    ma, mb = np.average(a, axis=0, weights=wa), np.average(b, axis=0, weights=wb)
    ca = np.atleast_2d(np.cov(a.T, aweights=wa, ddof=0))      # weighted posterior moments
    cb = np.atleast_2d(np.cov(b.T, aweights=wb, ddof=0))
    d = ma - mb
    return float(d @ np.linalg.solve(ca + cb, d)), len(d)


def eps(a, wa, b, wb, bw=1.0):
    """Probability of a shift, from the difference of independent weighted samples.
    The differences are whitened (linear transform to unit covariance) before the
    kernel density; bw multiplies Scott's bandwidth. Returns (P, resolved). When fewer
    than MIN_TAIL evaluated pairs have a density below the one at zero shift, the tail
    is not resolved: the estimate only says the shift is beyond the numerical resolution."""
    ia = RNG.choice(len(a), N_EPS + N_EVAL, p=wa / wa.sum())
    ib = RNG.choice(len(b), N_EPS + N_EVAL, p=wb / wb.sum())
    diff = a[ia] - b[ib]
    white = np.linalg.inv(np.linalg.cholesky(np.atleast_2d(np.cov(diff.T))))
    z = diff @ white.T
    kde = gaussian_kde(z[:N_EPS].T)
    kde.set_bandwidth(kde.factor * bw)
    dens = kde(z[N_EPS:].T)
    at_zero = kde(np.zeros((z.shape[1], 1)))[0]
    below = int(np.sum(dens <= at_zero))
    return float(np.mean(dens > at_zero)), below >= MIN_TAIL


def blocks(x, w, chain):
    """Block bootstrap: inside each chain, cut the rows into blocks of BLOCK consecutive
    rows (the last one shorter) and redraw as many blocks with replacement. Keeps the
    autocorrelation, every row and the chain boundaries."""
    idx = []
    for k in np.unique(chain):
        rows = np.flatnonzero(chain == k)
        cuts = [rows[i:i + BLOCK] for i in range(0, len(rows), BLOCK)]
        idx += [cuts[j] for j in RNG.integers(0, len(cuts), len(cuts))]
    idx = np.concatenate(idx)
    return x[idx], w[idx]


def n_eps(a, wa, b, wb, bw=1.0):
    p, resolved = eps(a, wa, b, wb, bw)
    """Equivalent sigma; when the tail is not resolved, the numerical resolution
    sigma(1 - MIN_TAIL / N_EVAL) instead (not a statistical lower bound)."""
    return sigma(p) if resolved else sigma(1 - MIN_TAIL / N_EVAL), resolved


def row(subset, joint, model):
    names = shared(subset, model)
    desi = os.path.join(ROOT, "runs", "tension", "bao_bbn", model, "mcmc")
    sn = os.path.join(ROOT, "runs", "tension", subset, model, "mcmc")
    a, wa, ca = samples(desi, names)
    b, wb, cb = samples(sn, names)
    q, nu = q_dm(a, wa, b, wb)
    n_e, resolved = n_eps(a, wa, b, wb)
    boot_dm, boot_eps = [], []
    for _ in range(N_BOOT):
        a2, wa2 = blocks(a, wa, ca)
        b2, wb2 = blocks(b, wb, cb)
        boot_dm.append(sigma(chi2_dist.cdf(q_dm(a2, wa2, b2, wb2)[0], nu)))
        boot_eps.append(n_eps(a2, wa2, b2, wb2))
    a5, wa5, _ = samples(desi, names, 0.5)
    b5, wb5, _ = samples(sn, names, 0.5)
    variants = [sigma(chi2_dist.cdf(q_dm(a5, wa5, b5, wb5)[0], nu))]
    variants_eps = [n_eps(a5, wa5, b5, wb5)] + [n_eps(a, wa, b, wb, bw) for bw in (0.5, 2.0)]
    boot_ok = [v for v, ok in boot_eps if ok]
    edge = 0.0
    if model == "wcdm":
        w = b[:, names.index("w0_fld")]
        width = W_EDGES[1] - W_EDGES[0]
        edge = float(np.sum(wb[(w < W_EDGES[0] + 0.02 * width) | (w > W_EDGES[1] - 0.02 * width)]) / wb.sum())
    t = tension(subset, joint, model)
    q_map = t["best-fit check"]
    return {"nu": nu,
            "Q_DMAP": q_map, "N_DMAP": sigma(chi2_dist.cdf(q_map, nu)),
            "Q_DM": q, "N_DM": sigma(chi2_dist.cdf(q, nu)),
            "N_DM boot sd": float(np.std(boot_dm)),
            "N_DM burn 0.5": variants[0],
            "N_EPS": n_e, "EPS resolved": resolved,
            "N_EPS boot sd": float(np.std(boot_ok)) if len(boot_ok) > 1 else float("nan"),
            "EPS boot resolved": f"{len(boot_ok)}/{N_BOOT}",
            "N_EPS variants": (min(v for v, _ in variants_eps), max(v for v, _ in variants_eps)),
            "variants resolved": f"{sum(ok for _, ok in variants_eps)}/3",
            "SN weight near w edges": edge}


def fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no (limit)"
    if isinstance(v, tuple):
        return f"{v[0]:.2f}-{v[1]:.2f}"
    if isinstance(v, (int, str)):
        return str(v)
    return f"{v:.3g}"


def main():
    for model in ("lcdm", "wcdm"):
        print(f"\nDESI (BAO + BBN) against each supernova sample, {model.upper()} "
              f"(shared parameters: Omega_m, + H0 with SH0ES{', + w' if model == 'wcdm' else ''})")
        print("  N = equivalent sigma; boot sd = spread over chain-block resamplings; variants = burn-in 0.5"
              " and kernel width x0.5, x2; a limit (no) means fewer than MIN_TAIL sampled shifts were rarer than zero shift: N_EPS is then only the resolution limit")
        keys = None
        for title, (subset, joint) in SAMPLES.items():
            r = row(subset, joint, model)
            if keys is None:
                keys = list(r)
                print(f"{'':22s}" + "".join(f"{k:>17s}" for k in keys))
            print(f"{title:22s}" + "".join(f"{fmt(r[k]):>17s}" for k in keys))


if __name__ == "__main__":
    main()
