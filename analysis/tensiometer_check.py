"""
Independent check of the dataset-tension numbers (analysis/tension.py,
analysis/tension_metrics.py) with tensiometer (Raveri & Hu 2019, arXiv:1806.04649;
Raveri, Zacharegkas & Hu 2020, arXiv:1912.04880; Raveri & Doux 2021, arXiv:2105.03324),
on the same chains and burn-in.

    python analysis/tensiometer_check.py

Needs tensiometer 1.1.0, TensorFlow >= 2.16 and tf_keras (a separate environment: the main
one has no TensorFlow).

For each supernova sample against DESI (BAO + BBN), in LCDM and wCDM:
  Q_DM     parameter difference: ours, and tensiometer's (which also corrects for the
           prior and keeps only the directions the data constrain; the prior on the
           derived Omega_m is approximated by a flat range, OMEGA_M_RANGE);
  Q_DMAP   goodness-of-fit loss from the chi2 of the cobaya best fits in the chain
           folders (chain.minimum.txt), with tensiometer's degrees of freedom
           N_eff(DESI) + N_eff(SN) - N_eff(both). tensiometer's own Q_DMAP cannot read
           cobaya best fits: it takes their -log(Like) line, which is -log(posterior)
           = chi2 / 2 + log(prior volume), as if it were a chi2. That halves Q_DMAP and
           adds the difference of the log prior volumes: for Pantheon+ with SH0ES it gives
           6.9 instead of 22.0 in LCDM and 6.0 instead of 22.1 in wCDM. So Q_DMAP is
           formed here from the chi2 column;
  shift    exact parameter shift: ours (kernel density; "unresolved" when the tail is
           beyond its numerical resolution of 3.66 sigma), tensiometer's kernel density
           (FFT in 1 and 2 dimensions, its default adaptive method in 3; "unresolved"
           when no difference sample is less probable than zero shift; in 3 dimensions
           also with a fixed kernel width of 0.5 in whitened units, "KDE w0.5"), and
           tensiometer's normalizing flow, trained N_FLOW times with different seeds. tensiometer's
           flows need at least 2 parameters (in 1 dimension its permutation search never
           ends), so the 1-parameter rows have the kernel density only; there the density
           is one-dimensional and our estimate is already resolved.
Every probability is an equivalent number of sigma, as in tension_metrics.py.
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # tensiometer's flows need Keras 2 (package tf_keras)
os.environ.setdefault("COBAYA_NOMPI", "1")

import numpy as np  # noqa: E402
from scipy.stats import chi2 as chi2_dist  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.collect import BURN_IN  # noqa: E402
from analysis.tension import SAMPLES  # noqa: E402
from analysis.tension_metrics import n_eps, q_dm, samples, shared, sigma  # noqa: E402

N_FLOW = 5               # independent flow trainings per row
BOOST = 4                # difference-chain length, in units of the longer chain
OMEGA_M_RANGE = [0.0, 1.0]   # Omega_m is derived, so its chains carry no range;
                             # tensiometer needs one for the prior correction. An
                             # approximation: the real prior on Omega_m is the one
                             # implied by the flat priors on H0, omega_b and omega_cdm


def load(*path):
    from getdist import chains, loadMCSamples

    chains.print_load_details = False
    s = loadMCSamples(os.path.join(ROOT, "runs", *path, "mcmc", "chain"), settings={"ignore_rows": BURN_IN})
    s.ranges.setRange("Omega_m", OMEGA_M_RANGE)
    return s


def chi2_min(*path):
    """chi2 of the cobaya best fit saved next to the chain."""
    with open(os.path.join(ROOT, "runs", *path, "mcmc", "chain.minimum.txt")) as f:
        names, values = f.readline().lstrip("#").split(), f.readline().split()
    return float(values[names.index("chi2")])


def shift(diff, names, seed):
    import tensiometer.mcmc_tension as mt
    import tensorflow as tf

    np.random.seed(seed)
    tf.random.set_seed(seed)
    (p, low, up), _ = mt.flow_parameter_shift(diff, param_names=names, feedback=0, pop_size=1,
                                              epochs=100, prior_bijector=None)
    return sigma(p), sigma(low), sigma(up)


def row(subset, joint, model):
    import tensiometer.gaussian_tension as gt
    import tensiometer.mcmc_tension as mt

    names = shared(subset, model)
    desi, sn, both = load("tension", "bao_bbn", model), load("tension", subset, model), load(joint, model)

    a, wa, _ = samples(os.path.join(ROOT, "runs", "tension", "bao_bbn", model, "mcmc"), names)
    b, wb, _ = samples(os.path.join(ROOT, "runs", "tension", subset, model, "mcmc"), names)
    q_ours, nu = q_dm(a, wa, b, wb)
    n_ours, resolved = n_eps(a, wa, b, wb)

    q_tm, nu_tm = gt.Q_DM(desi, sn, param_names=names)
    neff = [gt.get_Neff(c) for c in (desi, sn, both)]
    dof = neff[0] + neff[1] - neff[2]
    q_map = chi2_min(joint, model) - chi2_min("tension", "bao_bbn", model) - chi2_min("tension", subset, model)

    np.random.seed(0)
    diff = mt.parameter_diff_chain(desi, sn, param_names=names, boost=BOOST)
    dnames = diff.getParamNames().list()
    if nu == 1:
        kde = mt.kde_parameter_shift_1D_fft(diff, param_names=dnames, feedback=0)
    elif nu == 2:
        kde = mt.kde_parameter_shift_2D_fft(diff, param_names=dnames, feedback=0)
    else:
        kde = mt.kde_parameter_shift(diff, param_names=dnames, feedback=0)
    # no difference sample less probable than zero shift: the tail is not resolved
    n_kde = sigma(kde[0]) if kde[0] < 1 else "unresolved"
    kde_w05 = sigma(mt.kde_parameter_shift(diff, param_names=dnames, scale=0.5, feedback=0)[0]) if nu == 3 else "-"
    flows = [shift(diff, dnames, seed) for seed in range(N_FLOW)] if nu > 1 else []
    n_flow = [f[0] for f in flows] or [float("nan")]
    return {"nu": nu,
            "Q_DM ours": q_ours, "Q_DM tm": q_tm, "dof tm": nu_tm,
            "N_DM tm": sigma(chi2_dist.cdf(q_tm, nu_tm)) if nu_tm else float("nan"),
            "Q_DMAP min": q_map, "N_eff dof": dof, "N_DMAP": sigma(chi2_dist.cdf(q_map, dof)),
            "N_EPS ours": n_ours if resolved else "unresolved",
            "N_KDE tm": n_kde, "KDE w0.5": kde_w05,
            "N_flow": float(np.median(n_flow)),
            "flow seeds": (min(n_flow), max(n_flow)),
            "flow MC err": max((f[2] - f[1] for f in flows), default=float("nan")) / 2}


def fmt(v):
    if isinstance(v, tuple):
        return f"{v[0]:.2f}-{v[1]:.2f}"
    if isinstance(v, (int, str)):
        return str(v)
    return f"{v:.3g}"


def main():
    import tensiometer

    print(f"tensiometer {tensiometer.__version__}; burn-in {BURN_IN}; flows: {N_FLOW} seeds, "
          "median shown, 'flow seeds' = min-max over seeds, 'flow MC err' = largest half-width "
          "of the 68% sampling interval")
    for model in ("lcdm", "wcdm"):
        print(f"\nDESI (BAO + BBN) against each supernova sample, {model.upper()} "
              f"(shared parameters: Omega_m, + H0 with SH0ES{', + w' if model == 'wcdm' else ''})")
        keys = None
        for title, (subset, joint) in SAMPLES.items():
            r = row(subset, joint, model)
            if keys is None:
                keys = list(r)
                print(f"{'':22s}" + "".join(f"{k:>12s}" for k in keys))
            print(f"{title:22s}" + "".join(f"{fmt(r[k]):>12s}" for k in keys), flush=True)


if __name__ == "__main__":
    main()
