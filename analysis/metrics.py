"""
The five statistical tools, computed from run outputs.

Every function takes plain numbers or arrays, so it can be checked on a problem
with exact answers (tests/test_metrics.py) before it is used
on real runs.

Conventions, for a simple model (LCDM) nested in an extended one (wCDM):
  differences of chi2, AIC, BIC, DIC are   simple - extended:
      positive = the extended model is preferred;
  ln B (Bayes factor) is   ln Z_simple - ln Z_extended:
      positive = the simple model is preferred (as quoted in the paper);
  suspiciousness: large d - 2 ln S (small p) = the extended model is preferred.
chi2 always means -2 ln(likelihood) WITHOUT any prior constant (note that
Cobaya's minimum-file header and CLiENT's target both include one).
"""

import numpy as np
from scipy.stats import chi2 as chi2_dist


def aic(chi2_min, k):
    """Akaike: best-fit chi2 plus 2 per parameter."""
    return chi2_min + 2 * k


def bic(chi2_min, k, n):
    """Bayesian information criterion: best-fit chi2 plus ln(n) per parameter."""
    return chi2_min + k * np.log(n)


def dic(chi2_samples, weights, chi2_at_mean):
    """Deviance information criterion from posterior samples.

    Dbar = posterior mean of chi2; pD = Dbar - chi2(posterior mean), the
    effective number of parameters; DIC = Dbar + pD. Also returns pV = var(chi2)/2,
    the alternative estimate of the effective number of parameters.
    """
    chi2_samples = np.asarray(chi2_samples, dtype=float)
    weights = np.asarray(weights, dtype=float)
    dbar = np.average(chi2_samples, weights=weights)
    var = np.average((chi2_samples - dbar) ** 2, weights=weights)
    pd = dbar - chi2_at_mean
    return {"DIC": dbar + pd, "Dbar": dbar, "pD": pd, "pV": var / 2}


def posterior_density(samples, weights, at, low, high):
    """Posterior density (normalised to unit area) of one parameter at `at`,
    from weighted samples, with getdist's kernel density estimate."""
    import logging
    from getdist import MCSamples, chains

    chains.print_load_details = False
    logging.getLogger().setLevel(logging.ERROR)
    s = MCSamples(samples=np.asarray(samples, dtype=float)[:, None],
                  weights=np.asarray(weights, dtype=float), names=["p"],
                  ranges={"p": [low, high]}, settings={"ignore_rows": 0})
    density = s.get1DDensity("p")
    density.normalize("integral")      # getdist scales to a peak of 1 by default
    return float(density.Prob(at))


def savage_dickey_lnB(samples, weights, at, prior_low, prior_high):
    """ln B (simple over extended) for nested models with a flat prior on the
    extra parameter: ln[ posterior density at the nested value / prior density ]."""
    p = posterior_density(samples, weights, at, prior_low, prior_high)
    return float(np.log(p * (prior_high - prior_low)))


def lnB_narrower_prior(lnB, fraction_inside, width, new_width):
    """ln B (simple over extended) for a narrower flat prior on the extra
    parameter, from ln B under the wider one. The new posterior is the old one
    cut to the narrower range: its density at the nested value rises by
    1 / fraction_inside (posterior mass inside the new range), and the prior
    density by width / new_width. Exact for nested models with flat priors."""
    return float(lnB - np.log(fraction_inside) + np.log(new_width / width))


def lnB_from_evidences(lnZ_simple, lnZ_extended, err_simple=0.0, err_extended=0.0):
    """ln B (simple over extended) and its error, from two evidences."""
    return lnZ_simple - lnZ_extended, float(np.hypot(err_simple, err_extended))


def suspiciousness(shared, separate):
    """Suspiciousness (Handley & Lemos 2019; Lemos et al. 2019, arXiv:1910.07820):
    the Bayes ratio with its prior-volume part removed, so it does not depend on
    how wide the priors are.

    `shared` is the dic() output of the fit with fewer degrees of freedom: the
    simple model, or one set of parameters for datasets A and B together.
    `separate` is a list of dic() outputs of the fits with more freedom: the
    extended model, or A and B each fitted alone. From posterior averages,
        ln S = -(Dbar_shared - sum Dbar_separate) / 2,
        d    = sum pV_separate - pV_shared   (Bayesian model dimensionality),
    and d - 2 ln S follows a chi2 with d degrees of freedom when the shared fit
    is right. For Gaussian posteriors d - 2 ln S equals the delta chi2 of the
    best fits, so for nested models this is the delta chi2 test with d measured
    instead of counted. p: probability that the shared fit is right and noise
    alone gave a value this large.
    """
    log_s = -(shared["Dbar"] - sum(s["Dbar"] for s in separate)) / 2
    d = sum(s["pV"] for s in separate) - shared["pV"]
    statistic = d - 2 * log_s
    p = float(chi2_dist.sf(statistic, d)) if d > 0 else float("nan")
    return {"log_S": float(log_s), "d": float(d), "statistic": float(statistic), "p": p}


def compare(simple, extended, n):
    """All chi2-based differences (simple - extended) from two models' summaries.

    Each summary is a dict with: chi2_min, k (number of sampled parameters),
    and optionally dic (the output of dic()).
    """
    out = {
        "delta_chi2": simple["chi2_min"] - extended["chi2_min"],
        "delta_aic": aic(simple["chi2_min"], simple["k"]) - aic(extended["chi2_min"], extended["k"]),
        "delta_bic": (bic(simple["chi2_min"], simple["k"], n)
                      - bic(extended["chi2_min"], extended["k"], n)),
    }
    if "dic" in simple and "dic" in extended:
        out["delta_dic"] = simple["dic"]["DIC"] - extended["dic"]["DIC"]
    return out
