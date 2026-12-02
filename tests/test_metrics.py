"""
The analysis code reproduces exact answers.

A straight-line fit with Gaussian noise of known size, y = a + b x. The simple
model has b = 0, the extended one has b free (nested, like LCDM inside wCDM at
w = -1). With flat priors much wider than the posterior, every tool has a
pen-and-paper value:

  chi2_min    linear least squares
  AIC, BIC    from chi2_min, k, n
  DIC         the posterior is exactly Gaussian, so pD = k and DIC = chi2_min + 2k
  evidence    Z = L_max (2 pi)^(k/2) sqrt(det Sigma) / prior volume
  ln B        ln Z_simple - ln Z_extended, which Savage-Dickey must reproduce
  suspiciousness  d - 2 ln S = delta chi2 exactly, with d = 1 extra dimension

Posterior samples are drawn exactly from the Gaussian posterior, so only the
analysis code is under test, not a sampler.
"""

import numpy as np
import pytest

from analysis.metrics import (aic, bic, compare, dic, lnB_from_evidences,
                              lnB_narrower_prior, savage_dickey_lnB, suspiciousness)

SIGMA = 0.5                      # noise per point
PRIOR = {"a": (-10.0, 10.0), "b": (-5.0, 5.0)}


@pytest.fixture(scope="module")
def line():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 40)
    y = 1.0 + 0.6 * x + SIGMA * rng.standard_normal(len(x))   # true slope 0.6
    return x, y


def exact_fit(x, y, with_slope):
    """Least squares: best fit, chi2_min, posterior covariance, ln Z."""
    design = np.column_stack([np.ones_like(x), x] if with_slope else [np.ones_like(x)])
    fisher = design.T @ design / SIGMA ** 2
    cov = np.linalg.inv(fisher)
    best = cov @ design.T @ y / SIGMA ** 2
    chi2_min = float(np.sum((y - design @ best) ** 2) / SIGMA ** 2)
    k = design.shape[1]
    norm = -0.5 * len(x) * np.log(2 * np.pi * SIGMA ** 2)        # Gaussian likelihood constant
    volume = np.prod([hi - lo for lo, hi in list(PRIOR.values())[:k]])
    lnZ = (norm - chi2_min / 2 + 0.5 * k * np.log(2 * np.pi)
           + 0.5 * np.log(np.linalg.det(cov)) - np.log(volume))
    return best, chi2_min, cov, k, lnZ


def chi2_of(x, y, params):
    """chi2 of each row of params: (a,) or (a, b)."""
    a = params[:, 0]
    b = params[:, 1] if params.shape[1] > 1 else np.zeros(len(params))
    model = a[:, None] + b[:, None] * x
    return np.sum((y - model) ** 2, axis=1) / SIGMA ** 2


def test_aic_and_bic_formulas():
    assert aic(100.0, 3) == 106.0
    assert bic(100.0, 3, 1000) == pytest.approx(100.0 + 3 * np.log(1000))


def test_dic_of_a_gaussian_posterior_is_chi2_min_plus_2k(line):
    x, y = line
    best, chi2_min, cov, k, _ = exact_fit(x, y, with_slope=True)
    samples = np.random.default_rng(2).multivariate_normal(best, cov, 200_000)
    result = dic(chi2_of(x, y, samples), np.ones(len(samples)), chi2_of(x, y, best[None])[0])

    assert result["pD"] == pytest.approx(k, abs=0.03)
    assert result["pV"] == pytest.approx(k, abs=0.05)
    assert result["DIC"] == pytest.approx(chi2_min + 2 * k, abs=0.05)


def test_compare_gives_the_exact_differences(line):
    x, y = line
    n = len(x)
    _, c0, _, k0, _ = exact_fit(x, y, with_slope=False)
    _, c1, _, k1, _ = exact_fit(x, y, with_slope=True)
    d = compare({"chi2_min": c0, "k": k0}, {"chi2_min": c1, "k": k1}, n)

    assert d["delta_chi2"] == pytest.approx(c0 - c1)
    assert d["delta_aic"] == pytest.approx(c0 - c1 - 2)
    assert d["delta_bic"] == pytest.approx(c0 - c1 - np.log(n))
    assert d["delta_chi2"] > 0          # the data have a slope: extended fits better


def test_savage_dickey_reproduces_the_exact_bayes_factor(line):
    x, y = line
    best, _, cov, _, lnZ1 = exact_fit(x, y, with_slope=True)
    *_, lnZ0 = exact_fit(x, y, with_slope=False)
    exact_lnB, _ = lnB_from_evidences(lnZ0, lnZ1)

    slope = np.random.default_rng(3).multivariate_normal(best, cov, 400_000)[:, 1]
    lnB = savage_dickey_lnB(slope, np.ones(len(slope)), 0.0, *PRIOR["b"])
    assert lnB == pytest.approx(exact_lnB, abs=0.05)


def test_bayes_factor_depends_on_prior_width_as_lindley_says(line):
    """Doubling the flat prior on the extra parameter adds ln 2 to ln B."""
    x, y = line
    best, _, cov, _, _ = exact_fit(x, y, with_slope=True)
    slope = np.random.default_rng(4).multivariate_normal(best, cov, 400_000)[:, 1]
    lo, hi = PRIOR["b"]
    narrow = savage_dickey_lnB(slope, np.ones(len(slope)), 0.0, lo, hi)
    wide = savage_dickey_lnB(slope, np.ones(len(slope)), 0.0, 2 * lo, 2 * hi)
    assert wide - narrow == pytest.approx(np.log(2), abs=0.02)


def test_narrower_prior_from_the_wide_one_matches_a_direct_savage_dickey(line):
    """A narrower prior that cuts away part of the posterior: rescaling the wide
    ln B gives what Savage-Dickey finds on the cut samples directly."""
    x, y = line
    best, _, cov, _, _ = exact_fit(x, y, with_slope=True)
    slope = np.random.default_rng(5).multivariate_normal(best, cov, 400_000)[:, 1]
    weights = np.ones(len(slope))
    lo, hi = PRIOR["b"]
    new_lo, new_hi = -0.5, 0.6                   # cuts about half the posterior (slope ~0.6)
    inside = (slope > new_lo) & (slope < new_hi)
    assert 0.3 < inside.mean() < 0.7

    wide = savage_dickey_lnB(slope, weights, 0.0, lo, hi)
    direct = savage_dickey_lnB(slope[inside], weights[inside], 0.0, new_lo, new_hi)
    rescaled = lnB_narrower_prior(wide, inside.mean(), hi - lo, new_hi - new_lo)
    assert rescaled == pytest.approx(direct, abs=0.03)


def test_suspiciousness_of_gaussian_posteriors_is_the_delta_chi2_test(line):
    x, y = line
    fits = []
    for with_slope, seed in ((False, 3), (True, 4)):
        best, chi2_min, cov, k, _ = exact_fit(x, y, with_slope)
        samples = np.random.default_rng(seed).multivariate_normal(best, cov, 400_000)
        if not with_slope:
            samples = np.column_stack([samples, np.zeros(len(samples))])
        fits.append((chi2_min, dic(chi2_of(x, y, samples), np.ones(len(samples)),
                                   chi2_of(x, y, best[None] if with_slope else np.array([[best[0], 0.0]]))[0])))
    (chi2_simple, simple), (chi2_extended, extended) = fits
    s = suspiciousness(simple, [extended])

    assert s["d"] == pytest.approx(1, abs=0.05)
    assert s["statistic"] == pytest.approx(chi2_simple - chi2_extended, abs=0.1)
