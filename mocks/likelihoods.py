"""
Likelihoods for fitting mock data.

MockDESI, MockPantheonPlusShoes and MockPantheonPlus are Cobaya's own DESI DR2
BAO, Pantheon+SH0ES and Pantheon+ (without SH0ES) likelihoods, unchanged, except that after loading the real data
they replace the measured values with a mock's. Covariances, equations and
everything else stay Cobaya's. BBN is the Gaussian omega_b measurement with its
central value as a setting, so each mock can carry its own.

Without a mock file they are exactly the real-data likelihoods. Fits keep the
original likelihood names (see fit_info in this package), so chi2 columns are
named the same for real and mock runs.
"""

import numpy as np
from cobaya.likelihood import Likelihood
from cobaya.likelihoods.bao.desi_dr2 import desi_dr2
from cobaya.likelihoods.sn.pantheonplus import PantheonPlus
from cobaya.likelihoods.sn.pantheonplusshoes import PantheonPlusShoes

BBN_MEAN = 0.02218       # Schoeneberg 2024, the value DESI uses
BBN_SIGMA = 0.00055


def _load(mock_file, key, expected_length):
    values = np.load(mock_file)[key]
    if values.shape != (expected_length,):
        raise ValueError(f"{mock_file}: '{key}' has shape {values.shape}, "
                         f"expected ({expected_length},)")
    return values


class MockDESI(desi_dr2):
    """DESI DR2 BAO with the measured distances replaced by a mock's."""

    mock_file: str | None = None

    def initialize(self):
        super().initialize()
        if self.mock_file:
            self.data["value"] = _load(self.mock_file, "bao", len(self.data))


class MockPantheonPlusShoes(PantheonPlusShoes):
    """Pantheon+SH0ES with the supernova magnitudes replaced by a mock's."""

    mock_file: str | None = None

    def initialize(self):
        super().initialize()
        if self.mock_file:
            self.mag = _load(self.mock_file, "sn", len(self.mag))


class MockPantheonPlus(PantheonPlus):
    """Pantheon+ without SH0ES (magnitude free) with the magnitudes replaced by a mock's.

    Optional covariance changes, for sensitivity checks only (analysis/low_q.py),
    applied before Cobaya inverts the covariance:
      cov_scale   multiplies the whole covariance (0.94**2: errors 6% smaller)
      step_sigma  adds a step at z = 0.1 of unknown size, Gaussian with this
                  width in mag, as the covariance sigma^2 v v^T (v = 1 above 0.1)
    """

    mock_file: str | None = None
    cov_scale: float = 1.0
    step_sigma: float = 0.0

    def configure(self):
        super().configure()
        cov = self.covs["mag"] * self.cov_scale
        v = (self.zcmb > 0.1).astype(float)
        self.covs["mag"] = cov + self.step_sigma ** 2 * np.outer(v, v)
        np.linalg.cholesky(self.covs["mag"])          # still a valid covariance

    def initialize(self):
        super().initialize()
        if self.mock_file:
            self.mag = _load(self.mock_file, "sn", len(self.mag))


class BBN(Likelihood):
    """Gaussian BBN measurement of omega_b.

    Reads omega_b_bbn, a copy of omega_b defined in the model yaml: if it asked
    for omega_b itself, Cobaya would stop passing omega_b to CLASS.
    """

    mean: float = BBN_MEAN
    sigma: float = BBN_SIGMA
    params = {"omega_b_bbn": None}

    def logp(self, **params_values):
        return -0.5 * ((params_values["omega_b_bbn"] - self.mean) / self.sigma) ** 2
