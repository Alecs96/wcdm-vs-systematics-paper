Cosmic-chronometer H(z) data and systematic-covariance inputs, copied unchanged
from https://gitlab.com/mmoresco/CCcovariance (data/, 2026-11-09):

- HzTable_MM_BC03.dat: 15 H(z) points (Moresco et al. 2012, 2015, 2016), BC03 models.
- data_MM20.dat: percentage systematic contributions per redshift (Moresco et al. 2020,
  ApJ 898, 82): IMF, stellar library, SPS model, SPS model without outlier.

Covariance as in that repository's examples/CC_covariance.ipynb:
diag(errHz^2) + IMF + SPS (without outlier), the last two fully correlated.
Used only by analysis/cc_forecast.py.

The two .dat files are not redistributed with the public release (the source repository
states no licence). Download them into this folder with:

    curl -O https://gitlab.com/mmoresco/CCcovariance/-/raw/master/data/HzTable_MM_BC03.dat
    curl -O https://gitlab.com/mmoresco/CCcovariance/-/raw/master/data/data_MM20.dat
