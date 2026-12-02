"""
Check that the installed CLASS + likelihoods give the reference chi2 values.

The references were measured on the laptop with CLASS v3.4.0, and they are
identical to those of the reference setup we started from at the same
point. wCDM at w = -1 must
reproduce LCDM exactly, since the two models are nested.

    python tools/check_chi2.py
"""

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

from cobaya.model import get_model
from cobaya.yaml import yaml_load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POINT = dict(H0=67.36, omega_b=0.02237, omega_cdm=0.12)
REFERENCE = {"bao.desi_dr2": 31.275, "sn.pantheonplusshoes": 1495.492,
             "bbn": 0.119}   # ((0.02237 - 0.02218) / 0.00055)^2
TOLERANCE = 0.01

ok = True
for yaml, extra in [("lcdm.yaml", {}), ("wcdm.yaml", {"w0_fld": -1.0})]:
    info = yaml_load_file(os.path.join(ROOT, "yamls", yaml))
    info.pop("sampler", None)
    model = get_model(info)
    start = time.time()
    loglikes, _ = model.loglikes(dict(POINT, **extra))
    elapsed = time.time() - start
    for name, loglike in zip(model.likelihood, loglikes):
        chi2 = -2 * loglike
        good = abs(chi2 - REFERENCE[name]) < TOLERANCE
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {yaml:10s} {name:22s} "
              f"chi2 = {chi2:9.3f}  (reference {REFERENCE[name]})")
    print(f"     {yaml:10s} one likelihood call: {elapsed * 1000:.0f} ms")

sys.exit(0 if ok else 1)
