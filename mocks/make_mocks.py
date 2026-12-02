"""
Make mock data: what DESI, Pantheon+SH0ES (or Pantheon+ without SH0ES) and BBN
would measure in a chosen universe, plus noise drawn from the real covariance
matrices.

    python mocks/make_mocks.py w-1.00 --n 200          # mocks 0..199
    python mocks/make_mocks.py w-0.94 --n 50 --first 0
    python mocks/make_mocks.py sys-step --n 100      # a systematic-error universe

The universe is looked up by its label in mocks/universes.yaml; its
`supernovae` entry says which supernova likelihood the mocks imitate
(pantheonplusshoes if absent; pantheonplus for the nosh-* universes). Each mock goes
to runs/<label>/mock_<id>/data.npz, next to where its fits will be written.
Existing files are never overwritten. A mock's noise comes from a seed built
from its universe and its number, so regenerating it gives an identical file.

The predictions come from Cobaya's own likelihoods, evaluated at the true
parameters, so mocks and fits use the same equations:
  BAO  the likelihood's theory_fun, as in its logp;
  SN   5 log10 of the luminosity distance; for the SH0ES calibrators, their
       Cepheid distance moduli, exactly as the likelihood treats them; plus a
       constant (25 + M) that the likelihood's analytic marginalisation over M
       removes, so its value does not matter. Without SH0ES there are no
       calibrators: 1590 supernovae at z > 0.01;
  BBN  the true omega_b.
"""

import argparse
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mocks.likelihoods import BBN_MEAN, BBN_SIGMA  # noqa: E402

WCDM_YAML = os.path.join(ROOT, "yamls", "wcdm.yaml")
UNIVERSES = os.path.join(ROOT, "mocks", "universes.yaml")
BASE_SEED = 20261014
SN_OFFSET = 25 - 19.25   # 25 + M; removed by the likelihood's marginalisation over M
LIKELIHOODS = ("bao.desi_dr2", "sn.pantheonplusshoes", "bbn")   # the main setup
# supernova likelihoods the mocks can imitate: the model yaml suffix (yamls/
# <model><suffix>.yaml) and the mock wrapper in mocks/likelihoods.py
SUPERNOVAE = {
    "pantheonplusshoes": {"yaml_suffix": "", "wrapper": "MockPantheonPlusShoes"},
    "pantheonplus": {"yaml_suffix": "_noSH0ES", "wrapper": "MockPantheonPlus"},
}

# Systematic-error universes: a mock universe plus an offset in the
# supernova magnitudes, in mag (positive: fainter). Sizes from
# analysis/systematics.py. Their mocks reuse the base universe's noise (same
# seeds), so mock i differs from the base's mock i by the offset alone.
#   step         Hubble-flow supernovae at z > 0.1, against those below: a
#                calibration offset between low- and high-redshift surveys.
#                Negative (high z brighter) pushes w above -1.
#   calibrators  the SH0ES Cepheid-host supernovae. Positive raises the
#                inferred H0, as SH0ES does against DESI; 0.15 mag is the real
#                gap (73.6 against 68.6).
#   z2           eps * z^2 on every (non-calibrator) supernova: a drift whose
#                shape a constant w cannot mimic.
#   linear       eps * z on every (non-calibrator) supernova: an evolution
#                that a constant w mimics more closely.
# Without SH0ES (nosh-*), the offsets are sized so that, in the linear model,
# they bias w by +0.09 like the real Pantheon+ fit (analysis/systematics.py,
# EPS_NOSH). Shapes and sizes were fixed before the mocks were fitted.
SYSTEMATICS = {
    "sys-step": {"universe": "w-1.00", "shape": "step", "eps": -0.04, "z_step": 0.1},
    "sys-sh0es": {"universe": "w-1.00", "shape": "calibrators", "eps": 0.15},
    "nosh-step": {"universe": "nosh-w-1.00", "shape": "step", "eps": None, "z_step": 0.1},
    "nosh-z2": {"universe": "nosh-w-1.00", "shape": "z2", "eps": None},
    "nosh-linear": {"universe": "nosh-w-1.00", "shape": "linear", "eps": None},
    "nosh-step04": {"universe": "nosh-w-1.00", "shape": "step", "eps": None, "z_step": 0.4},
}


def systematic_of(label):
    """The SYSTEMATICS entry of `label` with its size filled in (None if not an offset universe)."""
    s = SYSTEMATICS.get(label)
    if s and s["eps"] is None:
        from analysis.systematics import EPS_NOSH
        s = {**s, "eps": EPS_NOSH[label]}
    return s


# --- fitting a mock --------------------------------------------------------

def model_yaml(model, supernovae="pantheonplusshoes"):
    return os.path.join(ROOT, "yamls", f"{model}{SUPERNOVAE[supernovae]['yaml_suffix']}.yaml")


def fit_info(model_yaml, mock_file=None):
    """Cobaya input for fitting `mock_file` (or the real data, if None) with the
    model in `model_yaml`. Only the likelihood block changes."""
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(model_yaml)
    found = tuple(info["likelihood"])
    supernovae = found[1][3:] if len(found) == 3 else None
    if supernovae not in SUPERNOVAE or found != ("bao.desi_dr2", f"sn.{supernovae}", "bbn"):
        raise ValueError(f"{model_yaml}: expected likelihoods bao.desi_dr2, sn.<one of "
                         f"{list(SUPERNOVAE)}>, bbn; found {found}")
    bbn_mean = float(np.load(mock_file)["bbn"]) if mock_file else BBN_MEAN
    wrap = {"python_path": ROOT}
    info["likelihood"] = {
        "bao.desi_dr2": {"class": "mocks.likelihoods.MockDESI", "mock_file": mock_file, **wrap},
        f"sn.{supernovae}": {"class": f"mocks.likelihoods.{SUPERNOVAE[supernovae]['wrapper']}",
                             "mock_file": mock_file, **wrap},
        "bbn": {"class": "mocks.likelihoods.BBN", "mean": bbn_mean, **wrap},
    }
    return info


# --- making a mock ---------------------------------------------------------

def _universe_entry(label):
    with open(UNIVERSES) as f:
        universes = yaml.safe_load(f)
    if label not in universes:
        raise KeyError(f"no universe '{label}' in {UNIVERSES}: {list(universes)}")
    return universes[label]


def load_universe(label):
    if label in SYSTEMATICS:
        return load_universe(SYSTEMATICS[label]["universe"])
    u = _universe_entry(label)
    return {p: float(u[p]) for p in ("H0", "omega_b", "omega_cdm", "w0_fld")}


def universe_supernovae(label):
    """Which supernova likelihood a universe's mocks imitate."""
    if label in SYSTEMATICS:
        return universe_supernovae(SYSTEMATICS[label]["universe"])
    return _universe_entry(label).get("supernovae", "pantheonplusshoes")


def sn_likelihood(supernovae="pantheonplusshoes"):
    """Cobaya's real supernova likelihood (redshifts, calibrators), inside a model."""
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(model_yaml("wcdm", supernovae))
    info.pop("sampler", None)
    return get_model(info).likelihood[f"sn.{supernovae}"]


def predictions(params, supernovae="pantheonplusshoes"):
    """Noiseless data vectors and covariances in the universe `params`."""
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(model_yaml("wcdm", supernovae))
    info.pop("sampler", None)
    model = get_model(info)
    if not np.isfinite(model.logposterior(params).logpost):
        raise ValueError(f"CLASS cannot compute the universe {params}")

    bao = model.likelihood["bao.desi_dr2"]
    bao_theory = np.array([bao.theory_fun(z, obs)
                           for z, obs in zip(bao.data["z"], bao.data["observable"])]).T[0]

    sn = model.likelihood[f"sn.{supernovae}"]
    d_a = sn.provider.get_angular_diameter_distance(sn.zcmb)
    mu = 5 * np.log10((1 + sn.zhel) * (1 + sn.zcmb) * d_a)
    if hasattr(sn, "is_calibrator"):
        mu[sn.is_calibrator] = sn.ceph_dist[sn.is_calibrator] - 25.0

    return {
        "bao": (bao_theory, np.array(bao.cov)),
        "sn": (mu + SN_OFFSET, np.array(sn.covs["mag"])),
        "bbn": (np.array([params["omega_b"]]), np.array([[BBN_SIGMA ** 2]])),
    }


def sn_shape(systematic, sn):
    """The offset per unit eps, on the supernovae of likelihood `sn`."""
    z = np.asarray(sn.zcmb)
    cal = np.asarray(getattr(sn, "is_calibrator", np.zeros(len(z), bool)), bool)
    if systematic["shape"] == "step":
        return (~cal & (z > systematic["z_step"])).astype(float)
    if systematic["shape"] == "z2":
        return np.where(cal, 0.0, z ** 2)
    if systematic["shape"] == "linear":
        return np.where(cal, 0.0, z)
    return cal.astype(float)


def sn_offset(systematic):
    """The offset a systematic-error universe (from systematic_of) adds to the supernova data vector."""
    sn = sn_likelihood(universe_supernovae(systematic["universe"]))
    return systematic["eps"] * sn_shape(systematic, sn)


def seed_sequence(w, mock_id):
    """Seed for one mock, from its universe (its true w) and its number."""
    return [BASE_SEED, int(round(abs(w) * 1000)), int(mock_id)]


def draw(preds, seed, noiseless=False):
    """One mock: the predictions plus correlated Gaussian noise."""
    rng = np.random.default_rng(seed)
    mock = {}
    for key, (theory, cov) in preds.items():          # fixed order: bao, sn, bbn
        noise = np.linalg.cholesky(cov) @ rng.standard_normal(len(theory))
        mock[key] = theory if noiseless else theory + noise
    mock["bbn"] = float(mock["bbn"][0])
    return mock


def mock_path(label, mock_id):
    return os.path.join(ROOT, "runs", label, f"mock_{mock_id:03d}", "data.npz")


def save(path, mock, params, seed, systematic=None, supernovae="pantheonplusshoes"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    extra = {f"offset_{k}": v for k, v in (systematic or {}).items() if v is not None}
    np.savez(path, bao=mock["bao"], sn=mock["sn"], bbn=mock["bbn"],
             truth_names=list(params), truth_values=list(params.values()),
             seed=np.array(seed), supernovae=supernovae, **extra)


def main():
    ap = argparse.ArgumentParser(description="Make mock data for one universe.")
    ap.add_argument("label", help="universe label in mocks/universes.yaml (e.g. w-1.00) "
                                  "or in SYSTEMATICS (e.g. sys-step)")
    ap.add_argument("--n", type=int, required=True, help="number of mocks")
    ap.add_argument("--first", type=int, default=0, help="number of the first mock")
    a = ap.parse_args()

    params = load_universe(a.label)
    supernovae = universe_supernovae(a.label)
    systematic = systematic_of(a.label)
    preds = None
    made = skipped = 0
    for mock_id in range(a.first, a.first + a.n):
        path = mock_path(a.label, mock_id)
        if os.path.exists(path):
            skipped += 1
            continue
        if preds is None:
            preds = predictions(params, supernovae)
            if systematic:
                theory, cov = preds["sn"]
                preds["sn"] = (theory + sn_offset(systematic), cov)
        seed = seed_sequence(params["w0_fld"], mock_id)
        save(path, draw(preds, seed), params, seed, systematic, supernovae)
        made += 1
    print(f"{a.label}: {made} mocks written, {skipped} already existed")


if __name__ == "__main__":
    main()
