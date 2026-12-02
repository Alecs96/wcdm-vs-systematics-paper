"""
Checks of the mock machinery.

    python -m pytest tests/            (COBAYA_PACKAGES_PATH must be set: source env.sh)

1. A "mock" holding the real data gives exactly the real chi2.
2. A noiseless mock gives chi2 = 0 at its true universe, and the minimiser,
   started away from it, finds it.
3. Over many noisy mocks, chi2 at the true universe averages the number of data
   points (minus 1 for SN: the marginalised magnitude absorbs one), with the
   right spread.
4. A mock regenerated from its seed is identical.
"""

import numpy as np
import pytest
from cobaya.model import get_model

from mocks.likelihoods import BBN_MEAN
from mocks.make_mocks import (LIKELIHOODS, ROOT, draw, fit_info, load_universe, model_yaml,
                              predictions, save, seed_sequence)

LCDM = f"{ROOT}/yamls/lcdm.yaml"
WCDM = f"{ROOT}/yamls/wcdm.yaml"

# chi2 of the real data at this point, from Cobaya's own likelihoods (check_chi2.py)
REFERENCE_POINT = dict(H0=67.36, omega_b=0.02237, omega_cdm=0.12)
REFERENCE_CHI2 = {"bao.desi_dr2": 31.275, "sn.pantheonplusshoes": 1495.492, "bbn": 0.119}


def chi2_by_likelihood(model, point):
    loglikes, _ = model.loglikes(point)
    return dict(zip(model.likelihood, -2 * np.asarray(loglikes)))


def model_for(model_yaml, mock_file):
    info = fit_info(model_yaml, mock_file)
    info.pop("sampler", None)
    return get_model(info)


@pytest.fixture(scope="module")
def null_truth():
    return load_universe("w-1.00")


@pytest.fixture(scope="module")
def null_predictions(null_truth):
    return predictions(null_truth)


def test_real_data_as_a_mock_gives_the_real_chi2(tmp_path):
    real = get_model({**fit_info(LCDM), "sampler": None})
    bao = real.likelihood["bao.desi_dr2"].data["value"].values
    sn = real.likelihood["sn.pantheonplusshoes"].mag
    path = tmp_path / "real.npz"
    np.savez(path, bao=bao, sn=sn, bbn=BBN_MEAN)

    chi2 = chi2_by_likelihood(model_for(LCDM, str(path)), REFERENCE_POINT)
    for name in LIKELIHOODS:
        assert chi2[name] == pytest.approx(REFERENCE_CHI2[name], abs=1e-3), name


@pytest.mark.parametrize("label", ["w-1.00", "w-0.91"])
def test_noiseless_mock_has_zero_chi2_at_its_truth(tmp_path, label):
    truth = load_universe(label)
    path = tmp_path / "noiseless.npz"
    save(path, draw(predictions(truth), seed=[0], noiseless=True), truth, [0])

    chi2 = chi2_by_likelihood(model_for(WCDM, str(path)), truth)
    for name in LIKELIHOODS:
        assert chi2[name] == pytest.approx(0, abs=1e-6), name


@pytest.mark.parametrize("label", ["nosh-w-1.00", "nosh-w-0.91"])
def test_noiseless_mock_without_sh0es_has_zero_chi2_at_its_truth(tmp_path, label):
    """Pantheon+ without SH0ES: 1590 supernovae, magnitude marginalised."""
    truth = load_universe(label)
    path = tmp_path / "noiseless.npz"
    save(path, draw(predictions(truth, "pantheonplus"), seed=[0], noiseless=True), truth, [0],
         supernovae="pantheonplus")

    chi2 = chi2_by_likelihood(model_for(model_yaml("wcdm", "pantheonplus"), str(path)), truth)
    assert len(np.load(path)["sn"]) == 1590
    for name in ("bao.desi_dr2", "sn.pantheonplus", "bbn"):
        assert chi2[name] == pytest.approx(0, abs=1e-6), name


def test_minimiser_finds_the_truth_of_a_noiseless_mock(tmp_path):
    """Starts from the yaml's reference point (w ~ -1, H0 ~ 70), truth is w = -0.94."""
    from cobaya.run import run

    truth = load_universe("w-0.94")
    path = tmp_path / "noiseless.npz"
    save(path, draw(predictions(truth), seed=[0], noiseless=True), truth, [0])
    info = fit_info(WCDM, str(path))
    info["sampler"] = {"minimize": {"best_of": 2, "seed": 3}}
    _, sampler = run(info)
    best = sampler.products()["minimum"]

    assert best["chi2"] < 0.01
    sigma = {"H0": 0.84, "omega_b": 0.0005, "omega_cdm": 0.006, "w0_fld": 0.031}  # real-data wCDM
    for p, s in sigma.items():
        assert abs(best[p] - truth[p]) < 0.05 * s, (p, best[p], truth[p])


def test_noise_has_the_right_size(null_truth, null_predictions):
    """chi2 at the truth follows a chi2 distribution with the right dof."""
    model = model_for(WCDM, None)
    model.logposterior(null_truth)              # theory at the truth, computed once
    bao = model.likelihood["bao.desi_dr2"]
    sn = model.likelihood["sn.pantheonplusshoes"]
    n_mocks = 400

    chi2 = {"bao": [], "sn": [], "bbn": []}
    for i in range(n_mocks):
        mock = draw(null_predictions, seed=seed_sequence(-1.0, 10_000 + i))
        bao.data["value"] = mock["bao"]
        sn.mag = mock["sn"]
        chi2["bao"].append(-2 * bao.logp())
        chi2["sn"].append(-2 * sn.logp())
        chi2["bbn"].append(((mock["bbn"] - null_truth["omega_b"]) / 0.00055) ** 2)

    dof = {"bao": len(bao.data), "sn": len(sn.mag) - 1, "bbn": 1}
    for key, values in chi2.items():
        values = np.array(values)
        sigma_of_mean = np.sqrt(2 * dof[key] / n_mocks)
        assert abs(values.mean() - dof[key]) < 4 * sigma_of_mean, (key, values.mean(), dof[key])
        assert 0.7 < values.var() / (2 * dof[key]) < 1.3, (key, values.var(), 2 * dof[key])


def test_mock_is_reproducible_from_its_seed(null_predictions):
    seed = seed_sequence(-1.0, 37)
    first, again = draw(null_predictions, seed), draw(null_predictions, seed)
    other = draw(null_predictions, seed_sequence(-1.0, 38))
    for key in ("bao", "sn", "bbn"):
        assert np.array_equal(first[key], again[key]), key
        assert not np.array_equal(first[key], other[key]), key
