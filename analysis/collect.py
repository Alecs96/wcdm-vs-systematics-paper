"""
Collect every finished mock into one table: results/table.csv.

    python analysis/collect.py w-1.00            # one universe
    python analysis/collect.py                   # every universe
    python analysis/collect.py --refresh         # also redo mocks whose wCDM chains
                                                 # were extended (fit_mock.py --extend)

One row per mock, with both models' numbers and every tool, computed with the
tested functions of analysis/metrics.py. A mock is included once both models'
MCMC runs have finished. Rows already in the table are kept, so re-running only
adds new mocks (and fills lnB_sddr_error in rows made before it existed, and the
PolyChord ln B of runs that finished after their row was made). Each
new mock runs CLASS twice (chi2 at the posterior mean, for DIC): about 3
seconds per mock.

Sign conventions as in analysis/metrics.py: differences are LCDM - wCDM
(positive: wCDM preferred); ln B is LCDM over wCDM (positive: LCDM preferred).
"""

import csv
import glob
import json
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
# A single-process script: keep Cobaya from starting MPI, which fails when the
# script is launched directly by srun (the cluster's MPI has no srun support).
os.environ.setdefault("COBAYA_NOMPI", "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis import metrics  # noqa: E402
from mocks.make_mocks import fit_info, mock_path, model_yaml, universe_supernovae  # noqa: E402

TABLE = os.path.join(ROOT, "results", "table.csv")
BURN_IN = 0.3                                   # as in tools/summary.py
MODELS = ("lcdm", "wcdm")                       # simple, extended


def load_json(path):
    with open(path) as f:
        return json.load(f)


def model_numbers(label, mock_id, model):
    """One model's numbers on one mock, from its MCMC run (and PolyChord if run)."""
    from cobaya.model import get_model
    from getdist import chains, loadMCSamples

    chains.print_load_details = False
    logging.getLogger().setLevel(logging.ERROR)
    base = os.path.join(os.path.dirname(mock_path(label, mock_id)), model)
    run = load_json(os.path.join(base, "mcmc", "result.json"))
    names = list(run["best_fit"])

    samples = loadMCSamples(os.path.join(base, "mcmc", "chain"), settings={"ignore_rows": BURN_IN})
    info = fit_info(model_yaml(model, universe_supernovae(label)), mock_path(label, mock_id))
    info.pop("sampler", None)
    mean = {n: samples.mean(n) for n in names}
    chi2_at_mean = -2 * get_model(info).logposterior(mean).loglike

    out = {
        "k": len(names),
        "chi2_min": run["chi2_min"],
        "chi2_chain_best": run["chi2_best_in_chains"],
        "converged": run["converged"],
        "time_mcmc_s": run["time_mcmc_s"],
        "dic": metrics.dic(samples.getParams().chi2, samples.weights, chi2_at_mean),
        "samples": samples,
        "prior": info["params"],
    }
    pc = os.path.join(base, "polychord", "result.json")
    if os.path.exists(pc):
        r = load_json(pc)
        out["lnZ"], out["lnZ_error"] = r["logZ"], r["logZ_error"]
    return out


def sddr_error(samples, w_prior):
    """Error on the Savage-Dickey ln B from the spread between the MCMC chains:
    standard deviation of each chain's own ln B, over sqrt(number of chains).
    Small when w = -1 is in the bulk of the posterior, large in its tail, where
    few samples land (w-0.94 mock 0: chains from -1.01 to +0.01). Infinite if
    a chain has no density at w = -1."""
    i = samples.paramNames.numberOfName("w0_fld")
    per_chain = [metrics.savage_dickey_lnB(c.samples[:, i], c.weights, -1.0, w_prior["min"], w_prior["max"])
                 for c in samples.getSeparateChains()]
    if not np.all(np.isfinite(per_chain)):
        return float("inf")
    return float(np.std(per_chain, ddof=1) / np.sqrt(len(per_chain)))


def add_sddr_error(row):
    """lnB_sddr_error for a row collected before that column existed (chains only, no CLASS)."""
    from cobaya.yaml import yaml_load_file
    from getdist import chains, loadMCSamples

    chains.print_load_details = False
    logging.getLogger().setLevel(logging.ERROR)
    base = os.path.join(os.path.dirname(mock_path(row["label"], int(row["mock"]))), "wcdm", "mcmc", "chain")
    w_prior = yaml_load_file(os.path.join(ROOT, "yamls", "wcdm.yaml"))["params"]["w0_fld"]["prior"]
    row["lnB_sddr_error"] = sddr_error(loadMCSamples(base, settings={"ignore_rows": BURN_IN}), w_prior)


def add_polychord(row):
    """PolyChord ln B for a row made before both PolyChord runs had finished.
    Returns whether it was added (no CLASS, only the two result files)."""
    base = os.path.dirname(mock_path(row["label"], int(row["mock"])))
    paths = [os.path.join(base, m, "polychord", "result.json") for m in MODELS]
    if not all(os.path.exists(p) for p in paths):
        return False
    (simple, extended) = (load_json(p) for p in paths)
    row["lnB_polychord"], row["lnB_polychord_error"] = metrics.lnB_from_evidences(
        simple["logZ"], extended["logZ"], simple["logZ_error"], extended["logZ_error"])
    return True


def extended_chains(label, mock_id):
    """Whether this mock's wCDM chains were extended (fit_mock.py --extend)."""
    path = os.path.join(os.path.dirname(mock_path(label, mock_id)), "wcdm", "mcmc", "result.json")
    return "before_extension" in load_json(path)


def mock_row(label, mock_id):
    """Every tool for one mock, as one flat row."""
    data = np.load(mock_path(label, mock_id))
    truth = dict(zip(data["truth_names"], data["truth_values"]))
    n_all = len(data["bao"]) + len(data["sn"]) + 1
    n_bao = len(data["bao"])
    simple, extended = (model_numbers(label, mock_id, m) for m in MODELS)

    d = metrics.compare(simple, extended, n_all)
    w_prior = extended["prior"]["w0_fld"]["prior"]
    s = extended["samples"]
    row = {
        "label": label, "mock": mock_id, "w_true": float(truth["w0_fld"]),
        "n_all": n_all, "n_bao": n_bao,
        "w_mean": s.mean("w0_fld"), "w_std": s.std("w0_fld"),
        "delta_chi2": d["delta_chi2"],
        "delta_aic": d["delta_aic"],
        "delta_bic_all": d["delta_bic"],
        "delta_bic_bao": metrics.compare(simple, extended, n_bao)["delta_bic"],
        "delta_dic": d["delta_dic"],
        "lnB_sddr": metrics.savage_dickey_lnB(s.getParams().w0_fld, s.weights, -1.0,
                                              w_prior["min"], w_prior["max"]),
        "lnB_sddr_error": sddr_error(s, w_prior),
        "wcdm_chains_extended": extended_chains(label, mock_id),
    }
    for name, m in zip(MODELS, (simple, extended)):
        row.update({
            f"chi2_min_{name}": m["chi2_min"],
            f"chi2_chain_best_{name}": m["chi2_chain_best"],
            f"dic_{name}": m["dic"]["DIC"], f"pD_{name}": m["dic"]["pD"], f"pV_{name}": m["dic"]["pV"],
            f"converged_{name}": m["converged"], f"time_mcmc_s_{name}": m["time_mcmc_s"],
        })
    if "lnZ" in simple and "lnZ" in extended:
        row["lnB_polychord"], row["lnB_polychord_error"] = metrics.lnB_from_evidences(
            simple["lnZ"], extended["lnZ"], simple["lnZ_error"], extended["lnZ_error"])
    return row


def finished_mocks(label):
    """Mock numbers whose MCMC runs have finished for both models."""
    ids = []
    for folder in sorted(glob.glob(os.path.join(ROOT, "runs", label, "mock_*"))):
        if all(os.path.exists(os.path.join(folder, m, "mcmc", "result.json")) for m in MODELS):
            ids.append(int(folder.rsplit("_", 1)[1]))
    return ids


def main(labels, refresh=False):
    rows = []
    if os.path.exists(TABLE):
        with open(TABLE) as f:
            rows = list(csv.DictReader(f))
    have = {(r["label"], int(r["mock"])) for r in rows}

    if refresh:                                 # extended chains: every number again
        redo = [i for i, r in enumerate(rows) if extended_chains(r["label"], int(r["mock"]))]
        for i in redo:
            rows[i] = mock_row(rows[i]["label"], int(rows[i]["mock"]))
        print(f"  {len(redo)} mocks with extended wCDM chains recomputed")

    old = [r for r in rows if not r.get("lnB_sddr_error")]
    for n, r in enumerate(old, 1):
        add_sddr_error(r)
        if n % 50 == 0:
            print(f"  ln B error added to {n} of {len(old)} earlier mocks")

    added = sum(add_polychord(r) for r in rows if not r.get("lnB_polychord"))
    if added:
        print(f"  PolyChord ln B added to {added} earlier mocks")

    new = 0
    for label in labels:
        for mock_id in finished_mocks(label):
            if (label, mock_id) in have:
                continue
            rows.append(mock_row(label, mock_id))
            new += 1
            if new % 20 == 0:
                print(f"  {new} new mocks so far ({label}, mock {mock_id})")

    columns = []
    for r in rows:                              # union of keys, first-seen order
        columns += [k for k in r if k not in columns]
    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    with open(TABLE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{TABLE}: {len(rows)} mocks ({new} new)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--refresh"]
    labels = args or sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "runs", "w*")))
    main(labels, refresh="--refresh" in sys.argv)
