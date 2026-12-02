"""
Numbers for two analysis choices that need the chains:
results/variants.csv, one row per mock of results/table.csv.

    python analysis/variants.py              # on the cluster: sbatch slurm/variants.sbatch

Chain length. DIC (both models) and Savage-Dickey ln B (wCDM) from the first
10, 25, 50 and 100% of each chain, as if the run had stopped there; burn-in is
the first 30% of that piece, as in collect.py, so the 100% column reproduces the
table. Fractions are of the chains as they are now: for the mocks whose wCDM
chains were extended (fit_mock.py --extend), 100% includes the extension.

Prior width on w. The posterior mass of w inside each narrower prior range
(full chains), from which analysis/choices.py rescales ln B exactly
(metrics.lnB_narrower_prior).

Each mock runs CLASS once per model and chain fraction (chi2 at the posterior
mean, for DIC): about 15 s per mock. Rows already written are skipped, so an
interrupted job resumes.
"""

import csv
import glob
import json
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("COBAYA_NOMPI", "1")      # single process, as in collect.py

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis import metrics  # noqa: E402
from mocks.make_mocks import fit_info, mock_path, model_yaml, universe_supernovae  # noqa: E402

TABLE = os.path.join(ROOT, "results", "table.csv")
OUT = os.path.join(ROOT, "results", "variants.csv")
BURN_IN = 0.3
FRACTIONS = (10, 25, 50, 100)                   # percent of each chain
NARROW_PRIORS = {"w1.5": (-1.5, -0.5), "w1.2": (-1.2, -0.8)}
MODELS = ("lcdm", "wcdm")


def read_chains(folder):
    """Each chain of an MCMC run as (column names, rows), burn-in included."""
    files = sorted(glob.glob(os.path.join(folder, "chain.[0-9].txt")))
    names = open(files[0]).readline().lstrip("#").split()
    return names, [np.atleast_2d(np.loadtxt(f)) for f in files]


def first_part(names, chains, percent):
    """Weights, chi2 and every column, pooled over the chains, keeping the first
    `percent` of each chain and dropping the first 30% of that piece."""
    kept = []
    for c in chains:
        piece = c[:int(round(len(c) * percent / 100))]
        kept.append(piece[int(len(piece) * BURN_IN):])
    rows = np.concatenate(kept)
    return rows[:, names.index("weight")], rows[:, names.index("chi2")], rows


def model_numbers(label, mock_id, model):
    """DIC (and for wCDM ln B and the narrow-prior fractions) at each chain length."""
    from cobaya.model import get_model

    folder = os.path.join(os.path.dirname(mock_path(label, mock_id)), model, "mcmc")
    with open(os.path.join(folder, "result.json")) as f:
        sampled = list(json.load(f)["best_fit"])
    names, chains = read_chains(folder)
    info = fit_info(model_yaml(model, universe_supernovae(label)), mock_path(label, mock_id))
    info.pop("sampler", None)
    cobaya_model = get_model(info)

    out = {}
    for p in FRACTIONS:
        weights, chi2, rows = first_part(names, chains, p)
        mean = {n: np.average(rows[:, names.index(n)], weights=weights) for n in sampled}
        chi2_at_mean = -2 * cobaya_model.logposterior(mean).loglike
        out[f"dic_{model}_{p}"] = metrics.dic(chi2, weights, chi2_at_mean)["DIC"]
        if model == "wcdm":
            w = rows[:, names.index("w0_fld")]
            prior = info["params"]["w0_fld"]["prior"]
            out[f"lnB_sddr_{p}"] = metrics.savage_dickey_lnB(w, weights, -1.0, prior["min"], prior["max"])
            if p == 100:
                for name, (low, high) in NARROW_PRIORS.items():
                    inside = (w > low) & (w < high)
                    out[f"frac_inside_{name}"] = weights[inside].sum() / weights.sum()
    return out


def main():
    logging.getLogger().setLevel(logging.ERROR)
    with open(TABLE) as f:
        mocks = [(r["label"], int(r["mock"])) for r in csv.DictReader(f)]
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {(r["label"], int(r["mock"])) for r in csv.DictReader(f)}

    columns = (["label", "mock"]
               + [f"dic_{m}_{p}" for m in MODELS for p in FRACTIONS]
               + [f"delta_dic_{p}" for p in FRACTIONS]
               + [f"lnB_sddr_{p}" for p in FRACTIONS]
               + [f"frac_inside_{n}" for n in NARROW_PRIORS])
    todo = [m for m in mocks if m not in done]
    print(f"{len(done)} mocks already in {OUT}; {len(todo)} to do")
    new_file = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            writer.writeheader()
        for n, (label, mock_id) in enumerate(todo, 1):
            row = {"label": label, "mock": mock_id}
            for model in MODELS:
                row.update(model_numbers(label, mock_id, model))
            for p in FRACTIONS:
                row[f"delta_dic_{p}"] = row[f"dic_lcdm_{p}"] - row[f"dic_wcdm_{p}"]
            writer.writerow(row)
            f.flush()                           # a killed job keeps every finished row
            if n % 20 == 0:
                print(f"  {n} of {len(todo)} ({label}, mock {mock_id})", flush=True)
    print(f"{OUT}: done")


if __name__ == "__main__":
    sys.exit(main())
