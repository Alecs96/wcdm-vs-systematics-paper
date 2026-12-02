"""
All five tools on the real data, for each data choice, side by side.

    python analysis/real_data.py

Data choices, each a pair of runs under runs/<folder>/{lcdm,wcdm}/mcmc/ made
with slurm/mcmc.sbatch + slurm/minimize.sbatch (or the same cobaya-run commands
on the laptop) from yamls/{lcdm,wcdm}<suffix>.yaml (CHOICES below). Pantheon+
with SH0ES is the main analysis; the others drop SH0ES, so the supernovae give
relative distances only, and change the supernova sample.

Each tool value is read as a cut on delta chi2. The false-alarm
probability is P(chi2_1 > delta chi2): how often noise alone reaches this value
when w = -1 (Wilks' theorem, which the 200 null mocks confirmed). With SH0ES it
is also counted directly in the null mocks (results/table.csv). The Bayes
factor's cut on delta chi2 is 2 ln(prior width / (sqrt(2 pi) sigma_w)), so it
moves with sigma_w.

Same conventions as analysis/collect.py: differences LCDM - wCDM (positive:
wCDM preferred), ln B is LCDM over wCDM (positive: LCDM preferred).
"""

import csv
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("COBAYA_NOMPI", "1")

import numpy as np
from scipy.stats import chi2 as chi2_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis import metrics  # noqa: E402
from analysis.collect import BURN_IN, sddr_error  # noqa: E402

TABLE = os.path.join(ROOT, "results", "table.csv")
# data choices also fitted with the multi-start minimiser (tools/fit_real_robust.py)
ROBUST = {"real_noSH0ES": "pantheonplus", "real_union3": "union3", "real_desy5": "desy5",
          "real_desdovekie": "desdovekie"}
CHOICES = {"Pantheon+ with SH0ES": ("real", ""), "Pantheon+": ("real_noSH0ES", "_noSH0ES"),
           "Union3": ("real_union3", "_union3"), "DES-Y5": ("real_desy5", "_desy5"),
           "DES-Dovekie": ("real_desdovekie", "_desdovekie")}


def best_fit(folder):
    """The minimiser's result: the 'chi2' column of chain.minimum.txt (never the
    header of chain.minimum, which includes the priors' normalisation)."""
    with open(os.path.join(folder, "chain.minimum.txt")) as f:
        columns = f.readline().lstrip("#").split()
        return dict(zip(columns, (float(v) for v in f.readline().split())))


def robust_chi2(folder, model):
    """The joint best-fit chi2 from the multi-start minimiser, or None if not run."""
    import json

    from tools.fit_real_robust import SAMPLES

    if folder not in ROBUST:
        return None
    path = os.path.join(ROOT, "runs", SAMPLES[ROBUST[folder]], model, "minimize", "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["chi2_min"]


def model_numbers(folder, yaml_file):
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file
    from getdist import chains, loadMCSamples

    chains.print_load_details = False
    logging.getLogger().setLevel(logging.ERROR)
    info = yaml_load_file(yaml_file)
    info.pop("sampler", None)
    model = get_model(info)
    names = list(model.parameterization.sampled_params())
    samples = loadMCSamples(os.path.join(folder, "chain"), settings={"ignore_rows": BURN_IN})
    mean = {n: samples.mean(n) for n in names}
    bf = best_fit(folder)
    n_bao = len(model.likelihood["bao.desi_dr2"].data)
    n_sn = len(next(l for k, l in model.likelihood.items() if k.startswith("sn.")).mag)
    return {
        "k": len(names),
        "chi2_min": bf["chi2"],
        "best_fit": {n: bf[n] for n in names},
        "dic": metrics.dic(samples.getParams().chi2, samples.weights,
                           -2 * model.logposterior(mean).loglike),
        "samples": samples, "prior": info["params"],
        "n_all": n_bao + n_sn + 1, "n_bao": n_bao,
    }


def tools(folder, suffix):
    simple, extended = (model_numbers(os.path.join(ROOT, "runs", folder, m, "mcmc"),
                                      os.path.join(ROOT, "yamls", f"{m}{suffix}.yaml"))
                        for m in ("lcdm", "wcdm"))
    for numbers, m in ((simple, "lcdm"), (extended, "wcdm")):
        robust = robust_chi2(folder, m)     # deeper than the chains' minimiser by <~ 0.01
        if robust is not None:
            numbers["chi2_min"] = robust
    s, w_prior = extended["samples"], extended["prior"]["w0_fld"]["prior"]
    d = metrics.compare(simple, extended, extended["n_all"])
    sigma_w = s.std("w0_fld")
    return {
        "w": (s.mean("w0_fld"), sigma_w),
        "H0 (LCDM)": (simple["samples"].mean("H0"), simple["samples"].std("H0")),
        "N (all, BAO)": (extended["n_all"], extended["n_bao"]),
        "delta chi2": d["delta_chi2"],
        "delta AIC": d["delta_aic"],
        "delta BIC, N = all": d["delta_bic"],
        "delta BIC, N = BAO": metrics.compare(simple, extended, extended["n_bao"])["delta_bic"],
        "delta DIC": d["delta_dic"],
        "ln B (Savage-Dickey)": (metrics.savage_dickey_lnB(s.getParams().w0_fld, s.weights, -1.0,
                                                           w_prior["min"], w_prior["max"]),
                                 sddr_error(s, w_prior)),
        "ln B cut on delta chi2": 2 * np.log((w_prior["max"] - w_prior["min"]) / (np.sqrt(2 * np.pi) * sigma_w)),
        "BIC cuts (all, BAO)": (np.log(extended["n_all"]), np.log(extended["n_bao"])),
        "false-alarm probability": chi2_dist.sf(d["delta_chi2"], 1),
    }


def null_fraction(delta_chi2):
    with open(TABLE) as f:
        null = [float(r["delta_chi2"]) for r in csv.DictReader(f) if float(r["w_true"]) == -1.0]
    return np.mean(np.array(null) >= delta_chi2), len(null)


def show(v):
    if isinstance(v, tuple):
        return " / ".join(f"{x:.4g}" for x in v)
    return f"{v:.4g}"


def main():
    results = {}
    for title, (folder, suffix) in CHOICES.items():
        if os.path.exists(os.path.join(ROOT, "runs", folder, "wcdm", "mcmc", "chain.minimum.txt")):
            results[title] = tools(folder, suffix)
        else:
            print(f"{title}: runs/{folder} not finished (needs both models' chains and best fits)")
    keys = list(next(iter(results.values())))
    print(f"\n{'':26s}" + "".join(f"{t:>21s}" for t in results))
    for k in keys:
        print(f"{k:26s}" + "".join(f"{show(r[k]):>21s}" for r in results.values()))
    if "Pantheon+ with SH0ES" in results:
        frac, n = null_fraction(results["Pantheon+ with SH0ES"]["delta chi2"])
        print(f"\nPantheon+ with SH0ES: {100 * frac:.0f}% of the {n} null mocks reach this delta chi2")
    print("best-fit chi2 (delta chi2, AIC, BIC): multi-start minimiser for "
          + ", ".join(t for t, (folder, _) in CHOICES.items() if robust_chi2(folder, "wcdm") is not None)
          + "; Cobaya's minimiser from the chains' best point otherwise. w is the posterior mean.")


if __name__ == "__main__":
    main()
