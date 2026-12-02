"""
Fit one mock with one method, and record the result.

    mpirun -n 4  python mocks/fit_mock.py w-1.00 0 wcdm mcmc        # then minimiser
    mpirun -n 14 python mocks/fit_mock.py w-1.00 0 wcdm polychord
    mpirun -n 14 python mocks/fit_mock.py w-0.94 0 wcdm polychord --w-prior -1.2 -0.8
                 python mocks/fit_mock.py w-1.00 0 wcdm client      # one GPU
                 python mocks/fit_mock.py w-1.00 0 wcdm client --variant AD
    mpirun -n 4  python mocks/fit_mock.py w-0.94 0 wcdm mcmc --extend
                 python mocks/fit_mock.py sys-step 0 wcdm minimize
                 python mocks/fit_mock.py sys-step 0 lcdm minimize --data sn

Reads runs/<label>/mock_<id>/data.npz (made by make_mocks.py) and writes to
runs/<label>/mock_<id>/<model>/<method>/. Each method ends by writing
result.json there: run time and the numbers the analysis needs. If
result.json exists the run is skipped; an interrupted run resumes.

  mcmc       4 chains, R-1 < 0.01, starting from the real-data proposal
             covariance; then the minimiser from the best point of each chain
             (the minima must agree). result: R-1, the 4 minima,
             chi2_min per likelihood, best fit, the chains' best chi2.
             --extend: resume a finished run's chains until they also agree
             on the 95% limits to 0.05 sigma (instead of 0.2), for mocks whose
             Savage-Dickey ln B sits in the posterior's tail. No
             new minimiser; result.json keeps the first numbers under
             before_extension.
  polychord  nlive 500, num_repeats 5d (the setting that agreed with
             Savage-Dickey on the real data). result: ln Z and its error.
             --w-prior LOW HIGH: wCDM with a narrower flat prior on w, in
             polychord_w<LOW>_<HIGH>/, to check the exact rescaling of ln B
             (analysis/metrics.py, lnB_narrower_prior).
  minimize   the minimiser alone: for the tools that need only a best fit
             (delta chi2, AIC, BIC) on many mocks without chains. Starts:
             MINIMIZE_STARTS random points from the yaml's reference
             distribution, plus seeded starts (seed_points): the truth; for
             wCDM the LCDM best fit at w = -1, so that delta chi2 >= 0; for one
             dataset alone, the joint best fits, and in wCDM the joint best fit
             moved to each of W_PROFILE (the DESI-alone w direction is long
             and flat). The lowest chi2 wins. A missed minimum on one dataset
             alone biases the tension statistic down, a missed joint one up,
             so every start is recorded. --data desi or sn fits one dataset
             alone (to minimize_desi/, minimize_sn/), for the best-fit tension
             statistic chi2_both - chi2_DESI - chi2_SN (analysis/tension.py);
             run the joint fits first. Supernovae alone cannot see omega_b, so
             it is fixed there (tools/run_subset.py), and without SH0ES H0 too
             (it is degenerate with the free magnitude). --omega-b-free keeps
             omega_b free in the supernova-only fit (to minimize_sn_wbfree/),
             to check that fixing it changes nothing. result: chi2_min per
             likelihood, best fit, every start's chi2.
  client     train, then sample at T = 1 with sample_posterior.py, which also
             checks the emulator against the true likelihood (check 7).
             result: run folder, iterations, converged or not, accuracy.
"""

import argparse
import copy
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mocks.likelihoods import BBN_MEAN  # noqa: E402
from mocks.make_mocks import fit_info, mock_path, model_yaml, universe_supernovae  # noqa: E402

POLYCHORD = {"nlive": 500, "num_repeats": "5d", "precision_criterion": 0.001}
# real-data proposal covariances, per supernova likelihood
COVMAT_DIR = {"pantheonplusshoes": "runs/real", "pantheonplus": "runs/tension/pantheonplus"}
EXTEND_CL_STOP = 0.05        # MCMC --extend: chains agree on the 95% limits to this
MINIMIZE_STARTS = 8
W_PROFILE = (-1.5, -1.2, -0.8, -0.6)     # seeded w for wCDM fits of one dataset alone
H0_SN_ALONE = 68.0                       # fixed in supernova-only fits without SH0ES
DATASETS = {"desi": ("bao.desi_dr2", "bbn"),
            "sn": ("sn.pantheonplusshoes", "sn.pantheonplus", "sn.union3", "sn.desy5", "sn.desdovekie")}

# CLiENT variants against the empty start found in the CLiENT tests: A starts from
# a box of ref +/- 20 proposal widths instead of 100; C clips training targets
# more than 1000 in chi2 below the best; D keeps the 30 rejected candidates the
# emulator overestimated most. Written into the run's client.yaml.
CLIENT_VARIANTS = {
    "A": {"n_std": 20},
    "AC": {"n_std": 20, "target_floor_dchi2": 1000},
    "AD": {"n_std": 20, "keep_rejected": 30},
    "ACD": {"n_std": 20, "target_floor_dchi2": 1000, "keep_rejected": 30},
}


def is_main():
    from cobaya import mpi
    return mpi.is_main_process()


def write_result(out_dir, result):
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)


def last_rminus1(out_dir):
    with open(os.path.join(out_dir, "chain.progress")) as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]
    return float(rows[-1][3]), float(rows[-1][4])


def run_mcmc(info, model, out_dir, supernovae):
    from cobaya.run import run

    info["sampler"]["mcmc"]["covmat"] = os.path.join(ROOT, COVMAT_DIR[supernovae], model, "mcmc", "chain.covmat")
    info["output"] = os.path.join(out_dir, "chain")
    info["resume"] = True
    start = time.time()
    run(info)
    t_mcmc = time.time() - start

    info["sampler"] = {"minimize": None}       # starts from each chain's best point
    info.pop("resume")
    start = time.time()
    _, sampler = run(info)
    t_min = time.time() - start
    if not is_main():
        return

    products = sampler.products()
    best = products["minimum"]
    minima = [value for value, _ in products["full_set_of_mins"].values()]
    chains = np.concatenate([np.loadtxt(f)
                             for f in sorted(glob.glob(os.path.join(out_dir, "chain.[0-9].txt")))])
    header = open(os.path.join(out_dir, "chain.1.txt")).readline().lstrip("#").split()
    r, r_cl = last_rminus1(out_dir)
    columns = list(best.data.columns)
    sampled = list(sampler.model.parameterization.sampled_params())
    write_result(out_dir, {
        "method": "mcmc",
        "time_mcmc_s": round(t_mcmc, 1),
        "time_minimize_s": round(t_min, 1),
        "rminus1": r,
        "rminus1_limits": r_cl,
        "converged": bool(r < 0.01 and r_cl < 0.2),
        # minima are -log(posterior): their spread x2 is a spread in chi2
        "minima_spread_chi2": round(2 * (max(minima) - min(minima)), 4),
        "chi2_min": float(best["chi2"]),
        "chi2_min_by_likelihood": {c[6:]: float(best[c]) for c in columns
                                   if c.startswith("chi2__") and c not in ("chi2__BAO", "chi2__SN")},
        "chi2_best_in_chains": float(chains[:, header.index("chi2")].min()),
        "best_fit": {p: float(best[p]) for p in sampled},
    })


def seed_points(model, dataset, mock_dir, truth):
    """Seeded starting points for the minimiser: {name: {param: value}}."""
    def best_fit(m):
        path = os.path.join(mock_dir, m, "minimize", "result.json")
        if not os.path.exists(path):
            sys.exit(f"{path} missing: run the joint fits before the one-dataset fits")
        with open(path) as f:
            return json.load(f)["best_fit"]

    seeds = {"truth": dict(truth)}
    if model == "wcdm" and dataset is None:
        seeds["lcdm best, w = -1"] = {**best_fit("lcdm"), "w0_fld": -1.0}
    if dataset is not None:
        joint = best_fit(model)
        seeds["joint best"] = joint
        if model == "wcdm":
            seeds["joint lcdm best, w = -1"] = {**best_fit("lcdm"), "w0_fld": -1.0}
            for w in W_PROFILE:
                seeds[f"joint best, w = {w:g}"] = {**joint, "w0_fld": w}
    return seeds


def run_minimize(info, out_dir, seeds, seed):
    """Best of random and seeded starts; every start's chi2 is recorded."""
    from cobaya.run import run

    from cobaya.log import LoggedError

    start = time.time()
    runs, failed, sampled = {}, [], None
    # one Cobaya run per start, so that a rare failed run loses one start only
    jobs = {f"random {i}": {"best_of": 1, "seed": 100 * seed + i} for i in range(MINIMIZE_STARTS)}
    jobs.update({name: {"best_of": 1} for name in seeds})
    for name, settings in jobs.items():
        one = {**copy.deepcopy(info), "sampler": {"minimize": settings}}
        if name in seeds:
            for p, v in one["params"].items():
                if isinstance(v, dict) and "prior" in v:
                    v["ref"] = float(seeds[name][p])
        try:
            _, sampler = run(one)
        except LoggedError as e:               # rare: CLASS fails where the minimiser ended
            failed.append(f"{name}: {str(e)[:200]}")
            continue
        runs[name] = sampler.products()
        sampled = list(sampler.model.parameterization.sampled_params())
    if not runs:
        raise RuntimeError("every minimiser start failed: " + "; ".join(failed))

    starts = {}
    for name, products in runs.items():
        starts[name] = float(products["minimum"]["minuslogpost"])
    best = min((products["minimum"] for products in runs.values()), key=lambda b: float(b["chi2"]))
    lowest = min(starts.values())          # -log(posterior): x2 is chi2 (flat priors)
    columns = list(best.data.columns)
    write_result(out_dir, {
        "method": "minimize",
        "time_minimize_s": round(time.time() - start, 1),
        "minima_spread_chi2": round(2 * (max(starts.values()) - lowest), 4),
        "starts_within_0.05": int(sum(2 * (v - lowest) < 0.05 for v in starts.values())),
        "starts_dchi2": {k: round(2 * (v - lowest), 4) for k, v in starts.items()},
        "starts_failed": failed,
        "chi2_min": float(best["chi2"]),
        "chi2_min_by_likelihood": {c[6:]: float(best[c]) for c in columns
                                   if c.startswith("chi2__") and c not in ("chi2__BAO", "chi2__SN")},
        "best_fit": {p: float(best[p]) for p in sampled},
    })


def keep_only(info, dataset, omega_b_free=False):
    """The fit restricted to one dataset (see 'minimize' above)."""
    info["likelihood"] = {k: v for k, v in info["likelihood"].items() if k in DATASETS[dataset]}
    if dataset == "sn":
        info["params"].pop("omega_b_bbn")          # only the BBN term reads it
        if not omega_b_free:
            info["params"]["omega_b"] = BBN_MEAN
        if "sn.pantheonplusshoes" not in info["likelihood"]:   # without SH0ES H0 is absorbed by M
            info["params"]["H0"] = H0_SN_ALONE


def extend_mcmc(info, model, out_dir):
    """Resume a finished MCMC run with a stricter stop on the limits. Cobaya
    accepts the changed Rminus1_cl_stop on resume and keeps sampling."""
    from cobaya.run import run

    info["sampler"]["mcmc"]["covmat"] = os.path.join(ROOT, "runs", "real", model, "mcmc", "chain.covmat")
    info["sampler"]["mcmc"]["Rminus1_cl_stop"] = EXTEND_CL_STOP
    info["output"] = os.path.join(out_dir, "chain")
    info["resume"] = True
    start = time.time()
    run(info)
    if not is_main():
        return

    with open(os.path.join(out_dir, "result.json")) as f:
        result = json.load(f)
    result["before_extension"] = {k: result[k] for k in ("time_mcmc_s", "rminus1", "rminus1_limits", "converged")}
    r, r_cl = last_rminus1(out_dir)
    result.update({
        "time_mcmc_s": round(result["time_mcmc_s"] + time.time() - start, 1),
        "rminus1": r,
        "rminus1_limits": r_cl,
        "rminus1_limits_stop": EXTEND_CL_STOP,
        "converged": bool(r < 0.01 and r_cl < EXTEND_CL_STOP),
    })
    write_result(out_dir, result)


def run_polychord(info, mock_id, out_dir):
    from cobaya.run import run

    info["sampler"] = {"polychord": {**POLYCHORD, "seed": 1 + int(mock_id)}}
    info["output"] = os.path.join(out_dir, "chain")
    info["resume"] = True
    start = time.time()
    _, sampler = run(info)
    if not is_main():
        return
    products = sampler.products()
    write_result(out_dir, {
        "method": "polychord",
        "settings": POLYCHORD,
        "time_s": round(time.time() - start, 1),
        "logZ": float(products["logZ"]),
        "logZ_error": float(products["logZstd"]),
    })


def run_client(info, model, out_dir, variant=None):
    """CLiENT reads its model from a yaml file, so write one for this mock."""
    import yaml
    from cobaya.yaml import yaml_dump

    model_yaml = os.path.join(out_dir, "model.yaml")
    info.pop("sampler", None)
    with open(model_yaml, "w") as f:
        f.write(yaml_dump(info))
    with open(os.path.join(ROOT, "yamls", f"client_{model}.yaml")) as f:
        config = yaml.safe_load(f)
    config["likelihood"]["param"] = model_yaml
    sample_args = []
    if variant:
        v = CLIENT_VARIANTS[variant]
        config["data"]["initial"]["n_std"] = v["n_std"]
        config["data"]["iterative"]["keep_rejected"] = v.get("keep_rejected", 0)
        config["training"]["target_floor_dchi2"] = v.get("target_floor_dchi2")
        sample_args = ["--n_std", str(v["n_std"])]     # sample where it was trained
    config_file = os.path.join(out_dir, "client.yaml")
    with open(config_file, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    client_dir = os.path.join(ROOT, "client")
    start = time.time()
    train = subprocess.run([sys.executable, "client.py", config_file, "-n", model, "-o", out_dir],
                           cwd=client_dir, capture_output=True, text=True)
    open(os.path.join(out_dir, "train.log"), "w").write(train.stdout + train.stderr)
    train.check_returncode()
    t_train = time.time() - start

    run_dir = sorted(glob.glob(os.path.join(out_dir, f"*_{model}")))[-1]
    start = time.time()
    t1 = subprocess.run([sys.executable, "sample_posterior.py", run_dir, "--yaml", model_yaml, *sample_args],
                        cwd=client_dir, capture_output=True, text=True)
    open(os.path.join(out_dir, "sample_T1.log"), "w").write(t1.stdout + t1.stderr)
    t1.check_returncode()

    accuracy = re.search(r"mean \|delta chi2\| = ([\d.]+)\s+max = ([\d.]+)", t1.stdout)
    iterations = re.findall(r"--- Iteration (\d+)", train.stdout)
    write_result(out_dir, {
        "method": "client",
        "run_dir": os.path.relpath(run_dir, ROOT),
        "time_train_s": round(t_train, 1),
        "time_sample_s": round(time.time() - start, 1),
        "iterations": int(iterations[-1]) + 1 if iterations else None,
        "converged": "Convergence achieved" in train.stdout,
        "accuracy_mean_abs_dchi2": float(accuracy.group(1)) if accuracy else None,
        "accuracy_max_abs_dchi2": float(accuracy.group(2)) if accuracy else None,
    })


def main():
    ap = argparse.ArgumentParser(description="Fit one mock with one method.")
    ap.add_argument("label", help="universe label, e.g. w-1.00")
    ap.add_argument("mock_id", type=int)
    ap.add_argument("model", choices=["lcdm", "wcdm"])
    ap.add_argument("method", choices=["mcmc", "minimize", "polychord", "client"])
    ap.add_argument("--data", choices=list(DATASETS),
                    help="minimize only: fit one dataset alone")
    ap.add_argument("--variant", choices=list(CLIENT_VARIANTS),
                    help="CLiENT only: write to client_<variant>/")
    ap.add_argument("--extend", action="store_true",
                    help="MCMC only: resume a finished run with the stricter stop on the limits")
    ap.add_argument("--w-prior", type=float, nargs=2, metavar=("LOW", "HIGH"),
                    help="PolyChord on wCDM only: flat prior on w in [LOW, HIGH]")
    ap.add_argument("--omega-b-free", action="store_true",
                    help="minimize --data sn only: keep omega_b free (check of the fixed value)")
    a = ap.parse_args()
    if a.variant and a.method != "client":
        sys.exit("--variant is for CLiENT only")
    if a.extend and a.method != "mcmc":
        sys.exit("--extend is for MCMC only")
    if a.w_prior and (a.method, a.model) != ("polychord", "wcdm"):
        sys.exit("--w-prior is for PolyChord on wCDM only")
    if a.data and a.method != "minimize":
        sys.exit("--data is for the minimiser only")
    if a.omega_b_free and a.data != "sn":
        sys.exit("--omega-b-free is for --data sn only")

    data = mock_path(a.label, a.mock_id)
    if not os.path.exists(data):
        sys.exit(f"no mock data at {data}: run mocks/make_mocks.py first")
    folder = (a.method + (f"_{a.variant}" if a.variant else "") + (f"_{a.data}" if a.data else "")
              + ("_wbfree" if a.omega_b_free else ""))
    if a.w_prior:
        folder += f"_w{a.w_prior[0]:g}_{a.w_prior[1]:g}"
    out_dir = os.path.join(os.path.dirname(data), a.model, folder)
    result = os.path.join(out_dir, "result.json")
    info = fit_info(model_yaml(a.model, universe_supernovae(a.label)), data)
    if a.w_prior:
        info["params"]["w0_fld"]["prior"] = {"min": a.w_prior[0], "max": a.w_prior[1]}
    if a.data:
        keep_only(info, a.data, a.omega_b_free)
    if a.extend:
        if not os.path.exists(result):
            sys.exit(f"{out_dir}: no finished run to extend")
        with open(result) as f:
            if "before_extension" in json.load(f):
                print(f"{out_dir}: already extended")
                return
        extend_mcmc(info, a.model, out_dir)
        return
    if os.path.exists(result):
        print(f"{out_dir}: already done")
        return
    os.makedirs(out_dir, exist_ok=True)

    if a.method == "mcmc":
        run_mcmc(info, a.model, out_dir, universe_supernovae(a.label))
    elif a.method == "minimize":
        npz = np.load(data)
        truth = dict(zip(npz["truth_names"], npz["truth_values"]))
        run_minimize(info, out_dir, seed_points(a.model, a.data, os.path.dirname(data), truth),
                     seed=1000 + a.mock_id)
    elif a.method == "polychord":
        run_polychord(info, a.mock_id, out_dir)
    else:
        run_client(info, a.model, out_dir, a.variant)


if __name__ == "__main__":
    main()
