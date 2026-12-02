"""
Agreement checks on a subset of the mocks with SH0ES: CLiENT and PolyChord
against MCMC.

    python analysis/tier2.py            (after analysis/collect.py has the MCMC rows)
    python analysis/tier2.py --variant AD    (a CLiENT variant of mocks/fit_mock.py:
                                              its wCDM runs, with the usual LCDM runs)

CLiENT against MCMC on the same mock, both models: the posterior, chi2_min, DIC,
Savage-Dickey ln B and the time per mock. CLiENT's chi2-based numbers come
twice: raw, and anchored (the emulator's chi2 offset removed with one
true-likelihood call at its own best fit). Then PolyChord's ln B against
Savage-Dickey from the MCMC chain.

MCMC numbers come from results/table.csv. One row per mock goes to
results/tier2.csv, then a summary: the mean and spread of each CLiENT - MCMC
difference, how often a verdict changes, and the two tests of the CLiENT
decision point (at least ~5x faster; errors on delta DIC and ln B much below 1).

The emulator learns the log-POSTERIOR: its flat-prior constant is removed before
any chi2 is formed. Sign conventions as in analysis/metrics.py.
"""

import argparse
import csv
import glob
import json
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("COBAYA_NOMPI", "1")       # single process, as collect.py
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "client"))

from analysis import metrics  # noqa: E402
from mocks.make_mocks import mock_path  # noqa: E402

TABLE = os.path.join(ROOT, "results", "table.csv")
OUT = os.path.join(ROOT, "results", "tier2.csv")
BURN_IN = 0.3                     # as in analysis/collect.py
MODELS = ("lcdm", "wcdm")         # simple, extended
N_DRAWS = 50                      # posterior draws for the emulator's chi2 error
N_DIC = 20000                     # posterior samples for CLiENT's DIC


def load_json(path):
    with open(path) as f:
        return json.load(f)


def mock_dir(label, mock_id):
    return os.path.dirname(mock_path(label, mock_id))


def load_emulator(run_dir):
    """CLiENT's last iteration, the one sample_posterior.py sampled."""
    from likelihood.surrogate import EmulatedLikelihood

    models = os.path.join(run_dir, "trained_models")
    it = max(int(f.split("_it_")[1].split(".")[0]) for f in os.listdir(models) if f.endswith(".keras"))
    return EmulatedLikelihood(
        os.path.join(models, f"trained_model_it_{it}.keras"),
        os.path.join(run_dir, "scalers", f"x_scaler_it_{it}.pkl"),
        os.path.join(run_dir, "scalers", f"y_scaler_it_{it}.pkl"),
    )


def client_numbers(label, mock_id, model, folder="client"):
    """One model's CLiENT numbers on one mock, next to its MCMC posterior."""
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file
    from getdist import chains, loadMCSamples

    chains.print_load_details = False
    logging.getLogger().setLevel(logging.ERROR)
    base = os.path.join(mock_dir(label, mock_id), model)
    result = load_json(os.path.join(base, folder, "result.json"))
    run_dir = os.path.join(ROOT, result["run_dir"])

    # the mock's own likelihood, as CLiENT saw it (fit_mock.py wrote model.yaml)
    cmodel = get_model(yaml_load_file(os.path.join(base, folder, "model.yaml")))
    names = list(cmodel.parameterization.sampled_params())
    log_prior = float(cmodel.prior.logp(np.mean(cmodel.prior.bounds(), axis=1)))  # flat: constant

    bounds = np.array(cmodel.prior.bounds())

    def true_chi2(x):
        """chi2 of the true likelihood; inf outside the prior (where Cobaya skips the
        likelihood and .loglike would read 0, i.e. chi2 = 0)."""
        p = cmodel.logposterior(dict(zip(names, x)))
        return -2 * p.loglike if np.isfinite(p.logpost) else np.inf

    emu = load_emulator(run_dir)

    def emu_chi2(x):
        return -2 * (emu.predict(np.atleast_2d(x)).ravel() - log_prior)

    t1 = np.load(os.path.join(run_dir, "posterior_T1.npy"))
    assert open(os.path.join(run_dir, "posterior_T1.names")).read().split() == names

    # posterior: largest shift of any parameter, in MCMC sigmas, and w itself
    mc = loadMCSamples(os.path.join(base, "mcmc", "chain"), settings={"ignore_rows": BURN_IN})
    shifts = [abs(t1[:, i].mean() - mc.mean(n)) / mc.std(n) for i, n in enumerate(names)]
    out = {
        "time_s": result["time_train_s"] + result["time_sample_s"],
        "converged": result["converged"],
        "iterations": result["iterations"],
        "max_shift_sigma": max(shifts),
        "worst_parameter": names[int(np.argmax(shifts))],
    }

    # emulator chi2 error over posterior draws: the mean is the offset, the
    # spread is what would distort the posterior
    rng = np.random.default_rng(mock_id)
    draws = t1[rng.choice(len(t1), N_DRAWS, replace=False)]
    err = emu_chi2(draws) - np.array([true_chi2(x) for x in draws])
    err = err[np.isfinite(err)]
    out["error_mean"], out["error_spread"] = float(err.mean()), float(err.std())

    # best fit of the emulator, starting from the true best fit (MCMC + minimiser)
    best = load_json(os.path.join(base, "mcmc", "result.json"))["best_fit"]
    x0 = np.array([best[n] for n in names])
    scale = t1.std(axis=0)
    # start with steps of half a posterior width: with SciPy's default first step
    # (~0.00025 sigma here) the float32 network output does not change and the
    # search never left x0 (results/tier2.csv before this fix: anchored = MCMC)
    simplex = np.vstack([np.zeros(len(names)), 0.5 * np.eye(len(names))])

    def objective(u):
        x = x0 + u * scale
        if np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]):
            return np.inf
        return emu_chi2(x)[0]

    res = minimize(objective, np.zeros(len(names)), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 4000, "initial_simplex": simplex})
    # it may end at x0 when x0 is already the emulator's minimum (to float32
    # precision), so check convergence, not movement
    assert res.success, res.message
    x_emu = x0 + res.x * scale
    out["emu_min_shift_sigma"] = float(np.abs(res.x).max())    # emulator minimum vs true best fit
    out["chi2_min_raw"] = float(res.fun)
    out["offset"] = float(res.fun - true_chi2(x_emu))          # the one true-likelihood call
    out["chi2_min_anchored"] = out["chi2_min_raw"] - out["offset"]

    # DIC from the T = 1 samples (unweighted); a constant offset moves Dbar and
    # chi2(mean) alike, so pD keeps and DIC moves by the offset
    sub = t1[rng.choice(len(t1), min(N_DIC, len(t1)), replace=False)]
    d = metrics.dic(emu_chi2(sub), np.ones(len(sub)), emu_chi2(sub.mean(axis=0))[0])
    out["pD"] = d["pD"]
    out["dic_raw"] = d["DIC"]
    out["dic_anchored"] = d["DIC"] - out["offset"]

    if "w0_fld" in names:
        i = names.index("w0_fld")
        prior = cmodel.prior.bounds()[i]
        out["w_mean"], out["w_std"] = float(t1[:, i].mean()), float(t1[:, i].std())
        out["lnB_sddr"] = metrics.savage_dickey_lnB(t1[:, i], np.ones(len(t1)), -1.0, *prior)
    return out


def client_row(label, mock_id, mcmc, extended_folder="client"):
    """CLiENT and MCMC side by side for one mock; mcmc is its table.csv row."""
    simple = client_numbers(label, mock_id, "lcdm")
    extended = client_numbers(label, mock_id, "wcdm", extended_folder)
    f = {k: float(mcmc[k]) for k in ("delta_chi2", "delta_dic", "lnB_sddr", "w_mean", "w_std",
                                     "time_mcmc_s_lcdm", "time_mcmc_s_wcdm")}
    row = {"label": label, "mock": mock_id}
    for kind in ("raw", "anchored"):
        row[f"delta_chi2_client_{kind}"] = simple[f"chi2_min_{kind}"] - extended[f"chi2_min_{kind}"]
        row[f"delta_dic_client_{kind}"] = simple[f"dic_{kind}"] - extended[f"dic_{kind}"]
    row.update({
        "delta_chi2_mcmc": f["delta_chi2"], "delta_dic_mcmc": f["delta_dic"],
        "lnB_sddr_client": extended["lnB_sddr"], "lnB_sddr_mcmc": f["lnB_sddr"],
        "w_shift_sigma": (extended["w_mean"] - f["w_mean"]) / f["w_std"],
        "w_width_ratio": extended["w_std"] / f["w_std"],
        "speedup": (f["time_mcmc_s_lcdm"] + f["time_mcmc_s_wcdm"]) / (simple["time_s"] + extended["time_s"]),
    })
    for name, m in zip(MODELS, (simple, extended)):
        row.update({f"{k}_{name}": v for k, v in m.items()
                    if k in ("offset", "emu_min_shift_sigma", "error_mean", "error_spread", "pD", "max_shift_sigma",
                             "worst_parameter", "converged", "iterations", "time_s")})
    return row


def polychord_row(label, mock_id, mcmc):
    """PolyChord's ln B (simple over extended) against Savage-Dickey."""
    r = [load_json(os.path.join(mock_dir(label, mock_id), m, "polychord", "result.json")) for m in MODELS]
    lnB, err = metrics.lnB_from_evidences(r[0]["logZ"], r[1]["logZ"], r[0]["logZ_error"], r[1]["logZ_error"])
    return {"label": label, "mock": mock_id, "lnB_polychord": lnB, "lnB_polychord_error": err,
            "lnB_sddr_mcmc": float(mcmc["lnB_sddr"])}


def finished(method, extended_folder=None):
    """(label, mock) pairs whose runs of this method have finished for both models
    (for wCDM, in extended_folder if given)."""
    pairs = []
    for folder in sorted(glob.glob(os.path.join(ROOT, "runs", "w*", "mock_*"))):
        if all(os.path.exists(os.path.join(folder, m, f, "result.json"))
               for m, f in zip(MODELS, (method, extended_folder or method))):
            pairs.append((os.path.basename(os.path.dirname(folder)), int(folder.rsplit("_", 1)[1])))
    return pairs


def summary_line(name, values):
    v = np.asarray(values, dtype=float)
    print(f"  {name:42s} mean {v.mean():+7.3f}   spread {v.std():6.3f}   largest |.| {np.abs(v).max():6.3f}")


def report_client(rows, extended_folder="client"):
    print(f"\n=== CLiENT ({extended_folder} for wCDM) against MCMC: {len(rows)} mocks (CLiENT - MCMC)")
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    for kind in ("raw", "anchored"):
        summary_line(f"delta chi2 (= delta AIC, BIC), {kind}", col(f"delta_chi2_client_{kind}") - col("delta_chi2_mcmc"))
        summary_line(f"delta DIC, {kind}", col(f"delta_dic_client_{kind}") - col("delta_dic_mcmc"))
    summary_line("ln B, Savage-Dickey", col("lnB_sddr_client") - col("lnB_sddr_mcmc"))
    summary_line("w mean, in MCMC sigmas", col("w_shift_sigma"))
    for m in MODELS:
        summary_line(f"chi2 offset, {m}", col(f"offset_{m}"))
        summary_line(f"chi2 error spread over the posterior, {m}", col(f"error_spread_{m}"))
    print(f"  largest shift of any parameter: {max(max(r['max_shift_sigma_lcdm'], r['max_shift_sigma_wcdm']) for r in rows):.2f} sigma")
    print(f"  w width, CLiENT / MCMC: mean {col('w_width_ratio').mean():.2f}")
    print(f"  not converged: {sum(str(r[f'converged_{m}']) != 'True' for r in rows for m in MODELS)} of {2 * len(rows)} runs")

    print("\n  verdict changes (mocks where CLiENT and MCMC disagree), raw / anchored")
    rules = [("delta chi2 > 3.84", "delta_chi2", lambda x: x > 3.84),
             ("delta AIC > 0", "delta_chi2", lambda x: x > 2),
             ("delta DIC > 0", "delta_dic", lambda x: x > 0)]
    for name, key, test in rules:
        changes = [int(np.sum(test(col(f"{key}_client_{kind}")) != test(col(f"{key}_mcmc"))))
                   for kind in ("raw", "anchored")]
        print(f"    {name:20s} {changes[0]:3d} / {changes[1]:3d}")
    sd = int(np.sum((col("lnB_sddr_client") < 0) != (col("lnB_sddr_mcmc") < 0)))
    print(f"    {'ln B < 0':20s} {sd:3d}  (no offset to remove)")

    speed = col("speedup")
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    print("\n  decision point: use CLiENT for every mock only if both hold")
    print(f"    speed: MCMC time / CLiENT time, median {np.median(speed):.1f}x, slowest {speed.min():.1f}x"
          f"   (needs >= ~5x)")
    print(f"    accuracy: rms error on delta DIC {rms(col('delta_dic_client_anchored') - col('delta_dic_mcmc')):.2f}"
          f" (anchored), {rms(col('delta_dic_client_raw') - col('delta_dic_mcmc')):.2f} (raw);"
          f" on ln B {rms(col('lnB_sddr_client') - col('lnB_sddr_mcmc')):.2f}   (needs << 1)")


def report_polychord(rows):
    print(f"\n=== PolyChord against Savage-Dickey: {len(rows)} mocks")
    print(f"  {'mock':14s} {'PolyChord':>16s} {'Savage-Dickey':>14s} {'difference / error':>19s}")
    pulls = []
    for r in rows:
        pull = (r["lnB_polychord"] - r["lnB_sddr_mcmc"]) / r["lnB_polychord_error"]
        pulls.append(pull)
        print(f"  {r['label']} {r['mock']:3d}     {r['lnB_polychord']:7.2f} +/- {r['lnB_polychord_error']:.2f}"
              f" {r['lnB_sddr_mcmc']:14.2f} {pull:+19.1f}")
    pulls = np.array(pulls)
    print(f"  mean difference / error {pulls.mean():+.2f}, spread {pulls.std():.2f}"
          f"   (agreement: mean near 0, spread near 1)")


def write(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="CLiENT and PolyChord against MCMC.")
    ap.add_argument("--variant", help="compare this CLiENT variant (wCDM) instead; skips PolyChord")
    a = ap.parse_args()
    folder = f"client_{a.variant}" if a.variant else "client"
    out = OUT.replace(".csv", f"_{folder}.csv") if a.variant else OUT

    with open(TABLE) as f:
        table = {(r["label"], int(r["mock"])): r for r in csv.DictReader(f)}

    rows = [client_row(label, i, table[(label, i)], folder)
            for label, i in finished("client", folder) if (label, i) in table]
    pc = [] if a.variant else [polychord_row(label, i, table[(label, i)])
                               for label, i in finished("polychord") if (label, i) in table]
    if rows:
        write(rows, out)
        report_client(rows, folder)
        print(f"\n  one row per mock in {os.path.relpath(out, ROOT)}")
    if pc:
        report_polychord(pc)
    if not rows and not pc:
        print("no mock has finished CLiENT or PolyChord runs for both models yet")


if __name__ == "__main__":
    main()
