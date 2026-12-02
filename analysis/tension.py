"""
Tension between DESI (BAO + BBN) and each supernova sample: the suspiciousness
(Handley & Lemos 2019, arXiv:1902.04029; Lemos et al. 2019, arXiv:1910.07820),
in LCDM and in wCDM.

    python analysis/tension.py

Needs, for each model, three fits: DESI alone and the supernovae alone
(runs/tension/<data>/<model>/mcmc/, made with tools/run_subset.py), and both
together (the full runs in runs/<folder>/<model>/mcmc/).

    log S = -(Dbar_both - Dbar_DESI - Dbar_SN) / 2      (Dbar = mean chi2)
    d     = pV_DESI + pV_SN - pV_both                   (pV = var(chi2) / 2)

d counts the directions both datasets measure; d - 2 log S follows a chi2 with
d degrees of freedom when the two agree, giving the probability p of a
disagreement at least this large by chance. A small p means the datasets pull
the shared parameters apart. The "best-fit check" is the same statistic from the
minimisers alone, chi2_both - chi2_DESI - chi2_SN, exact for Gaussian
posteriors; its three minima come from the multi-start minimiser
(tools/fit_real_robust.py) where those fits exist, else from the chains' best
fits. d is noisy (on the mocks, 0.7 to 1.3 where 1 is expected), so p is
also given with d rounded to the number of shared directions.

The second table splits the wCDM preference of the joint fit (delta chi2,
LCDM - wCDM) into three parts that add up exactly: the DESI-supernova
disagreement that w removes (best-fit statistic in LCDM minus in wCDM), and the
preference of each dataset alone.
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("COBAYA_NOMPI", "1")

from scipy.stats import chi2 as chi2_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis import metrics  # noqa: E402
from analysis.collect import BURN_IN  # noqa: E402
from analysis.real_data import best_fit  # noqa: E402

# supernova sample: (subset folder under runs/tension, joint-fit folder under runs)
SAMPLES = {"Pantheon+ with SH0ES": ("pantheonplusshoes", "real"),
           "Pantheon+": ("pantheonplus", "real_noSH0ES"), "Union3": ("union3", "real_union3"),
           "DES-Y5": ("desy5", "real_desy5"), "DES-Dovekie": ("desdovekie", "real_desdovekie")}


def fit(folder):
    """Mean and half-variance of chi2 over the chains, and the best-fit chi2."""
    from getdist import chains, loadMCSamples

    chains.print_load_details = False
    s = loadMCSamples(os.path.join(folder, "chain"), settings={"ignore_rows": BURN_IN})
    stats = metrics.dic(s.getParams().chi2, s.weights, 0.0)   # chi2 at the mean unused
    return {"Dbar": stats["Dbar"], "pV": stats["pV"], "chi2_min": best_fit(folder)["chi2"]}


def robust_minima(subset, model):
    """Best-fit chi2 from the multi-start minimiser (tools/fit_real_robust.py), or None."""
    from tools.fit_real_robust import SAMPLES as ROBUST

    if subset not in ROBUST:
        return None
    paths = {k: os.path.join(ROOT, "runs", ROBUST[subset], model, f, "result.json")
             for k, f in (("both", "minimize"), ("DESI", "minimize_desi"), ("SN", "minimize_sn"))}
    if not all(os.path.exists(p) for p in paths.values()):
        return None
    out = {}
    for k, p in paths.items():
        with open(p) as f:
            out[k] = json.load(f)["chi2_min"]
    return out


def shared_directions(subset, model):
    """Parameters both datasets measure: Omega_m, plus H0 with SH0ES, plus w in wCDM.
    The calibration used for the mocks (analysis/discrimination.py)."""
    return 1 + (subset == "pantheonplusshoes") + (model == "wcdm")


def tension(subset, joint, model):
    desi = fit(os.path.join(ROOT, "runs", "tension", "bao_bbn", model, "mcmc"))
    sn = fit(os.path.join(ROOT, "runs", "tension", subset, model, "mcmc"))
    both = fit(os.path.join(ROOT, "runs", joint, model, "mcmc"))
    robust = robust_minima(subset, model)      # replaces the chains' best fits when present
    if robust:
        desi, sn, both = ({**d, "chi2_min": robust[k]} for d, k in ((desi, "DESI"), (sn, "SN"), (both, "both")))
    s = metrics.suspiciousness(both, [desi, sn])
    best = both["chi2_min"] - desi["chi2_min"] - sn["chi2_min"]
    s["best-fit check"] = best
    s["p (best fit)"] = float(chi2_dist.sf(best, s["d"])) if s["d"] > 0 else float("nan")
    s["d fixed"] = shared_directions(subset, model)
    s["p (best fit, d fixed)"] = float(chi2_dist.sf(best, s["d fixed"]))
    s["p, d rounded"] = float(chi2_dist.sf(s["statistic"], max(1, round(s["d"]))))
    s["chi2_min"] = {"both": both["chi2_min"], "DESI": desi["chi2_min"], "SN": sn["chi2_min"]}
    return s


def split(lcdm, wcdm):
    gain = {k: lcdm["chi2_min"][k] - wcdm["chi2_min"][k] for k in ("both", "DESI", "SN")}
    return {"delta chi2 (joint)": gain["both"],
            "disagreement removed": lcdm["best-fit check"] - wcdm["best-fit check"],
            "DESI alone": gain["DESI"], "SN alone": gain["SN"]}


def table(title, rows):
    keys = list(next(iter(rows.values())))
    print(f"\n{title}\n{'':22s}" + "".join(f"{k:>22s}" for k in keys))
    for name, r in rows.items():
        print(f"{name:22s}" + "".join(f"{r[k]:22.4g}" for k in keys))


def main():
    keys = ["log_S", "d", "statistic", "p", "p, d rounded", "best-fit check", "p (best fit)", "d fixed",
            "p (best fit, d fixed)"]
    done = {t: v for t, v in SAMPLES.items()
            if all(os.path.exists(os.path.join(ROOT, "runs", "tension", v[0], m, "mcmc",
                                               "chain.minimum.txt")) for m in ("lcdm", "wcdm"))}
    for t in set(SAMPLES) - set(done):
        print(f"{t}: subset fits not finished")
    r = {m: {t: tension(sub, joint, m) for t, (sub, joint) in done.items()} for m in ("lcdm", "wcdm")}
    for m in ("lcdm", "wcdm"):
        table(f"DESI (BAO + BBN) against each supernova sample, {m.upper()}",
              {t: {k: v[k] for k in keys} for t, v in r[m].items()})
    table("Where the wCDM preference comes from (delta chi2, LCDM - wCDM)",
          {t: split(r["lcdm"][t], r["wcdm"][t]) for t in done})


if __name__ == "__main__":
    main()
