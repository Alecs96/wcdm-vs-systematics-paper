# Reproducing the paper

Every number in `paper/main.tex` and `paper/supplement.tex` comes from a file in
`results/`, written by one script in `analysis/`. The scripts read the fit outputs
under `runs/`; nothing has to be refitted to check a number.

| paper item | script | reads (under `runs/`) | output |
|---|---|---|---|
| Sec. 3, Fig. 1, Table 1: rates and thresholds, with-SH0ES mocks | `analysis/collect.py`, then `rates.py`, `power.py`; `variants.py`, `choices.py` for the counting choices; figure: `analysis/make_figures.py` | `w-0.91` … `w-1.09` (500 mocks) | `table.csv`, `variants.csv`, `rates.txt`, `power.txt`; `paper/figures/rates_vs_w.pdf` |
| Sec. 2 and 3: MCMC, DIC, Savage–Dickey and PolyChord checks | `analysis/tier2.py` | `w-*` subset mocks with chains | `tier2.csv` |
| Sec. 4, Fig. 2, Table 2, Supplement S1: real w against supernova offsets | `analysis/discrimination.py` (`--figure-only` for Fig. 2); offsets chosen with `analysis/systematics.py` (Fisher model) | `nosh-w-1.00`, `nosh-w-0.91`, `nosh-step`, `nosh-step04`, `nosh-linear`, `nosh-z2` (200 mocks each; chains on 10 mocks of four of them), `real_noSH0ES_minimize` | `discrimination.txt`; `paper/figures/discrimination.pdf` |
| Sec. 4: supernova-only best-fit w of the offset mocks | `analysis/sn_only_w.py` | the six `nosh-*` sets | `sn_only_w.txt` |
| Sec. 5, Table 3: the tools on the real data | `analysis/real_data.py` (fits made with `tools/fit_real_robust.py`) | `real`, `real_noSH0ES`, `real_union3`, `real_desy5`, `real_desdovekie`, their `*_minimize`, `real_noBBN` | `real_data.txt` |
| Sec. 5, Fig. 3: dataset tension and the split of Δχ² | `analysis/tension.py`; figure: `analysis/make_figures.py` | `tension/` (each dataset alone, `tools/run_subset.py`), the `real_*` runs | `tension.txt`; `paper/figures/tension_split.pdf` |
| Sec. 5: the other two tension measures | `analysis/tension_metrics.py`; `analysis/tensiometer_check.py` (separate environment with tensiometer and TensorFlow) | `tension/`, `real_*` | `tension_metrics.txt`, `tensiometer_check.txt` |
| Sec. 5: the low residual tension and the error scalings | `analysis/low_q.py`; `analysis/fitcheck.py` (real data against null mocks) | `low_q/`, `real_noSH0ES_minimize`, `tension/` | `low_q.txt`, `fitcheck.txt` |
| Supplement S2: CLiENT | `analysis/tier2.py --variant …`; `tools/compare_client.py` for the real-data minima (wCDM run `20261014_115900_wcdm`, not the latest) | `w-*` CLiENT runs, `real/*/client/` | `tier2_client_*.csv` |
| Sec. 2: why cosmic chronometers are left out | `analysis/cc_forecast.py` | `data/cc/` only (download: `data/cc/SOURCE.md`) | `cc_forecast.txt` |

The mocks themselves (`data.npz` in each mock folder) are made by `mocks/make_mocks.py`
from `mocks/universes.yaml`, with fixed seeds (`BASE_SEED = 20261014`, the true w and the
mock number), so they can be regenerated exactly.

**Run outputs.** `runs/` holds every fit used in the paper: one folder per mock
universe or data choice, as named in the table. It is archived on Zenodo (https://doi.org/10.5281/zenodo.24751895), one `.tar` per
folder; unpack them into `runs/`.

**Versions.** Python packages: `requirements.txt` (exact pins). CLASS v3.4.0, PolyChordLite,
and Cobaya's data packages `bao_data` v2.6 (DESI DR2) and `sn_data` v1.8 (Pantheon+,
Union3, DES-Y5, DES-Dovekie), installed by `setup.sh`.
CLiENT at commit f09273f with `tools/client_options.patch`, also installed by `setup.sh`.
BBN: ω_b = 0.02218 ± 0.00055 (Schöneberg 2024), in the yamls.

## Running the code

1. Python 3.10–3.12 with the packages of `requirements.txt` and TensorFlow 2.19:
   `pip install -r requirements.txt "tensorflow==2.19.0"`.
2. `bash setup.sh` builds CLASS and PolyChord and downloads the likelihood data into
   `COBAYA_PACKAGES_PATH` (set in `env.sh`; module names in `env.sh` are for our cluster and
   need adapting). It also installs CLiENT at the commit we used and applies our patch.
3. `bash check.sh` verifies the build; at the reference point (H0 67.36, ω_b 0.02237,
   ω_cdm 0.12) it expects `bao.desi_dr2 = 31.275` and `sn.pantheonplusshoes = 1495.492`.
4. `python -m pytest tests/` checks the mocks and the statistical tools on exact answers.

The analysis scripts in the table above need only the run outputs in `runs/` (and CLASS
where noted). The fits themselves were run with the job scripts in `slurm/` and
`mocks/queue_nosh.sh` (minimiser fits of the mocks without SH0ES).
