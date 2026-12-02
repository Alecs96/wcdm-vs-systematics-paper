# Can we distinguish a genuine w ≠ −1 from supernova systematics? — code

Code and results for the letter "Can we distinguish a genuine w ≠ −1 from supernova
systematics? A mock-calibrated test of model comparison and dataset tension with DESI DR2"
(DESI DR2 BAO + BBN + Type Ia supernovae, ΛCDM against wCDM, calibrated on mock data).

The run outputs (every mock, chain and minimiser fit used in the paper, about 12 GB) are
archived on Zenodo together with a copy of this code: https://doi.org/10.5281/zenodo.24751895. Unpack them into `runs/`.

**REPRODUCING.md** says which script makes each number, figure and table of the letter and
its supplement, from which run outputs, and the versions of code and data used.

## Layout

    paper/           the letter (main.tex), its supplement and figures
    results/         the paper's numbers, one file per analysis script
    analysis/        the analysis scripts and the statistical tools (metrics.py)
    mocks/           making the mock data (universes.yaml: the true universes) and fitting it
    tools/           helper scripts (real-data fits, single-dataset fits, CLiENT, checks)
                     and client_options.patch, our two options for CLiENT
    yamls/           Cobaya settings for each model and data choice
    slurm/           the job scripts used for the fits
    tests/           automatic checks: python -m pytest tests/
    data/cc/         where to download the cosmic-chronometer data (only for analysis/cc_forecast.py)
    env.sh, setup.sh, check.sh, requirements.txt
                     environment, build and checks; setup.sh installs CLASS, PolyChord,
                     Cobaya's likelihood data and CLiENT at the versions we used

## Licences

- Code (scripts, settings, tests): MIT, see `LICENSE`.
- Results, figures, the letter and the run outputs on Zenodo: CC BY 4.0.
- Third-party data are not included; `data/cc/SOURCE.md` says where to get them.
