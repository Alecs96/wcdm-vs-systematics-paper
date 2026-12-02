#!/bin/bash
# Draw the letter's figures into paper/figures/, so that paper/ is self-contained
# (Overleaf sees only this folder). Run from an environment with requirements.txt
# installed and COBAYA_PACKAGES_PATH set (env.sh on the cluster); then commit.
cd "$(dirname "$0")/.." || exit 1
mkdir -p paper/figures
python analysis/make_figures.py 2>&1 | grep -v "fontTools\|INFO" || true
python analysis/discrimination.py --figure-only > /dev/null
echo "figures drawn in paper/figures/"
