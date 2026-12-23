#!/bin/sh
# usage: smoke.sh 00_the_meter_and_its_gaps   (runs a notebook in smoke mode: real series, small sizes, output in /tmp/power_smoke)
V=/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin
cd "$(dirname "$0")/notebooks" || exit 1
mkdir -p /tmp/smoke
$V/jupytext --to ipynb "$1.py" -o "s_$1.ipynb" >/dev/null
POWER_SAMPLE=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg $V/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=adsp --ExecutePreprocessor.timeout=600 --output-dir=/tmp/smoke "s_$1.ipynb" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -v '^\s*$' | tail -${2:-25}
rm -f "s_$1.ipynb"
