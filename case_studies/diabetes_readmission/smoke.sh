#!/bin/sh
# usage: smoke.sh 00_what_we_have   (runs the notebook on a ~20k-row real-data sample, output to /tmp)
V=/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin
cd "$(dirname "$0")/notebooks" || exit 1
mkdir -p /tmp/smoke
$V/jupytext --to ipynb "$1.py" -o "s_$1.ipynb" >/dev/null
SMOKE=1 NJOBS=1 $V/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=adsp --ExecutePreprocessor.timeout=600 --output-dir=/tmp/smoke "s_$1.ipynb" 2>&1 | tail -15
rm -f "s_$1.ipynb"
