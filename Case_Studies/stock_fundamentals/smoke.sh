#!/bin/sh
# usage: smoke.sh 00_what_we_have   runs one notebook on a 600-company real sample, outputs to /tmp/sf_smoke. Run 00, 01, 02, 03 in order.
V=/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin
cd "$(dirname "$0")/notebooks" || exit 1
mkdir -p /tmp/sf_smoke
$V/jupytext --to ipynb "$1.py" -o "s_$1.ipynb" >/dev/null
SF_SAMPLE=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg $V/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=adsp --ExecutePreprocessor.timeout=600 --output-dir=/tmp/sf_smoke "s_$1.ipynb" 2>&1 | tail -15
rm -f "s_$1.ipynb"
