#!/bin/sh
# usage: smoke.sh 00_the_inbox   runs one notebook on a ~3,000-row real sample, outputs to /tmp/phish_smoke. Run 00, 01, 02, 03 in order.
V=/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin
cd "$(dirname "$0")/notebooks" || exit 1
mkdir -p /tmp/phish_smoke
$V/jupytext --to ipynb "$1.py" -o "/tmp/phish_smoke/s_$1.ipynb" >/dev/null
cp "/tmp/phish_smoke/s_$1.ipynb" "./s_$1.ipynb"
PHISH_SAMPLE=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg $V/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 --output-dir=/tmp/phish_smoke "s_$1.ipynb" 2>&1 | tail -15
rm -f "s_$1.ipynb"
