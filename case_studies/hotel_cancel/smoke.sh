#!/bin/sh
# Smoke run of one notebook on 20,000 real rows, outputs in /tmp. Usage: ./smoke.sh 00_what_we_have
V=/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin
cd "$(dirname "$0")/notebooks" || exit 1
$V/jupytext --to ipynb "$1.py" -o "_smoke_$1.ipynb" >/dev/null 2>&1
HOTEL_SMOKE=1 OMP_NUM_THREADS=1 $V/jupyter nbconvert --to notebook --execute --output "/tmp/_smoke_$1_out.ipynb" --ExecutePreprocessor.kernel_name=adsp --ExecutePreprocessor.timeout=120 "_smoke_$1.ipynb" 2>&1 | grep -v WARNING | tail -8
rm -f "_smoke_$1.ipynb"
