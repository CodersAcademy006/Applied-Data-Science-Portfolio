#!/bin/sh
# usage: smoke.sh 00_what_we_have   runs one notebook on a 600-hospital real sample, outputs to /tmp/cms_smoke. Run 00, 01, 02, 03 in order.
V=/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin
cd "$(dirname "$0")/notebooks" || exit 1
mkdir -p /tmp/cms_smoke
$V/jupytext --to ipynb "$1.py" -o "s_$1.ipynb" >/dev/null
CMS_SAMPLE=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg $V/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=adsp --ExecutePreprocessor.timeout=600 --output-dir=/tmp/cms_smoke "s_$1.ipynb" 2>&1 | tail -${2:-12} | cut -c1-400
rm -f "s_$1.ipynb"
