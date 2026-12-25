#!/bin/sh
# usage: smoke.sh 00_the_file_and_its_codes   (runs one notebook on the 20k-row real sample; executed copy and figures go to /tmp/census_smoke)
V=/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin
cd "$(dirname "$0")/notebooks" || exit 1
mkdir -p /tmp/census_smoke/nb
$V/jupytext --to ipynb "$1.py" -o "_s_$1.ipynb" >/dev/null
CENSUS_SAMPLE=1 NJOBS=1 PATH="$V:$PATH" $V/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=adsp --ExecutePreprocessor.timeout=900 --output-dir=/tmp/census_smoke/nb "_s_$1.ipynb" 2>&1 | tail -15
mv "_s_$1.ipynb" /tmp/census_smoke/nb/input_$1.ipynb
