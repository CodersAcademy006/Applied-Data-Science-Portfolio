#!/bin/sh
# usage: smoke.sh [notebook names]   runs notebooks in order on a 20,000-row real-data sample (output goes to /tmp/covertype_smoke)
V=/Users/srijanupadhyay/Desktop/Project/ads-portfolio/.venv/bin
cd "$(dirname "$0")/notebooks" || exit 1
NBS=${*:-"00_what_we_have 01_reading_the_terrain 02_which_model_validated_how 03_final_exam_unseen_areas"}
for nb in $NBS; do
  $V/jupytext --to ipynb "$nb.py" -o "_s_$nb.ipynb" >/dev/null
  s=$(date +%s)
  COVER_SAMPLE=1 NJOBS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg $V/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=adsp --ExecutePreprocessor.timeout=900 --output-dir=/tmp/covertype_smoke "_s_$nb.ipynb" 2>&1 | tail -12
  rm -f "_s_$nb.ipynb"
  echo "$nb: $(( $(date +%s) - s ))s"
done
