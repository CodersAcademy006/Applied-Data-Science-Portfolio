#!/bin/sh
# Quick run of every notebook on 1 patient in 10, outputs in a scratch folder. Usage: ./smoke.sh /path/to/scratch
set -e
export SMOKE="$1" MPLBACKEND=Agg OMP_NUM_THREADS=1
cd "$(dirname "$0")/notebooks"
for f in [0-9]*.py; do echo "== $f"; "${PY:-python}" "$f" > "$SMOKE/${f%.py}.log" 2>&1 || { tail -30 "$SMOKE/${f%.py}.log"; exit 1; }; done
echo smoke ok
