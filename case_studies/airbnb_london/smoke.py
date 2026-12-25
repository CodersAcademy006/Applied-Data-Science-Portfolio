"""Smoke every notebook on the small real-data sample, one at a time, and collect ALL failures before stopping.
  python smoke.py [kernel_name] [notebook prefix ...]     (Mac: kernel adsp; Kaggle runner uses python3)
Needs data/sample/ (python get_data.py --sample). Executed copies and figures go to /tmp/airbnb_smoke, never into the repo."""
import os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
KERNEL = sys.argv[1] if len(sys.argv) > 1 else "python3"
ONLY = sys.argv[2:]
NB = ["00_what_we_have", "01_audit_and_eda", "02_models_on_training_data", "03_sealed_exam_fairness_interpretation"]
OUT = Path("/tmp/airbnb_smoke"); OUT.mkdir(exist_ok=True)
env = {**os.environ, "AIRBNB_SAMPLE": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg", "AIRBNB_BOOT": "30"}
failed = []
for nb in NB:
    if ONLY and not any(nb.startswith(o) for o in ONLY):
        continue
    t = time.time(); tmp = HERE / "notebooks" / f"_tmp_{nb}.ipynb"
    steps = [[sys.executable, "-m", "jupytext", "--to", "ipynb", str(HERE / "notebooks" / f"{nb}.py"), "-o", str(tmp)],
             [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", f"--ExecutePreprocessor.kernel_name={KERNEL}",
              "--ExecutePreprocessor.timeout=900", str(tmp), "--output", str(OUT / f"{nb}.ipynb")]]
    ok = True
    for s in steps:
        p = subprocess.run(s, env=env, capture_output=True, text=True, cwd=HERE / "notebooks")
        if p.returncode:
            ok = False; (OUT / f"{nb}.err").write_text(p.stderr[-6000:]); print(p.stderr[-2500:]); break
    tmp.unlink(missing_ok=True)
    print(f"[smoke] {nb}: {'ok' if ok else 'FAILED'} in {time.time() - t:.0f}s", flush=True)
    if not ok: failed.append(nb)
print("failures:", failed or "none"); sys.exit(1 if failed else 0)
