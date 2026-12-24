"""Run the four notebooks in order with a timeout each. Does not stop at the first failure: runs all and lists every failure.
  python run_notebooks.py --smoke [--kernel adsp]   real-data sample (data/sample), output in /tmp/esc50_smoke, nothing written into the repo
  python run_notebooks.py --full  [--kernel python3] [--out DIR]   full data, executed notebooks copied to DIR (default notebooks/)"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NBS = ["00_what_we_have", "01_audit_and_eda", "02_models_on_training_folds", "03_sealed_fold_and_errors"]
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--full", action="store_true")
ap.add_argument("--kernel", default="python3"); ap.add_argument("--out", default=str(HERE / "notebooks")); ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--only", default="")
a = ap.parse_args()
smoke = a.smoke
limit = a.limit or (600 if smoke else 5400)
env = {**os.environ, "MPLBACKEND": "Agg", "ESC_SAMPLE": "1" if smoke else "0"}
if smoke: env.update({"OMP_NUM_THREADS": "1", "ESC_JOBS": "1", "CNN_EPOCHS": "2", "CNN_SECONDS": "60"})
tmp = Path("/tmp/esc50_nb") if smoke else Path(a.out); tmp.mkdir(parents=True, exist_ok=True)
(Path("/tmp/esc50_smoke") if smoke else HERE / "reports").mkdir(parents=True, exist_ok=True)
if smoke: shutil.rmtree("/tmp/esc50_smoke", ignore_errors=True)
status = {}
for nb in NBS:
    if a.only and a.only not in nb: continue
    t = time.time(); src = HERE / "notebooks" / f"{nb}.py"; ipynb = HERE / "notebooks" / f"_run_{nb}.ipynb"
    try:
        subprocess.run([sys.executable, "-m", "jupytext", "--to", "ipynb", str(src), "-o", str(ipynb), "-q"], check=True, timeout=120)
        p = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", f"--ExecutePreprocessor.kernel_name={a.kernel}",
                            f"--ExecutePreprocessor.timeout={limit}", str(ipynb)], cwd=HERE / "notebooks", env=env, capture_output=True, text=True, timeout=limit + 120)
        ok = p.returncode == 0; tail = (p.stderr or "")[-2500:]
    except subprocess.TimeoutExpired:
        ok, tail = False, "TIMEOUT"
    except Exception as e:
        ok, tail = False, repr(e)
    status[nb] = dict(ok=ok, seconds=round(time.time() - t, 1), error=None if ok else tail)
    print(f"[{nb}] {'ok' if ok else 'FAILED'} in {time.time()-t:.0f}s", flush=True)
    if not ok: print(tail, flush=True)
    if ipynb.exists():
        if not smoke and ok: shutil.move(str(ipynb), tmp / f"{nb}.ipynb")
        elif not smoke and not ok: shutil.move(str(ipynb), tmp / f"{nb}_FAILED.ipynb")
        else: ipynb.unlink()
bad = [k for k, v in status.items() if not v["ok"]]
Path("/tmp/esc50_status.json" if smoke else HERE / "reports" / "run_status.json").write_text(json.dumps(status, indent=1))
print("ALL OK" if not bad else f"FAILURES: {bad}")
sys.exit(1 if bad else 0)
