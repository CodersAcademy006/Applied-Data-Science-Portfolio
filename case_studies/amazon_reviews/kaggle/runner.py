"""Kaggle script kernel (private). Clones case/amazon_reviews, smokes every notebook on a made-up 20k-row table first,
then runs the four notebooks on the real file, builds the report and copies everything to /kaggle/working/out.
Every stage has a timeout; the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 4 * 3600
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo"); PROJ = REPO / "Case_Studies" / "amazon_reviews"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_models_on_dev", "03_final_exam_and_interpretation"]
LIMIT = {"00_what_we_have": 600, "01_audit_and_eda": 1200, "02_models_on_dev": 2400, "03_final_exam_and_interpretation": 2400}
LOG = OUT / "run_log.txt"; STATUS = {"stages": {}}

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0); t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=min(timeout, left), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:]); ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS["stages"][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}; say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time()-t:.0f}s")
    return ok

def collect():
    if (PROJ / "reports").exists():
        shutil.rmtree(OUT / "reports", ignore_errors=True); shutil.copytree(PROJ / "reports", OUT / "reports")
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))

def nbrun(nb, env, tag=""):
    ok = run(f"jupytext {nb}{tag}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ)
    return ok and run(f"execute {nb}{tag}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                      "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={LIMIT[nb]}", f"notebooks/{nb}.ipynb"], LIMIT[nb] + 120, cwd=PROJ, env=env)

try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/amazon_reviews", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300): raise SystemExit("clone failed")
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm"], 600)
    base = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    # 1. smoke on the made-up table, figures to /tmp/amazon_smoke
    if not run("data sample", [sys.executable, "get_data.py", "--sample"], 300, cwd=PROJ): raise SystemExit("sample failed")
    shutil.rmtree("/tmp/amazon_smoke", ignore_errors=True); shutil.rmtree(PROJ / "data" / "cache", ignore_errors=True)
    for nb in NOTEBOOKS:
        if not nbrun(nb, {**base, "AMAZON_SAMPLE": "1"}, " [smoke]"): raise SystemExit(f"smoke {nb} failed")
    shutil.rmtree(PROJ / "data" / "cache", ignore_errors=True)
    # 2. full run on the real file (mounted dataset)
    if not run("data", [sys.executable, "get_data.py"], 1800, cwd=PROJ): raise SystemExit("data failed")
    for nb in NOTEBOOKS:
        ok = nbrun(nb, base); collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS)); shutil.rmtree(REPO / "Case_Studies" / "amazon_reviews" / "data", ignore_errors=True)
