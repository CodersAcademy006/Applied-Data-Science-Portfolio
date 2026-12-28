"""Kaggle script kernel (private). Clones branch case/nyc_taxi, downloads the TLC files with curl, SMOKES every notebook on a
20,000-row sample first, then runs the four notebooks in full, builds the report and copies everything to /kaggle/working/out.
Every stage has a timeout; the whole run has a deadline and saves what it has when time is up."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 5 * 3600
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo"); PROJ = REPO / "Case_Studies" / "nyc_taxi"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_duration_tip_fare_models", "03_final_exam_and_interpretation"]
LIMIT = {"00_what_we_have": 900, "01_audit_and_eda": 1800, "02_duration_tip_fare_models": 3000, "03_final_exam_and_interpretation": 3000}
LOG = OUT / "run_log.txt"; STATUS = {"stages": {}}
CPUS = str(os.cpu_count() or 2)

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    if left < 60: say(f"[{name}] skipped, deadline reached"); STATUS["stages"][name] = {"ok": False, "seconds": 0, "note": "deadline"}; return False
    t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=min(timeout, left), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:]); ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS["stages"][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}
    say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time()-t:.0f}s")
    return ok

def collect():
    for sub in ("reports",):
        if (PROJ / sub).exists(): shutil.rmtree(OUT / sub, ignore_errors=True); shutil.copytree(PROJ / sub, OUT / sub)
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("[0-9]*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    if (PROJ / "data" / "meta.json").exists(): shutil.copy(PROJ / "data" / "meta.json", OUT / "meta.json")
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))

def execute(nb, name, limit, env):
    ok = run(f"jupytext {name}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{name}.ipynb"], 120, cwd=PROJ)
    return ok and run(f"execute {name}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                        "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={limit}", f"{name}.ipynb"], limit + 120, cwd=PROJ / "notebooks", env=env)

try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/nyc_taxi", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300): raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "pyshp"], 600)
    base = {"OMP_NUM_THREADS": CPUS, "MPLBACKEND": "Agg", "NYC_JOBS": CPUS}
    # ---- 1. smoke: every notebook on 20,000 real rows (figures go to /tmp/nyc_smoke, never into the repo) ----
    shutil.rmtree("/tmp/nyc_smoke", ignore_errors=True)
    if not run("smoke data", [sys.executable, "get_data.py", "--sample"], 600, cwd=PROJ): raise SystemExit("smoke data failed")
    for nb in NOTEBOOKS:
        if not execute(nb, f"_smoke_{nb}", 600, {**base, "NYC_SAMPLE": "1"}): raise SystemExit(f"smoke failed in {nb}")
    run("smoke report", [sys.executable, "build_report.py", "/tmp/nyc_smoke"], 300, cwd=PROJ)
    for f in (PROJ / "notebooks").glob("_smoke_*.ipynb"): f.unlink()
    # ---- 2. full run ----
    if not run("data", [sys.executable, "get_data.py"], 3000, cwd=PROJ): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    for nb in NOTEBOOKS:
        ok = execute(nb, nb, LIMIT[nb], base); collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)       # keep outputs small: the clone and the raw data are not saved
