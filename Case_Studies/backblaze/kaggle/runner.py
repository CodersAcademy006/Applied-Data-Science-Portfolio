"""Kaggle script kernel (private). Clones the case/backblaze branch, downloads the data with curl, runs the four notebooks
top to bottom, builds the report and copies everything to /kaggle/working/out. Every stage has a timeout; the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 7 * 3600           # whole run must end itself after 5 hours
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "backblaze"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_models_on_development_data", "03_final_exam_and_interpretation"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}}

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=min(timeout, left), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:])
        ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS["stages"][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}
    say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time()-t:.0f}s")
    return ok

def collect():
    """Copy results to /kaggle/working/out whatever happened."""
    for sub in ("reports",):
        if (PROJ / sub).exists():
            shutil.rmtree(OUT / sub, ignore_errors=True); shutil.copytree(PROJ / sub, OUT / sub)
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))

try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/backblaze", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm", "lifelines"], 600)
    # smoke first: tiny made-up frame through every notebook (a failure costs minutes, not hours)
    senv = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg", "BACKBLAZE_SAMPLE": "1"}
    if not run("smoke data", [sys.executable, "get_data.py", "--synthetic"], 600, cwd=PROJ, env=senv): raise SystemExit("smoke data failed")
    for nb in NOTEBOOKS:
        t = f"_smoke_{nb}"
        ok = run(f"smoke jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{t}.ipynb"], 120, cwd=PROJ)
        ok = ok and run(f"smoke execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--output", f"/tmp/{t}_out.ipynb",
                                               "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=600", f"{t}.ipynb"], 900, cwd=PROJ / "notebooks", env=senv)
        (PROJ / "notebooks" / f"{t}.ipynb").unlink(missing_ok=True)
        if not ok: raise SystemExit(f"smoke of {nb} failed")
    if not run("smoke report", [sys.executable, "build_report.py", "/tmp/backblaze_smoke"], 300, cwd=PROJ, env=senv): raise SystemExit("smoke report failed")
    if not run("data", [sys.executable, "get_data.py"], 6000, cwd=PROJ, env={"BB_QUARTERS": os.environ.get("BB_QUARTERS", "Q1_2025,Q2_2025")}): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    env = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        ok = run(f"jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ)
        ok = ok and run(f"execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                         "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=3000", f"{nb}.ipynb"], 3600, cwd=PROJ / "notebooks", env=env)
        collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    # keep outputs small: raw data and the cloned repo are not saved
    shutil.rmtree(REPO, ignore_errors=True)
