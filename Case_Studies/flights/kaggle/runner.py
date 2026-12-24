"""Kaggle script kernel (private). Clones the case/flights branch, smokes every notebook on a small made-up frame, then builds the
real sample from the attached dataset (usdot/flight-delays), runs the four notebooks top to bottom, builds the report and copies
everything to /kaggle/working/out. Every stage has a timeout; the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 5 * 3600           # the whole run ends itself after 5 hours
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "flights"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_baselines_and_models", "03_final_exam_and_interpretation"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}}


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")


def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    if left <= 0:
        say(f"[{name}] skipped: deadline passed"); STATUS["stages"][name] = {"ok": False, "seconds": 0}; return False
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
    """Copy results to /kaggle/working/out whatever happened."""
    if (PROJ / "reports").exists():
        shutil.rmtree(OUT / "reports", ignore_errors=True); shutil.copytree(PROJ / "reports", OUT / "reports")
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    for f in ("population.json", "junk_codes.parquet"):
        if (PROJ / "data" / f).exists(): shutil.copy(PROJ / "data" / f, OUT / f)
    if (PROJ / "data" / "models" / "config.json").exists(): shutil.copy(PROJ / "data" / "models" / "config.json", OUT / "model_config.json")
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))


try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/flights", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm", "pytest"], 600)
    base_env = {"OMP_NUM_THREADS": "4", "MPLBACKEND": "Agg", "FLIGHTS_JOBS": "4"}
    # 1. smoke: every notebook on a tiny made-up frame (outputs go to /tmp, never into the project)
    smoke = {**base_env, "FLIGHTS_SAMPLE": "1"}
    ok = run("smoke data", [sys.executable, "get_data.py", "--synthetic"], 300, cwd=PROJ, env=smoke)
    ok = ok and run("smoke tests", [sys.executable, "-m", "pytest", "-q", "tests"], 600, cwd=PROJ, env=smoke)
    for nb in NOTEBOOKS:
        ok = ok and run(f"smoke {nb}", [sys.executable, f"{nb}.py"], 900, cwd=PROJ / "notebooks", env=smoke)
    if not ok: raise SystemExit("smoke failed: not starting the full run")
    # 2. full run
    if not run("data", [sys.executable, "get_data.py"], 3 * 3600, cwd=PROJ, env=base_env): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    for nb in NOTEBOOKS:
        ok = run(f"jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ)
        ok = ok and run(f"execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                         "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=5400", f"{nb}.ipynb"], 5700, cwd=PROJ / "notebooks", env=base_env)
        collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)       # keep outputs small: the cloned repo and the sample are not saved
