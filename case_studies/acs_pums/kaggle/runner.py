"""Kaggle script kernel (private). Clones the case/acs_pums branch, downloads the Census file with curl, smokes EVERY notebook on a real
10,000-row sample and collects all failures, then (if the smoke is clean) runs the four notebooks in full, builds the report and copies
everything to /kaggle/working/out. Every stage has a timeout; the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 2 * 3600            # whole run must end itself after 2 hours
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "acs_pums"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_wage_model", "03_final_exam_and_interpretation"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}, "smoke_failures": []}

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=max(min(timeout, left), 1), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:]); ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS["stages"][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}
    say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time()-t:.0f}s")
    return ok

def execute(tag, nb, env):
    """jupytext -> ipynb -> nbconvert --execute, inside notebooks/. Returns True when both steps pass."""
    out = f"{tag}{nb}.ipynb"
    ok = run(f"{tag}jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"{nb}.py", "-o", out], 120, cwd=PROJ / "notebooks")
    return ok and run(f"{tag}execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                              "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=1500", out], 1800, cwd=PROJ / "notebooks", env=env)

def collect():
    if (PROJ / "reports").exists():
        shutil.rmtree(OUT / "reports", ignore_errors=True); shutil.copytree(PROJ / "reports", OUT / "reports", ignore=shutil.ignore_patterns("cache"))
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("[0-9]*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))

try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/acs_pums", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm", "pyarrow", "statsmodels"], 600)
    if not run("data", [sys.executable, "get_data.py"], 900, cwd=PROJ): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    # smoke every notebook on the real 10,000-row sample, collecting ALL failures before deciding
    shutil.rmtree("/tmp/acs_smoke", ignore_errors=True)
    run("tests", [sys.executable, "-m", "pytest", "-q", "tests"], 600, cwd=PROJ)
    smoke_env = {"OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg", "ACS_SAMPLE": "1"}
    for nb in NOTEBOOKS:
        if not execute("_smoke_", nb, smoke_env): STATUS["smoke_failures"].append(nb)
    run("smoke report", [sys.executable, "build_report.py", "/tmp/acs_smoke"], 300, cwd=PROJ)
    for f in (PROJ / "notebooks").glob("_smoke_*.ipynb"): f.unlink()
    if STATUS["smoke_failures"]:
        say("SMOKE FAILURES:", STATUS["smoke_failures"]); raise SystemExit("smoke failed, full run skipped")
    env = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        ok = execute("", nb, env); collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)
