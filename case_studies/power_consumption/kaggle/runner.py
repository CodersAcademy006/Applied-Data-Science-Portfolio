"""Kaggle script kernel (private, CPU). Clones branch case/power_consumption, downloads the UCI zip, smokes every notebook on small sizes,
then runs all four in full, builds the report and copies everything to /kaggle/working/out.
Every stage has a timeout and the whole run has a deadline, so a stuck stage ends itself and the outputs are still saved."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 90 * 60            # the whole run ends itself after 90 minutes
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "power_consumption"
NOTEBOOKS = ["00_the_meter_and_its_gaps", "01_rhythms_and_odd_days", "02_backtests_and_horizon", "03_sealed_forecast"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}}


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")


def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    if left <= 0:
        say(f"[{name}] skipped, deadline passed"); STATUS["stages"][name] = {"ok": False, "seconds": 0, "note": "deadline"}; return False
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
    if (PROJ / "reports").exists():
        shutil.rmtree(OUT / "reports", ignore_errors=True); shutil.copytree(PROJ / "reports", OUT / "reports")
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))


def execute(nb, env, timeout, out_dir=None):
    """jupytext .py -> .ipynb, then execute it. Smoke runs write the executed copy to out_dir and leave the project alone."""
    cwd = PROJ / "notebooks"
    ok = run(f"jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"{nb}.py", "-o", f"{nb}.ipynb"], 120, cwd=cwd)
    extra = ["--output-dir", out_dir] if out_dir else ["--inplace"]
    return ok and run(f"{'smoke' if out_dir else 'full'} {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", *extra,
                                                                 "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={timeout}", f"{nb}.ipynb"], timeout + 60, cwd=cwd, env=env)


try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/power_consumption", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap"], 600)
    if not run("data full", [sys.executable, "get_data.py"], 900, cwd=PROJ): raise SystemExit("data failed")
    if not run("data sample", [sys.executable, "get_data.py", "--sample"], 600, cwd=PROJ): raise SystemExit("sample data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    run("tests", [sys.executable, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider"], 300, cwd=PROJ, env={"OMP_NUM_THREADS": "2"})
    # 1. smoke: every notebook once on small sizes, output to /tmp (a failure here costs minutes)
    smoke_env = {"POWER_SAMPLE": "1", "OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        if not execute(nb, smoke_env, 280, out_dir="/tmp/smoke_out"):
            raise SystemExit(f"smoke of {nb} failed")
    # 2. full run
    env = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        ok = execute(nb, env, 900)
        collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 600, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)
