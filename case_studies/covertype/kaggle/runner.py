"""Kaggle script kernel (private, CPU). Clones the case/covertype branch, downloads the UCI file, smoke-tests every notebook on a
20,000-row sample first (all code paths), then runs the four notebooks in full, builds the report and copies everything to
/kaggle/working/out. Every stage has a timeout and the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 4 * 3600           # the whole run ends itself after 4 hours
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "covertype"
NOTEBOOKS = ["00_what_we_have", "01_reading_the_terrain", "02_which_model_validated_how", "03_final_exam_unseen_areas"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}}

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=max(1, min(timeout, left)), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:])
        ok = p.returncode == 0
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
    for nb in (PROJ / "notebooks").glob("[0-9]*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))

try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/covertype", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm", "pyarrow"], 600)
    if not run("data", [sys.executable, "get_data.py"], 900, cwd=PROJ): raise SystemExit("data failed")
    if not run("data sample", [sys.executable, "get_data.py", "--sample"], 300, cwd=PROJ): raise SystemExit("sample failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    nbdir = PROJ / "notebooks"
    # 1. smoke: every notebook on the 20,000-row sample, outputs go to /tmp/covertype_smoke, never into the repo
    senv = {"COVER_SAMPLE": "1", "NJOBS": "2", "OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        ok = run(f"smoke jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"{nb}.py", "-o", f"_s_{nb}.ipynb"], 120, cwd=nbdir)
        ok = ok and run(f"smoke execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.kernel_name=python3",
                                              "--ExecutePreprocessor.timeout=900", "--output-dir=/tmp/covertype_smoke", f"_s_{nb}.ipynb"], 1200, cwd=nbdir, env=senv)
        (nbdir / f"_s_{nb}.ipynb").unlink(missing_ok=True)
        if not ok:
            collect(); raise SystemExit(f"smoke of {nb} failed, full run not started")
    # 2. the full run
    env = {"OMP_NUM_THREADS": "4", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        ok = run(f"jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"{nb}.py", "-o", f"{nb}.ipynb"], 120, cwd=nbdir)
        ok = ok and run(f"execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                         "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=3000", f"{nb}.ipynb"], 3600, cwd=nbdir, env=env)
        collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)       # outputs are kept small: the clone and raw data are not saved
