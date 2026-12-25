"""Kaggle script kernel (private). Clones branch case/census_income, downloads the data from UCI with curl,
smokes every notebook first (tiny real sample, all code paths), then runs the four notebooks in full, builds the report
and copies everything to /kaggle/working/out. Every stage has a timeout and the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 3 * 3600           # the whole run ends itself after 3 hours
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "census_income"
NOTEBOOKS = ["00_the_file_and_its_codes", "01_weights_twins_and_who_is_counted", "02_simplicity_ladder_encodings_and_proxies", "03_the_exam_who_it_fails_and_why"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}}

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    if left <= 0:
        say(f"[{name}] skipped, deadline passed"); STATUS["stages"][name] = {"ok": False, "seconds": 0}; return False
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
    for nb in (PROJ / "notebooks").glob("[0-9]*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    if Path("/tmp/census_smoke/reports").exists():
        shutil.rmtree(OUT / "smoke_reports", ignore_errors=True); shutil.copytree("/tmp/census_smoke/reports", OUT / "smoke_reports")
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))

def execute(nb, env, timeout, outdir=None):
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=3000"]
    cmd += ["--output-dir", outdir] if outdir else ["--inplace"]
    return run(f"{'smoke' if outdir else 'execute'} {nb}", cmd + [f"{nb}.ipynb"], timeout, cwd=PROJ / "notebooks", env=env)

try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/census_income", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm"], 600)
    if not run("data", [sys.executable, "get_data.py"], 1800, cwd=PROJ): raise SystemExit("data failed")
    run("data sample", [sys.executable, "get_data.py", "--sample"], 600, cwd=PROJ)
    run("tests", [sys.executable, "-m", "pytest", "-q", "tests"], 900, cwd=PROJ, env={"CENSUS_SAMPLE": "1"})
    for nb in NOTEBOOKS:
        run(f"jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ)
    # smoke first: tiny real sample, every code path, results go to /tmp so the real reports stay clean
    for nb in NOTEBOOKS:
        if not execute(nb, {"CENSUS_SAMPLE": "1", "NJOBS": "2", "MPLBACKEND": "Agg"}, 900, outdir="/tmp/smoke_nb"):
            collect(); raise SystemExit(f"smoke {nb} failed")
    for nb in NOTEBOOKS:
        ok = execute(nb, {"NJOBS": "2", "MPLBACKEND": "Agg"}, 3600)
        collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)    # keep outputs small
