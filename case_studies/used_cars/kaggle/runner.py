"""Kaggle script kernel (private). Clones branch case/used_cars, builds the real-data sample, smokes all four notebooks on it
(tiny run, every code path), then runs them in full, builds the report and copies everything to /kaggle/working/out.
Every stage has a timeout; the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 4 * 3600
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo"); PROJ = REPO / "Case_Studies" / "used_cars"
NOTEBOOKS = ["00_listing_autopsy", "01_junk_hunt", "02_depreciation_and_models", "03_exam_ranges_and_maps"]
LOG, STATUS = OUT / "run_log.txt", {"stages": {}}
SMOKE_DIR = Path("/tmp/usedcars_smoke")

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0); t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=max(1, min(timeout, left)), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:]); ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS["stages"][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}; say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time()-t:.0f}s")
    return ok

def collect():
    if (PROJ / "reports").exists(): shutil.rmtree(OUT / "reports", ignore_errors=True); shutil.copytree(PROJ / "reports", OUT / "reports")
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("[0-9]*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))

def notebook(nb, env, tag):
    ok = run(f"{tag} jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ)
    return ok and run(f"{tag} execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                      "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={600 if tag == 'smoke' else 3000}", f"{nb}.ipynb"],
                      900 if tag == "smoke" else 3600, cwd=PROJ / "notebooks", env=env)

try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/used_cars", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300): raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "pyarrow"], 600)
    if not run("data", [sys.executable, "get_data.py"], 3000, cwd=PROJ): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    run("tests on real sample", [sys.executable, "-m", "pytest", "-q", "tests"], 600, cwd=PROJ, env={"USEDCARS_SAMPLE": "1"})
    base = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg", "NJOBS": "2"}
    # 1. smoke: the 15,000-row REAL sample, outputs in /tmp, every code path
    smoke_failed = [nb for nb in NOTEBOOKS if not notebook(nb, {**base, "USEDCARS_SAMPLE": "1"}, "smoke")]  # run all, so one pass shows every failure
    if smoke_failed: collect(); raise SystemExit(f"smoke failed: {smoke_failed}")
    shutil.copytree(SMOKE_DIR / "reports", OUT / "smoke_reports", dirs_exist_ok=True); shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    for f in (PROJ / "notebooks").glob("[0-9]*.ipynb"): f.unlink()
    # 2. full run
    for nb in NOTEBOOKS:
        ok = notebook(nb, base, "full"); collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS)); shutil.rmtree(REPO, ignore_errors=True)
