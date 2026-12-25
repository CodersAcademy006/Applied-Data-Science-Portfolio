"""Kaggle script kernel (private). Clones the case/retailrocket branch, reads the attached Kaggle dataset, runs the four notebooks
top to bottom, builds the report and copies everything to /kaggle/working/out. Every stage has a timeout; the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 5 * 3600           # whole run must end itself after 5 hours
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "retailrocket"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_recommenders_and_validation", "03_final_exam_and_interpretation"]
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
        say(p.stdout[-3000:]); say(p.stderr[-6000:])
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
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/retailrocket", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab"], 600)
    if not run("data", [sys.executable, "get_data.py"], 1800, cwd=PROJ): raise SystemExit("data failed")
    # smoke first: every notebook on a about 150,000-row sample (real categories of those items), results thrown away, so a code bug costs minutes
    if not run("sample", [sys.executable, "get_data.py", "--sample"], 900, cwd=PROJ, env={"RR_SAMPLE_EVERY": "18", "RR_SAMPLE_ROWS": "250000"}): raise SystemExit("sample failed")
    senv = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg", "RR_SAMPLE": "1", "RR_BOOT": "50"}
    bad = []                                                      # smoke every notebook, collect all failures, then stop once
    for nb in NOTEBOOKS:
        # the smoke notebook sits in notebooks/ itself so its working folder (and the import paths) match the full run
        ok = run(f"smoke jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/_smoke_{nb}.ipynb"], 120, cwd=PROJ)
        ok = ok and run(f"smoke execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.kernel_name=python3",
                                                 "--ExecutePreprocessor.timeout=900", "--output-dir", "/tmp/rr_smoke_out", f"_smoke_{nb}.ipynb"], 1000, cwd=PROJ / "notebooks", env=senv)
        if not ok: bad.append(nb)
    for f in (PROJ / "notebooks").glob("_smoke_*.ipynb"): f.unlink()
    if bad: raise SystemExit(f"smoke failed for: {', '.join(bad)} (see the log above for each traceback)")
    shutil.rmtree("/tmp/retailrocket_smoke", ignore_errors=True);     shutil.rmtree(PROJ / "reports", ignore_errors=True)
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    env = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        ok = run(f"jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ)
        ok = ok and run(f"execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                         "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=3000", f"{nb}.ipynb"], 3000, cwd=PROJ / "notebooks", env=env)
        collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    # keep outputs small: raw data and the cloned repo are not saved
    shutil.rmtree(REPO, ignore_errors=True)
