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
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/backblaze", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm", "lifelines"], 600)
    # 1. download the real files once (the full data stage reuses them)
    qs = os.environ.get("BB_QUARTERS", "Q1_2025,Q2_2025")
    if not run("download", [sys.executable, "get_data.py", "--download-only"], 3000, env={"BB_QUARTERS": qs}, cwd=PROJ): raise SystemExit("download failed")
    # 2. smoke first on REAL data: every 8th daily file of the real zips, every notebook, all failures collected before stopping
    senv = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg", "BACKBLAZE_SAMPLE": "1", "BB_QUARTERS": qs}
    if not run("smoke data", [sys.executable, "get_data.py", "--real-sample"], 1500, cwd=PROJ, env=senv): raise SystemExit("smoke data failed")
    bad = []
    for nb in NOTEBOOKS:
        t = f"_smoke_{nb}"
        ok = run(f"smoke jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{t}.ipynb"], 120, cwd=PROJ)
        ok = ok and run(f"smoke execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--output", f"/tmp/{t}_out.ipynb",
                                               "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=900", f"{t}.ipynb"], 1000, cwd=PROJ / "notebooks", env=senv)
        (PROJ / "notebooks" / f"{t}.ipynb").unlink(missing_ok=True)
        if not ok: bad.append(nb)
    if not run("smoke report", [sys.executable, "build_report.py", "/tmp/backblaze_smoke"], 300, cwd=PROJ, env=senv): bad.append("build_report")
    if bad: raise SystemExit(f"smoke failed for: {', '.join(bad)} (read the traceback of each above)")
    # 3. the full run
    if not run("data", [sys.executable, "get_data.py"], 6000, cwd=PROJ, env={"BB_QUARTERS": qs}): raise SystemExit("data failed")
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
