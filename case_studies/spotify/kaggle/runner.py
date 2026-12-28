"""Kaggle script kernel (private). Clones the case/spotify branch, smokes every notebook on a 1-in-8 artist sample first,
then runs the four notebooks in full, builds the report and copies everything to /kaggle/working/out.
Every stage has a timeout and the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 5 * 3600           # the whole run ends itself after 5 hours
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "spotify"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_models_popularity_and_genre", "03_final_exam_and_interpretation"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}}
JOBS = str(os.cpu_count() or 2)


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")


def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=max(1, min(timeout, left)), capture_output=True, text=True)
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
    if (PROJ / "notebooks").exists():
        for nb in (PROJ / "notebooks").glob("[0-9]*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))


def notebook(nb, env, timeout, out_name=None):
    out_name = out_name or f"{nb}.ipynb"
    ok = run(f"jupytext {out_name}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{out_name}"], 120, cwd=PROJ)
    return ok and run(f"execute {out_name}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                              "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={timeout}", out_name],
                      timeout + 120, cwd=PROJ / "notebooks", env=env)


try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/spotify", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm"], 600)
    base = {"OMP_NUM_THREADS": JOBS, "MPLBACKEND": "Agg", "SPOTIFY_JOBS": JOBS}
    # 1. the whole pipeline on a small sample first: a code error costs minutes
    if not run("data sample", [sys.executable, "get_data.py", "--sample"], 900, cwd=PROJ): raise SystemExit("sample data failed")
    for nb in NOTEBOOKS:
        if not notebook(nb, {**base, "SPOTIFY_SAMPLE": "1"}, 900, out_name=f"_smoke_{nb}.ipynb"):
            raise SystemExit(f"smoke of {nb} failed")
    run("smoke report", [sys.executable, "build_report.py", "/tmp/spotify_smoke"], 300, cwd=PROJ)
    for f in (PROJ / "notebooks").glob("_smoke_*.ipynb"): f.unlink()
    # 2. the full run
    if not run("data full", [sys.executable, "get_data.py"], 1800, cwd=PROJ): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    for nb in NOTEBOOKS:
        ok = notebook(nb, base, 3000)
        collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)       # raw data and the clone are not saved
