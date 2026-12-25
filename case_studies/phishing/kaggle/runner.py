"""Kaggle script kernel (private, CPU). Clones branch case/phishing, runs the unit tests, smoke-runs each notebook on a tiny sample
(all code paths), then runs the four notebooks in full, builds the report, and copies everything to /kaggle/working/out.
Every stage has a timeout and the whole run has a deadline, so a stuck stage ends itself and the outputs are still saved."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 90 * 60            # whole run ends itself after 90 minutes (the work itself is a few minutes)
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "phishing"
NOTEBOOKS = ["00_the_inbox", "01_clones_and_leaks", "02_cost_of_being_wrong", "03_exam_and_attacker"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}}
ENV = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")


def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    if left <= 0:
        say(f"[{name}] skipped, deadline reached"); STATUS["stages"][name] = {"ok": False, "seconds": 0}; return False
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **ENV, **(env or {})}, timeout=min(timeout, left), capture_output=True, text=True)
        say(p.stdout[-2500:]); say(p.stderr[-2500:]); ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS["stages"][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}
    say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time()-t:.0f}s")
    return ok


def collect():
    if (PROJ / "reports").exists():
        shutil.rmtree(OUT / "reports", ignore_errors=True); shutil.copytree(PROJ / "reports", OUT / "reports")
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("[0-9]*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    if Path("/tmp/phish_smoke/reports/results.json").exists(): shutil.copy("/tmp/phish_smoke/reports/results.json", OUT / "smoke_results.json")
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))


def execute(src, dst_dir, name, env=None, timeout=1500):
    """jupytext the .py source to an .ipynb inside notebooks/ and execute it there (the notebooks locate the project from their folder)."""
    nbp = PROJ / "notebooks"
    ok = run(f"jupytext {name}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"{src}.py", "-o", f"{name}.ipynb"], 120, cwd=nbp)
    return ok and run(f"execute {name}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--output-dir", str(dst_dir),
                                          "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={timeout}", f"{name}.ipynb"], timeout + 120, cwd=nbp, env=env)


try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/phishing", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm", "pytest"], 600)
    if not run("data", [sys.executable, "get_data.py"], 600, cwd=PROJ): raise SystemExit("data failed")
    if not run("tests", [sys.executable, "-m", "pytest", "-q", "tests"], 600, cwd=PROJ): raise SystemExit("tests failed")
    # 1. smoke: every notebook on ~3,000 rows, outputs under /tmp/phish_smoke, in order (later notebooks read earlier results)
    smoke_dir = Path("/kaggle/working/smoke_nb"); smoke_dir.mkdir(exist_ok=True)
    for nb in NOTEBOOKS:
        if not execute(nb, smoke_dir, f"s_{nb}", env={"PHISH_SAMPLE": "1"}, timeout=600): raise SystemExit(f"smoke {nb} failed")
    run("smoke report", [sys.executable, "build_report.py", "/tmp/phish_smoke"], 300, cwd=PROJ)
    for f in (PROJ / "notebooks").glob("s_*.ipynb"): f.unlink()
    # 2. full run
    for nb in NOTEBOOKS:
        ok = execute(nb, PROJ / "notebooks", nb, timeout=1500)
        collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 600, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)       # keep the output folder small: the clone is not saved
