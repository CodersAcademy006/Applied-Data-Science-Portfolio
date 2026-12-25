"""Kaggle script kernel (private, CPU, internet on). Clones branch case/airbnb_london, downloads the three Inside Airbnb files with curl
(get_data.py streams them into small tables), SMOKES EVERY notebook on a real-data sample first and collects all failures in one pass,
then runs the four notebooks in full, builds the report and copies everything to /kaggle/working/out.
Every stage has a timeout; the whole run has a deadline and saves outputs when it ends."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 4 * 3600
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
PROJ = REPO / "Case_Studies" / "airbnb_london"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_models_on_training_data", "03_sealed_exam_fairness_interpretation"]
LOG = OUT / "run_log.txt"
STATUS = {"stages": {}, "smoke_failures": []}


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
    say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time() - t:.0f}s")
    return ok


def execute(nb, env, timeout, kernel="python3"):
    ok = run(f"jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ)
    return ok and run(f"execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                       f"--ExecutePreprocessor.kernel_name={kernel}", "--ExecutePreprocessor.timeout=3000", f"{nb}.ipynb"], timeout, cwd=PROJ / "notebooks", env=env)


def collect():
    for sub in ("reports",):
        if (PROJ / sub).exists():
            shutil.rmtree(OUT / sub, ignore_errors=True); shutil.copytree(PROJ / sub, OUT / sub)
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    for f in ("meta.json",):
        if (PROJ / "data" / f).exists(): shutil.copy(PROJ / "data" / f, OUT / f)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))


try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/airbnb_london", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm"], 600)
    # 1. smoke every notebook on a real sample (first rows of each file); collect all failures before deciding
    if run("data sample", [sys.executable, "get_data.py", "--sample"], 900, cwd=PROJ):
        env = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg", "AIRBNB_SAMPLE": "1", "AIRBNB_BOOT": "30"}
        for nb in NOTEBOOKS:
            if not execute(nb, env, 900): STATUS["smoke_failures"].append(nb)
        (OUT / "smoke_reports").mkdir(exist_ok=True)
        shutil.rmtree(OUT / "smoke_reports", ignore_errors=True); shutil.copytree("/tmp/airbnb_smoke", OUT / "smoke_reports") if Path("/tmp/airbnb_smoke").exists() else None
        collect()
    else:
        STATUS["smoke_failures"].append("data sample")
    say("SMOKE FAILURES:", STATUS["smoke_failures"] or "none")
    if STATUS["smoke_failures"]:
        raise SystemExit("smoke failed, full run skipped: " + ", ".join(STATUS["smoke_failures"]))
    # 2. full run
    if not run("data full", [sys.executable, "get_data.py"], 3600, cwd=PROJ): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    env = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        ok = execute(nb, env, 3600); collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time() - T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)
