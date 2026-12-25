"""Kaggle script kernel (private, CPU). Clones the case/criteo_uplift branch, smokes all four notebooks on 30,000 synthetic rows
first, then downloads the real data (297 MB csv.gz from Hugging Face, streamed, fixed ~1.5M-row sample), runs the four notebooks
top to bottom, builds the report and copies everything to /kaggle/working/out. Every stage has a timeout; the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 4 * 3600           # the whole run ends itself after 4 hours
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo"); PROJ = REPO / "Case_Studies" / "criteo_uplift"
NOTEBOOKS = ["00_what_we_have", "01_experiment_audit_and_effects", "02_uplift_models_and_validation", "03_final_exam_and_decisions"]
FULL_LIMIT = {"00_what_we_have": 900, "01_experiment_audit_and_effects": 1800, "02_uplift_models_and_validation": 5400, "03_final_exam_and_decisions": 6000}
LOG = OUT / "run_log.txt"; STATUS = {"stages": {}}


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")


def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0); t = time.time()
    if left <= 0:
        say(f"[{name}] skipped: deadline reached"); STATUS["stages"][name] = {"ok": False, "seconds": 0}; return False
    say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=min(timeout, left), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:]); ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS["stages"][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}; say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time() - t:.0f}s")
    return ok


def execute(nb, tag, limit, env):
    ok = run(f"jupytext {nb} ({tag})", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ)
    return ok and run(f"execute {nb} ({tag})", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                      "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={limit}", f"notebooks/{nb}.ipynb"], limit + 120, cwd=PROJ, env=env)


def collect():
    """Copy results to /kaggle/working/out whatever happened."""
    if (PROJ / "reports").exists():
        shutil.rmtree(OUT / "reports", ignore_errors=True); shutil.copytree(PROJ / "reports", OUT / "reports")
    (OUT / "notebooks").mkdir(exist_ok=True)
    if (PROJ / "notebooks").exists():
        for nb in (PROJ / "notebooks").glob("*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    for f in ("exam_opened.txt",):
        if (PROJ / f).exists(): shutil.copy(PROJ / f, OUT / f)
    if (PROJ / "data" / "full_counts.json").exists(): shutil.copy(PROJ / "data" / "full_counts.json", OUT / "full_counts.json")
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))


try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/criteo_uplift", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300):
        raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "lightgbm"], 900)
    # 1. smoke: every notebook on 30,000 synthetic rows (writes to /tmp/criteo_smoke, never to the repo)
    smoke_env = {"CRITEO_SAMPLE": "1", "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2"}
    shutil.rmtree("/tmp/criteo_smoke", ignore_errors=True)
    if not run("synthetic data", [sys.executable, "get_data.py", "--synthetic"], 300, cwd=PROJ): raise SystemExit("synthetic data failed")
    for nb in NOTEBOOKS:
        if not execute(nb, "smoke", 900, smoke_env): raise SystemExit(f"smoke of {nb} failed: the full run is not started")
    shutil.copytree("/tmp/criteo_smoke/reports", OUT / "smoke_reports", dirs_exist_ok=True)
    for nb in (PROJ / "notebooks").glob("*.ipynb"): nb.unlink()   # smoke notebooks hold smoke outputs
    # 2. real data and the full run
    if not run("data", [sys.executable, "get_data.py"], 3600, cwd=PROJ): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    env = {"OMP_NUM_THREADS": "4", "MPLBACKEND": "Agg"}
    for nb in NOTEBOOKS:
        ok = execute(nb, "full", FULL_LIMIT[nb], env); collect()
        if not ok: raise SystemExit(f"{nb} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time() - T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)   # raw data and the clone are not saved
