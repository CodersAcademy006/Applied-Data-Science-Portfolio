"""Kaggle script kernel (private, CPU). Clones the case/stackoverflow_survey branch, SMOKES EVERY notebook on a real-data sample first
(collecting every failure in one pass, never stopping at the first), and only if all four pass runs the full study.
Every stage has a timeout; the whole run has a deadline. Outputs go to /kaggle/working/out."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 3 * 3600
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo"); PROJ = REPO / "Case_Studies" / "stackoverflow_survey"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_models_on_dev_data", "03_final_exam_and_interpretation"]
LOG = OUT / "run_log.txt"; STATUS = {"smoke": {}, "full": {}, "stages": {}}


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")


def run(name, cmd, timeout, cwd=None, env=None, bucket="stages"):
    left = DEADLINE - (time.time() - T0); t = time.time()
    if left <= 0:
        say(f"[{name}] skipped: deadline passed"); STATUS[bucket][name] = {"ok": False, "seconds": 0}; return False
    say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=min(timeout, left), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:]); ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS[bucket][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}; say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time() - t:.0f}s")
    return ok


def notebook(nb, env, timeout, bucket):
    ok = run(f"jupytext {nb}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{nb}.py", "-o", f"notebooks/{nb}.ipynb"], 120, cwd=PROJ, bucket=bucket)
    return ok and run(f"execute {nb}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                         "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={timeout}", f"{nb}.ipynb"], timeout + 120, cwd=PROJ / "notebooks", env=env, bucket=bucket)


def collect():
    if (PROJ / "reports").exists(): shutil.rmtree(OUT / "reports", ignore_errors=True); shutil.copytree(PROJ / "reports", OUT / "reports")
    (OUT / "notebooks").mkdir(exist_ok=True)
    for nb in (PROJ / "notebooks").glob("*.ipynb"): shutil.copy(nb, OUT / "notebooks" / nb.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))


try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/stackoverflow_survey", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300): raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "statsmodels", "lightgbm", "seaborn"], 600)
    base = {"OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    # 1. smoke every notebook on a real-data sample; collect ALL failures before deciding
    if not run("data sample", [sys.executable, "get_data.py", "--sample"], 900, cwd=PROJ): raise SystemExit("sample download failed")
    run("tests", [sys.executable, "-m", "pytest", "-q", "tests", "-x"], 900, cwd=PROJ, env={"SO_SAMPLE": "1"})
    smoke_ok = [notebook(nb, {**base, "SO_SAMPLE": "1"}, 900, "smoke") for nb in NOTEBOOKS]      # a list, not all(): every notebook runs
    STATUS["smoke_all_ok"] = all(smoke_ok)
    if not all(smoke_ok): raise SystemExit("smoke failed: see run_log.txt for every failing notebook")
    # 2. full run
    if not run("data full", [sys.executable, "get_data.py"], 1800, cwd=PROJ): raise SystemExit("full data failed")
    for nb in NOTEBOOKS:
        if not notebook(nb, base, 3000, "full"): collect(); raise SystemExit(f"{nb} failed")
        collect()
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time() - T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO, ignore_errors=True)
