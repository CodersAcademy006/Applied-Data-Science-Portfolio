"""Kaggle script kernel (private, CPU). Clones the case/paysim branch, smokes every notebook on a small synthetic frame first
(a code failure then costs minutes), builds the real data files from the attached dataset ealaxi/paysim1, runs the four notebooks
top to bottom, builds the report and copies everything to /kaggle/working/out. Every stage has a timeout; the whole run has a deadline."""
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

T0, DEADLINE = time.time(), 4 * 3600
OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo"); PROJ = REPO / "Case_Studies" / "paysim"
NOTEBOOKS = ["00_what_we_have", "01_audit_and_eda", "02_models_on_dev_period", "03_sealed_exam_and_interpretation"]
LOG, STATUS = OUT / "run_log.txt", {"stages": {}}
ENV = {"OMP_NUM_THREADS": "2", "N_JOBS": "2", "MPLBACKEND": "Agg"}

def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a") as f: f.write(s + "\n")

def run(name, cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0); t = time.time(); say(f"[{name}] start (timeout {min(timeout, left):.0f}s)")
    try:
        p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **ENV, **(env or {})}, timeout=min(timeout, left), capture_output=True, text=True)
        say(p.stdout[-3000:]); say(p.stderr[-3000:]); ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        say(f"[{name}] TIMEOUT"); ok = False
    STATUS["stages"][name] = {"ok": ok, "seconds": round(time.time() - t, 1)}; say(f"[{name}] {'ok' if ok else 'FAILED'} in {time.time()-t:.0f}s")
    return ok

def nb(name, tmp_out=None, env=None, timeout=3000):
    """jupytext -> ipynb, then execute. tmp_out set: smoke (output in a scratch dir, repo copy untouched)."""
    ok = run(f"jupytext {name}", [sys.executable, "-m", "jupytext", "--to", "ipynb", f"notebooks/{name}.py", "-o", f"notebooks/{name}.ipynb"], 120, cwd=PROJ)
    tgt = ["--output-dir", tmp_out] if tmp_out else ["--inplace"]
    return ok and run(f"{'smoke' if tmp_out else 'execute'} {name}", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", *tgt,
                      "--ExecutePreprocessor.kernel_name=python3", f"--ExecutePreprocessor.timeout={timeout}", f"notebooks/{name}.ipynb"], timeout + 300, cwd=PROJ, env=env)

def collect():
    for sub in ("reports",):
        if (PROJ / sub).exists(): shutil.rmtree(OUT / sub, ignore_errors=True); shutil.copytree(PROJ / sub, OUT / sub)
    (OUT / "notebooks").mkdir(exist_ok=True)
    for f in (PROJ / "notebooks").glob("*.ipynb"): shutil.copy(f, OUT / "notebooks" / f.name)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1))

try:
    if not run("clone", ["git", "clone", "--depth", "1", "--branch", "case/paysim", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300): raise SystemExit("clone failed")
    say(subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout)
    run("pip", [sys.executable, "-m", "pip", "install", "-q", "jupytext", "reportlab", "shap", "pyarrow"], 600)
    # 1. smoke every notebook on the synthetic stand-in (writes only under /tmp/paysim_smoke)
    smoke_env = {"PAYSIM_SAMPLE": "1"}
    smoke_failed = [n for n in NOTEBOOKS if not nb(n, tmp_out="/tmp/smoke_nb", env=smoke_env, timeout=600)]  # run all, so one pass shows every failure
    if smoke_failed: raise SystemExit(f"SMOKE failed at {smoke_failed}: real run skipped")
    shutil.rmtree("/tmp/paysim_smoke/reports", ignore_errors=True)
    # 2. real data: needs the attached dataset (find_csv looks under /kaggle/input)
    say(subprocess.run("find /kaggle/input -name '*.csv' | head", shell=True, capture_output=True, text=True).stdout)
    if not run("data", [sys.executable, "get_data.py"], 2400, cwd=PROJ): raise SystemExit("data failed")
    (OUT / "data_check.txt").write_text(subprocess.run(["ls", "-la", str(PROJ / "data")], capture_output=True, text=True).stdout)
    # 3. full run
    limits = {"00_what_we_have": 1200, "01_audit_and_eda": 1500, "02_models_on_dev_period": 3600, "03_sealed_exam_and_interpretation": 2400}
    for n in NOTEBOOKS:
        ok = nb(n, timeout=limits[n]); collect()
        if not ok: raise SystemExit(f"{n} failed")
    run("report", [sys.executable, "build_report.py"], 900, cwd=PROJ)
except BaseException:
    say(traceback.format_exc())
finally:
    collect(); say(f"finished in {time.time()-T0:.0f}s", json.dumps(STATUS))
    shutil.rmtree(REPO / "Case_Studies" / "paysim" / "data", ignore_errors=True)   # raw data and parquet are not saved with the outputs
    shutil.rmtree(REPO, ignore_errors=True)
