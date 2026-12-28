"""Kaggle runner (private CPU kernel). Clones the branch, downloads the data inside the kernel, runs notebooks 00-03
top to bottom, and leaves only the executed notebooks, figures and reports in /kaggle/working/out. Every stage has a timeout and the run has a deadline."""
import os, shutil, subprocess, sys, time, pathlib, json
T0 = time.time(); DEADLINE = 3 * 3600
W = pathlib.Path("/kaggle/working"); REPO = W / "repo"; OUT = W / "out"; OUT.mkdir(exist_ok=True)
PROJ = REPO / "Case_Studies" / "diabetes_readmission"
LOG = OUT / "run_log.txt"; STATUS = {}


def log(*a):
    s = f"[{time.time()-T0:7.0f}s] " + " ".join(map(str, a)); print(s, flush=True); open(LOG, "a").write(s + "\n")


def sh(cmd, timeout, cwd=None, env=None, name=None):
    name = name or cmd[0]; left = DEADLINE - (time.time() - T0)
    if left < 60: log("SKIP (deadline)", name); STATUS[name] = "skipped: deadline"; return False
    t = time.time()
    try:
        r = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, timeout=min(timeout, left), capture_output=True, text=True)
        tail = (r.stdout + r.stderr)[-3000:]; ok = r.returncode == 0
    except subprocess.TimeoutExpired as e:
        tail = f"TIMEOUT after {timeout}s\n" + ((e.stdout or b"")[-1500:].decode(errors="ignore") if isinstance(e.stdout, bytes) else str(e.stdout or "")[-1500:]); ok = False
    log(("OK  " if ok else "FAIL"), name, f"{time.time()-t:.0f}s"); STATUS[name] = "ok" if ok else "FAILED"
    if not ok: log(tail)
    return ok


def finish():
    for sub in ["reports", "notebooks"]:
        src = PROJ / sub
        if src.exists():
            for p in src.rglob("*"):
                if p.is_file() and (sub == "reports" or (p.suffix == ".ipynb" and not p.name.startswith("s_"))):
                    d = OUT / sub / p.relative_to(src); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, d)
    (OUT / "status.json").write_text(json.dumps(STATUS, indent=1)); log("status", STATUS)
    shutil.rmtree(REPO, ignore_errors=True)    # raw data lives inside the clone; do not ship it back
    log("done; data and clone deleted")


try:
    if REPO.exists(): shutil.rmtree(REPO)
    if not sh(["git", "clone", "--depth", "1", "-b", "case/diabetes_readmission", "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", str(REPO)], 300, name="git clone"): raise SystemExit
    log("commit", subprocess.run(["git", "log", "-1", "--oneline"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    missing = [m for m in ["lightgbm", "shap", "statsmodels", "reportlab", "jupytext", "seaborn", "nbconvert"] if subprocess.run([sys.executable, "-c", f"import {m}"], capture_output=True).returncode]
    log("missing packages", missing)
    if missing and not sh([sys.executable, "-m", "pip", "install", "-q", *missing], 600, name="pip install"): raise SystemExit
    if not sh([sys.executable, "get_data.py"], 300, cwd=PROJ, name="get_data"): raise SystemExit
    env = {"NJOBS": "4", "MPLBACKEND": "agg"}
    NBS = ["00_what_we_have", "01_audit_and_eda", "02_baselines_and_experiments", "03_evaluation_and_interpretation"]
    # smoke every notebook first on a real-data sample (outputs go to /tmp), collect every failure, stop before the long run if any
    bad = []
    for nb in NBS:
        nbd = PROJ / "notebooks"
        sh([sys.executable, "-m", "jupytext", "--to", "ipynb", f"{nb}.py", "-o", f"s_{nb}.ipynb"], 120, cwd=nbd, name=f"jupytext smoke {nb}")
        if not sh([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--output-dir=/tmp/smoke_nb", "--ExecutePreprocessor.timeout=900", "--ExecutePreprocessor.kernel_name=python3", f"s_{nb}.ipynb"], 1000, cwd=nbd, env={**env, "SMOKE": "1", "NJOBS": "2"}, name=f"smoke {nb}"): bad.append(nb)
    if bad: log("smoke failed for", bad); raise SystemExit
    for nb in NBS:
        nbd = PROJ / "notebooks"
        if not sh([sys.executable, "-m", "jupytext", "--to", "ipynb", f"{nb}.py", "-o", f"{nb}.ipynb"], 120, cwd=nbd, name=f"jupytext {nb}"): break
        if not sh([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=3000", "--ExecutePreprocessor.kernel_name=python3", f"{nb}.ipynb"], 3300, cwd=nbd, env=env, name=f"run {nb}"): break
    if (PROJ / "tests").exists(): sh([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], 600, cwd=PROJ, name="pytest")
finally:
    finish()
