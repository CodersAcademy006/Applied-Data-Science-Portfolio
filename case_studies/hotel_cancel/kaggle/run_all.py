"""Private Kaggle kernel: clone the pushed branch, smoke all notebooks, then run them in full, build the report, save outputs to /kaggle/working/out."""
import glob, os, shutil, subprocess, time, traceback
from pathlib import Path
T0, DEADLINE = time.time(), 3 * 3600          # whole run must end itself after 3 hours
W, OUT = Path("/kaggle/working"), Path("/kaggle/working/out"); OUT.mkdir(exist_ok=True)
REPO, BR = "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio", "case/hotel-cancel"
LOG = []
def log(*a):
    s = f"[{time.time()-T0:6.0f}s] " + " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); (OUT / "runlog.txt").write_text("\n".join(LOG))
def sh(cmd, timeout, cwd=None, env=None):
    left = DEADLINE - (time.time() - T0)
    if left <= 0: raise TimeoutError("run deadline passed")
    r = subprocess.run(cmd, shell=True, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True, timeout=min(timeout, left))
    log("$", cmd[:110], "-> rc", r.returncode)
    if r.stdout.strip(): log(r.stdout[-1500:])
    if r.returncode: log("STDERR:", r.stderr[-3000:]); raise RuntimeError(cmd)
    return r
P = W / "repo/Case_Studies/hotel_cancel"
try:
    sh(f"git clone --depth 1 -b {BR} {REPO} {W}/repo", 300)
    (P / "data").mkdir(exist_ok=True)
    src = glob.glob("/kaggle/input/**/hotel_bookings.csv", recursive=True); assert src, "attached dataset not found under /kaggle/input"
    shutil.copy(src[0], P / "data/hotel_bookings.csv"); log("data copied from", src[0])
    sh("pip install -q jupytext reportlab shap 2>&1 | tail -2", 600)
    sh("python -c \"import lightgbm, shap, jupytext, reportlab; print('imports ok', lightgbm.__version__, shap.__version__)\"", 120)
    NB = ["00_what_we_have", "01_audit_and_eda", "02_baselines_and_models", "03_exam_and_interpretation"]
    def run(nb, env):
        nbd = P / "notebooks"; sh(f"jupytext --to ipynb {nb}.py -o {nb}.ipynb", 120, nbd)
        sh(f"jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3000 --ExecutePreprocessor.kernel_name=python3 {nb}.ipynb", 3600, nbd, env)
    # smoke first (all code paths on 20,000 real rows, outputs in /tmp/hotel_smoke), so a failure costs minutes
    shutil.rmtree("/tmp/hotel_smoke", ignore_errors=True)
    for nb in NB: run(nb, {"HOTEL_SMOKE": "1", "OMP_NUM_THREADS": "1"})
    log("SMOKE PASSED"); shutil.rmtree(P / "reports", ignore_errors=True)
    for nb in NB: run(nb, {}); log("FULL DONE", nb)
    sh("python build_report.py", 900, P)
    log("ALL DONE")
except BaseException as e:
    log("FAILED:", repr(e)); log(traceback.format_exc()[-2500:])
finally:
    try:
        for nb in glob.glob(str(P / "notebooks/*.ipynb")): shutil.copy(nb, OUT)
        if (P / "reports").exists(): shutil.copytree(P / "reports", OUT / "reports", dirs_exist_ok=True)
        shutil.rmtree(W / "repo", ignore_errors=True)   # keeps the output small and drops the raw data copy
    except Exception as e: print("copy failed", e)
    (OUT / "runlog.txt").write_text("\n".join(LOG))
