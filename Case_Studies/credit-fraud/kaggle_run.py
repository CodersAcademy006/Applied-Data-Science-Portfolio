"""Runs notebooks 00-03 top to bottom on Kaggle. Clones the pushed branch, executes with nbconvert, copies outputs to /kaggle/working/out."""
import subprocess, shutil, pathlib, json, time, sys, traceback
BRANCH = "case/credit-fraud"; REPO = "https://github.com/CodersAcademy006/Applied-Data-Science-Portfolio.git"
NBS = ["00_what_we_have", "01_audit_and_eda", "02_models_on_training_data", "03_sealed_test_and_cost"]
OUT = pathlib.Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
status = {}
def sh(c, limit=None):
    print("$", c, flush=True); return subprocess.run(c, shell=True, timeout=limit).returncode
sh("pip install -q jupytext imbalanced-learn reportlab 2>&1 | tail -2", 600)
if sh("rm -rf /tmp/repo; git clone --depth 1 -b %s %s /tmp/repo" % (BRANCH, REPO), 300): sys.exit("clone failed")
P = pathlib.Path("/tmp/repo/Case_Studies/credit-fraud"); NB = P / "notebooks"
print(subprocess.run("ls /kaggle/input; find /kaggle/input -name '*.csv' | head", shell=True, capture_output=True, text=True).stdout)
LIMIT = {"00_what_we_have": 600, "01_audit_and_eda": 1200, "02_models_on_training_data": 7200, "03_sealed_test_and_cost": 5400}
for n in NBS:
    t = time.time()
    try:
        sh(f"cd {NB} && jupytext --to ipynb {n}.py -o {n}.ipynb", 120)
        rc = sh(f"cd {NB} && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout={LIMIT[n]} {n}.ipynb", LIMIT[n] + 120)
    except Exception:
        traceback.print_exc(); rc = -1
    status[n] = {"rc": rc, "seconds": round(time.time() - t)}; print(status[n], flush=True)
    for src, dst in [(NB / f"{n}.ipynb", OUT / "notebooks" / f"{n}.ipynb"), (P / "reports", OUT / "reports")]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir(): shutil.copytree(src, dst, dirs_exist_ok=True)
        elif src.exists(): shutil.copy(src, dst)
    if rc: break
(OUT / "status.json").write_text(json.dumps(status, indent=1)); print(status)
