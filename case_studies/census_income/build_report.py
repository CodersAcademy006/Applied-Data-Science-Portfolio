"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/census_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
fmt = lambda k, d=4: f"{r[k]:.{d}f}" if isinstance(r.get(k), float) else str(r.get(k, "?"))
title = "Census-Income (KDD): who earns above 50k, and who does the model fail?"
intro = (f"About 300,000 people from the 1994 and 1995 US Current Population Surveys. Each row stands for many people (the instance weight), so every comparison is shown with and without weights. "
         f"Official test file, opened once: AUC {fmt('EXAM auc')}, against {fmt('EXAM AUC best baseline rule')} for the best simple rule. "
         f"Sex, race and Hispanic origin were tested in and out of the model, and the columns that still reveal them are mapped. {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
