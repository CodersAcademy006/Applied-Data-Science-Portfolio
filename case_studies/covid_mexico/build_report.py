"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.3f}": fmt.format(r[k]) if k in r else "?"
title = "Mexico COVID-19: who gets tested, how long the rows wait, and what a risk score is worth"
intro = (f"{f('rows', '{:,.0f}')} people who were tested for COVID-19 in Mexico in early 2020. A death date only appears if the person had died by the day the row was written, "
         f"and only tested people are in the file. The study measures what those two filters do, then scores risk models on a sealed later period "
         f"(boosted trees, AUC {f('EXAM boosted, Queue AUC')}, range {f('EXAM boosted, Queue AUC low')} to {f('EXAM boosted, Queue AUC high')}). {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
