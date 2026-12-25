"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.1f}": fmt.format(r[k]) if k in r else "?"
title = "Do patient ratings follow the hospital or its context?"
intro = (f"{f('hospital-year rows', '{:,.0f}')} hospital-years from {f('hospitals', '{:,.0f}')} US hospitals (HCAHPS patient surveys, 2016 to 2020). "
         f"The study splits the share of patients giving a 9 or 10 into what the kind of hospital predicts, what the hospital's own past adds and what is luck. "
         f"Exam on sealed hospitals in 2020: context alone beats the global average by {f('EXAM new hospitals skill vs global mean', '{:.0%}')} "
         f"(95% range {f('EXAM new hospitals skill vs global mean low', '{:.0%}')} to {f('EXAM new hospitals skill vs global mean high', '{:.0%}')}). {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
