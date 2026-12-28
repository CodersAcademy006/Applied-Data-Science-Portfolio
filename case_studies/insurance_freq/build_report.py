"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/ins_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.1f}": fmt.format(r[k]) if k in r else "?"
title = "Car insurance claim frequency: who wins a price war?"
intro = (f"{f('policies', '{:,.0f}')} French motor policies, each insured for a different part of a year. The study shows what the usual shortcuts do to the score, "
         f"then lets a plain model and a boosted model price the same sealed exam customers against each other. "
         f"Exam: the boosted model cuts the Poisson deviance by {f('EXAM boosted deviance skill %')}% against the constant rate "
         f"(95% range {f('EXAM boosted skill low %')} to {f('EXAM boosted skill high %')}). {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
