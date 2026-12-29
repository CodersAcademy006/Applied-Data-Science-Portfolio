"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/cms_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.1f}": fmt.format(r[k]) if k in r else "?"
title = "Why the same hospital procedure is billed so differently: procedure, state, or hospital habit?"
intro = (f"{f('rows in file', '{:,.0f}')} rows of US Medicare inpatient data: {f('hospitals in file', '{:,.0f}')} hospitals, {f('DRGs', '{:.0f}')} procedure groups. The study splits the gap in billed prices into a procedure part, a state part, a regional part and a hospital part, "
         f"then tests on {f('exam hospitals (opened)', '{:.0f}')} sealed hospitals the model never saw. With no price of the new hospital shown, the best model has {f('EXAM skill k=0: DRG + neighbour habit %')}% skill over the DRG average; "
         f"with 12 of its prices shown it has {f('EXAM skill at k=12 rank 1 %')}%. {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
