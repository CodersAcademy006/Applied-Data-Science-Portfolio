"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/sf_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.3f}": fmt.format(r[k]) if k in r else "?"
title = "Company filings: does the next quarter show a profit, and how much does looking ahead inflate the score?"
intro = (f"{f('labelled rows', '{:,.0f}')} company filings (SEC XBRL data, CC0). Each filing is scored on whether the same company's next filing shows a profit. "
         f"The study measures how much common shortcuts (random splits, a company average over all years, a lag built on the file's newest-first order) inflate the score, then opens a sealed exam of 2019-2020 filings once. "
         f"Exam AUC for boosted trees: {f('EXAM AUC: boosted trees')} (95% range {f('EXAM AUC low: boosted trees')} to {f('EXAM AUC high: boosted trees')}); persistence rule {f('EXAM AUC: persistence rule')}. "
         f"{rep.count()} figures, each with a takeaway computed from the data. Data science exercise only: no investment advice.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
