"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Loan and credit risk: who defaults, and what cut-off makes money?"
intro = (f"{r.get('rows after cleaning', '?')} loan applications from a credit-risk table, {r.get('default rate % (all cleaned rows)', '?')}% of them defaulted. "
         f"Final exam (20% of rows, opened once): AUC {r.get('EXAM AUC', '?')} against {r.get('EXAM AUC best one-column rule', '?')} for the best one-column rule. "
         f"Under stated, assumed costs the best cut-off is a default score of {r.get('chosen cut-off', '?')}. "
         f"{rep.count()} figures, each with a takeaway computed from the data. The group check is a description of how the scores behave, not a legal finding.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
