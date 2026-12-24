"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/power_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Household electricity use: forecasting tomorrow, and how far ahead is too far"
intro = (f"One home near Paris, one meter reading per minute, 16 Dec 2006 to 26 Nov 2010. {r.get('blank rows (%)', '?')}% of the readings are blank and are kept as unknown, never zero. "
         f"Forecast target: energy per day in kWh. Final exam (the last {r.get('EXAM days scored', '?')} measured days, opened once): the boosted-tree model misses by {r.get('EXAM MAE Gradient boosting (kWh)', '?')} kWh a day on average "
         f"against {r.get('EXAM MAE ' + str(r.get('best simple rule on dev', '')) + ' (kWh)', '?')} kWh for the best simple rule picked on the development part ({r.get('best simple rule on dev', '?')}). "
         f"90% interval coverage on the exam: {r.get('EXAM 90% interval coverage, conformal', '?')} (conformal). {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
