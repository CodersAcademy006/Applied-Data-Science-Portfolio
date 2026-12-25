"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Jena weather: how far ahead is each variable predictable beyond a simple calendar rule?"
intro = (f"Hourly weather from a roof station in Jena, 24 Nov 2003 to 24 May 2024. Six variables are forecast 1 hour to 7 days ahead and every model is scored against a ladder of simple rules (persistence, calendar average, damped persistence), "
         f"with the last 12 months sealed until the end. On the sealed year the boosted trees cut the 24-hour temperature miss by {r.get('EXAM gain over damped, T at 24 h (%)', '?')}% against the damped rule "
         f"(95% range {r.get('EXAM gain 95% low, T at 24 h (%)', '?')} to {r.get('EXAM gain 95% high, T at 24 h (%)', '?')}), and by {r.get('EXAM gain over damped, wv at 24 h (%)', '?')}% for wind speed. "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
