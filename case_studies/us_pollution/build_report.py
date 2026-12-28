"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "US air pollution: how much of 'cleaner air' is monitors switching on and off?"
intro = (f"{r.get('file: sites', '?')} EPA monitors, {r.get('file: first_day', '?')} to {r.get('file: last_day', '?')}, four gases. "
         f"Plain national averages and a like-for-like index (each monitor compared with itself) disagree by {r.get('national churn gap SO2 (points)', 0):+.1f} points for SO2 over 2000 to 2013. "
         f"Level shifts found in city series sit near policy dates for {r.get('policy dates in top 10%', '?')} of 6 dates, and {r.get('control pairs in top 10%', '?')} recession control pair also does. "
         f"Final exam ({r.get('EXAM months scored', '?')} months from 2014, opened once): seasonal naive misses by {r.get('EXAM naive error (%)', 0):.1f}% of level, "
         f"{r.get('EXAM locked model', '?')} by {r.get('EXAM locked model error (%)', 0):.1f}% (95% range {r.get('EXAM locked model range', [0, 0])[0]:.1f} to {r.get('EXAM locked model range', [0, 0])[1]:.1f}). "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
