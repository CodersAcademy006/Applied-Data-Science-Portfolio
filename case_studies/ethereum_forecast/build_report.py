"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Ethereum: can a forecast beat 'tomorrow equals today'?"
intro = (f"Daily Ethereum prices, {r.get('file: first_day', '?')} to {r.get('file: last_day', '?')} ({r.get('file: rows', '?')} days). Everything is tested in time order. "
         f"Final exam (the last {r.get('EXAM days scored', '?')} days, opened once): naive misses by {r.get('EXAM naive MAE (%)', 0):.2f}% a day. "
         f"The model named best on the development part ({r.get('EXAM model named best on dev', '?')}) scores {r.get('EXAM champion skill (%)', 0):+.2f}% against naive, "
         f"and {r.get('EXAM models clearly beating naive', '?')} models have a 95% range fully above naive. Best direction call: {r.get('EXAM direction best (%)', 0):.1f}% against {r.get('EXAM direction always up (%)', 0):.1f}% for always saying up. "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
