"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report

rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "India air quality: how much do missing readings change the city ranking and the lockdown drop?"
intro = (f"Daily readings from {r.get('stations', '?')} monitoring stations in {r.get('cities', '?')} Indian cities, 2015 to mid 2020. "
         f"{r.get('station-days missing PM2.5 (%)', 0):.1f}% of station-days have no PM2.5 value. "
         f"On a sealed set of hidden 2020 readings the fill model misses by {r.get('EXAM model MAE', 0):.1f} ug/m3 "
         f"(95% range {r.get('EXAM model MAE low', 0):.1f} to {r.get('EXAM model MAE high', 0):.1f}), "
         f"the best simple rule by {r.get('EXAM best rule MAE', 0):.1f}. {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro)
rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
