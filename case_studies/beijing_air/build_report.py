"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Beijing air: does knowing what is upwind help forecast PM2.5, or does the whole city just move together?"
intro = (f"Twelve stations, hourly readings, 1 Mar 2013 to 28 Feb 2017. PM2.5 forecast 1 to 24 hours ahead with a time-ordered plan and a sealed final year. "
         f"Wind carries changes between stations (compass check: {r.get('share of pairs leading with the wind (%)', '?')}% of station pairs lead in the wind direction), "
         f"but on the exam the plain city average already delivers {r.get('EXAM city average share of neighbour gain, 6h (%)', '?')}% of the neighbour gain at 6 hours. "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
