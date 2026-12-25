"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
g = lambda k, d="?": r.get(k, d)
title = "Fitbit steps: what does a personal baseline add to tomorrow's forecast?"
intro = (f"{g('people in file')} people wore a Fitbit for about two months in spring 2016. The study forecasts each person's steps for the next day and asks how many days of the person's own history are worth having, "
         f"compared with a model that has only seen other people and with a model that sees the last week of steps. Sealed exam (29 April to 11 May, {g('EXAM people')} people, {g('EXAM scored days')} days): "
         f"the weekday-only model is off by {g('EXAM MAE stranger + offset, k=0')} steps a day, the model that sees the last week by {g('EXAM MAE lag-aware + offset, k=0')}, "
         f"and 14 days of personal history on top of the last week change that by {g('EXAM gain of lag-aware + offset vs lag-aware alone, k=14 (%)')}% (a positive number means a smaller error). {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
