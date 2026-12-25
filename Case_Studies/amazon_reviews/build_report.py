"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/amazon_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Amazon Fine Food Reviews: what the stars, the copies and the years do to a text model"
intro = (f"Food reviews from Amazon. Task A: positive (4-5 stars) against negative (1-2 stars) from the text. Task B: helpful share of votes. "
         f"Final exam (last 12 months, new users, opened once): best model {r.get('EXAM best model', '?')} at {r.get('EXAM accuracy %', '?')}% accuracy against {r.get('EXAM majority baseline %', '?')}% for always saying positive. "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
