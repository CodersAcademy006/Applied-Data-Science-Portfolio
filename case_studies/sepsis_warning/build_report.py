"""Build reports/report.html and reports/report.pdf from saved figures, captions and results."""
import pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report

rep = Report(HERE)
r = rep.res
title = "Sepsis early warning: hours of warning for a fixed alarm budget"
intro = (f"{r['patients']:,} ICU patients from two hospitals (PhysioNet/CinC 2019). With at most 0.1 false alarms per bed per day, a model trained on hospital A "
         f"gives {r['A exam hours, threshold retuned: everything']:.2f} mean hours of warning on new A patients and {r['B hours, threshold retuned: everything']:.2f} on hospital B. "
         f"A model that sees only which tests were ordered gives {r['A exam hours, threshold retuned: ordering only']:.2f} and {r['B hours, threshold retuned: ordering only']:.2f}. {rep.count()} figures.")
rep.html(title, intro)
rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.count(), "figures")
