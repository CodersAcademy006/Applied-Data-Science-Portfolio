"""Build reports/report.html and reports/report.pdf from saved figures, captions, results and narrative."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report

rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
title = "EU public procurement: do contract values bunch under the legal thresholds?"
intro = f"TED award notices of 2015. {rep.count()} figures, each with a takeaway computed from the data."
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.count(), "figures")
