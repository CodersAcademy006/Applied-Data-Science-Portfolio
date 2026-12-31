"""Build reports/report.html and reports/report.pdf from saved figures, captions and results."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(HERE)
r = rep.res
title = "Election anomaly tests: how often do they fire on honest data?"
intro = (f"{r['stations after cleaning']:,} polling stations from the 2018 Russian presidential election. Eight common checks are run on real data and on simulated elections that are honest by construction. "
         f"In the most realistic simulated world at least one textbook rule fires on {r['any rule fires, W3']:.0%} of honest regions. A combined model on the sealed regions flags {r['exam false alarm']:.1%} of honest and {r['exam detection']:.0%} of tampered regions. "
         f"Simulation results depend on stated assumptions, and nothing here says what happened at any named place. {rep.count()} figures.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
