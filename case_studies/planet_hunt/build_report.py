"""Build reports/report.html and reports/report.pdf from saved figures, captions, results and narrative.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report

rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Planet hunt: a blind search of Kepler light curves"
intro = (f"A box search over {r.get('stars searched', '?')} stars that sees brightness only, scored afterwards against the planet lists, "
         f"with the same search on flipped light curves to count invented finds. {rep.count()} figures.")
rep.html(title, intro)
rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
