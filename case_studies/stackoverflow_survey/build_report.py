"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/so_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
g = lambda k, d="?": r.get(k, d)
title = "Stack Overflow Developer Survey: what do developers earn, and what makes them happy?"
intro = (f"Public results file of the Stack Overflow Developer Survey ({g('rows in raw file')} responses). {g('usable pay rows share of responses %')}% of responses give a usable job pay figure, "
         f"and the people who give pay differ from those who skip it (a model of who answers scores AUC {g('response model AUC')}). Country alone explains about {100 * float(g('share of log-pay variance explained by country (dev, in-sample)', 0)):.0f}% of the spread in log pay. "
         f"Sealed exam ({g('EXAM rows (salary)')} people): the final salary model misses by a typical {float(g('EXAM typical % off', 0)):.0f}% against {float(g('EXAM napkin typical % off', 0)):.0f}% for the best simple rule, and its promised 80% range holds for "
         f"{100 * float(g('EXAM 80% range coverage (widened)', 0)):.0f}% of exam people. Job satisfaction is predicted with R2 {float(g('EXAM satisfaction R2 (trees)', 0)):.3f}. "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
