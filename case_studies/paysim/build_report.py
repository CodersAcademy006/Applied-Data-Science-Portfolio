"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/paysim_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "PaySim: finding fraud in synthetic mobile-money transfers"
intro = (f"A simulated month of mobile-money traffic ({r.get('rows', '?'):,} rows; fraud rate {r.get('fraud rate %', '?')}%). The data is synthetic, so scores show how well a method finds the simulator's pattern and say nothing about how a real bank would fare. "
         f"The built-in flag catches {r.get('flag recall %', '?')}% of frauds. Final exam (hours 601 to 743, opened once): the pre-event boosted model scores PR {r.get('EXAM PR headline', '?')} "
         f"(95% range {r.get('EXAM PR headline range', '?')}) against {r.get('baseline best any rule PR', '?')} for the best dumb rule on development data. {rep.count()} figures, each with a takeaway computed from the data.") \
    if isinstance(r.get("rows"), int) else "Run the notebooks first."
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
