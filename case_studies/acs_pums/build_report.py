"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/acs_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
g = lambda k: r.get(k, "?")
fmt = lambda k, n=3: f"{r[k]:.{n}f}" if isinstance(r.get(k), (int, float)) else "?"
title = "ACS PUMS: pay, jobs and commutes, with honest survey error bars"
intro = (f"American Community Survey 2024 person records for one state, {g('person rows')} rows standing for {fmt('people represented (weighted)', 0)} people. "
         f"Every estimate carries a 90% range from the 80 replicate weights. {g('wage workers (development rows)')} development wage workers; the sex pay gap is {fmt('sex pay gap, log points x100', 1)} log points before controls "
         f"and {fmt('sex pay gap left over after controls, log points x100', 1)} after controls. Final exam on untouched households: the model explains {fmt('EXAM explained, final model')} of the spread in hourly pay "
         f"(range {fmt('EXAM explained, final model range low')} to {fmt('EXAM explained, final model range high')}) against {fmt('EXAM explained, best baseline rule')} for the best one-line rule. {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
