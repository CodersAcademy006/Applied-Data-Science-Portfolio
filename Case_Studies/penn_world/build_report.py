"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.1f}": fmt.format(r[k]) if k in r else "?"
title = "Penn World Table 11.0: which countries converge, and how honest is the score?"
intro = (f"{f('countries', '{:,.0f}')} countries, 1950 to 2023. The study forecasts five-year income growth, scores the same boosted model four ways "
         f"(random rows {f('audit skill boosted / random rows')}%, held-out countries {f('audit skill boosted / held-out countries')}%, forward in time {f('audit skill boosted / forward in time')}%), "
         f"then opens a sealed exam of the final years: {f('EXAM skill boosted')}% (95% range {f('EXAM skill boosted low')} to {f('EXAM skill boosted high')}). "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
