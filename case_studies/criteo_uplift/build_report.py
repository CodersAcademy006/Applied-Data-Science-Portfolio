"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/criteo_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.4g}": fmt.format(r[k]) if k in r else "?"
title = "Criteo uplift: for whom does the ad change what people do?"
intro = (f"A randomised advertising experiment (Criteo, about 14 million users, 12 anonymous features). A fixed random sample is split into a development half and a sealed exam half ({f('exam rows', '{:,}')} exam users, opened once). "
         f"Plain average effect on visits: {f('ATE visit (diff)', '{:+.3%}')}, on conversions: {f('ATE conversion (diff)', '{:+.4%}')}. "
         f"Exam AUUC of the learner picked on development data ({r.get('chosen learner (visit)', '?')}): {f('EXAM AUUC per 1000 ' + str(r.get('chosen learner (visit)', '')), '{:.2f}')} extra visits per 1,000 users, "
         f"bootstrap range {f('EXAM AUUC range lo (chosen)', '{:.2f}')} to {f('EXAM AUUC range hi (chosen)', '{:.2f}')}. Money numbers are assumptions and are labelled. {rep.count()} figures, each with a takeaway computed from the data. No causal claim goes beyond the random assignment.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
