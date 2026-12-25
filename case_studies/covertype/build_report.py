"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/covertype_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Covertype: naming the trees of a forest cell from terrain numbers"
intro = (f"{r.get('rows', '?'):,} cells of the Roosevelt National Forest, Colorado, 7 tree types. Always answering the biggest type is right {r.get('always-biggest-class accuracy (%)', '?')}% of the time. "
         f"Final exam on forest blocks the model never saw (opened once): accuracy {r.get('EXAM accuracy (%)', '?')}% (95% range {r.get('EXAM accuracy 95% range', '?')}), macro F1 {r.get('EXAM macro F1 (%)', '?')}%. "
         f"Best rival: {r.get('EXAM best rival', '?')}. {rep.count()} figures, each with a takeaway computed from the data.") if isinstance(r.get("rows"), int) else f"{rep.count()} figures."
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
