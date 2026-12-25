"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.1f}": fmt.format(r[k]) if k in r else "?"
title = "Genshin Impact reviews: how fast does a review model go stale, and what does the label really measure?"
intro = (f"944 English Google Play reviews (2 Jan to 27 Mar 2024) with a positive/negative label that a pretrained classifier wrote; the file has no star rating. "
         f"Final exam, the latest {f('exam rows', '{:.0f}')} reviews opened once: accuracy {f('exam accuracy', '{:.3f}')} (95% range {f('exam accuracy low', '{:.3f}')} to {f('exam accuracy high', '{:.3f}')}), AUC {f('exam AUC', '{:.3f}')}. "
         f"Drift test: accuracy {f('drift accuracy at gap 0', '{:.3f}')} with the freshest training window against {f('drift accuracy at largest gap', '{:.3f}')} with the oldest. "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
