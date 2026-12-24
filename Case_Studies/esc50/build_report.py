"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/esc50_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "ESC-50: telling 50 everyday sounds apart"
intro = (f"{r.get('clips', '?')} five-second clips, {r.get('classes', '?')} sound classes, the dataset's own five folds. Folds 1-4 are for development, fold 5 is a sealed exam opened once. "
         f"Final exam accuracy: {r.get('EXAM accuracy %', '?'):.1f}% (95% range {r.get('EXAM 95% range low %', 0):.1f} to {r.get('EXAM 95% range high %', 0):.1f}, redrawn by source recording) for {r.get('EXAM model', '?')}; "
         f"the best dumb rule scored {r.get('baseline best dev accuracy %', 0):.1f}% on the development folds. {rep.count()} figures, each with a takeaway computed from the data. "
         "Audio is CC BY-NC 3.0 (Piczak, ESC-50) and is not redistributed here."
         if isinstance(r.get("EXAM accuracy %"), (int, float)) else f"{rep.count()} figures so far; the final exam has not been run.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
