"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/book_recommender_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Goodbooks-10k: do personalised book lists beat 'most popular'?"
intro = (f"About one million star ratings by {r.get('readers', '?')} readers on 10,000 books. Every reader gives away a random part of their own ratings (the file has no timestamps). "
         f"Final exam, opened once: the hybrid recommender scores hit@10 {r.get('exam hit@10 hybrid', '?'):.3f} against {r.get('exam hit@10 goodreads popular', '?'):.3f} for the most popular books on Goodreads "
         f"and {r.get('exam hit@10 same author', '?'):.3f} for a plain same-author rule. {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
