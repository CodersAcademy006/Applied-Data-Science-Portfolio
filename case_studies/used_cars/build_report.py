"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (smoke runs pass /tmp/usedcars_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Used cars: what is a fair asking price, and how sure can we be?"
intro = (f"Craigslist used-car and truck listings posted in the US between 2026-09-30 and 2026-11-03. {r.get('raw listings', '?')} raw listings, {r.get('listings after cleaning', '?')} after removing fake prices, impossible mileages and reposts. "
         f"Final exam on the newest listings (opened once): the model's typical miss is {r.get('EXAM typical miss (model)', '?')} of the asking price against {r.get('EXAM typical miss (best rule)', '?')} for the best simple rule ('{r.get('best simple rule', '?')}'). "
         f"The 90% price range built by quantile models covers {r.get('EXAM coverage of 90% range, quantile models', '?')} of exam listings. {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
