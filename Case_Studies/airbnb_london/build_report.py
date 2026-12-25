"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/airbnb_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f3 = lambda k: (f"{r[k]:.2f}" if isinstance(r.get(k), float) else r.get(k, "?"))
pc = lambda k: (f"{r[k]:.0%}" if isinstance(r.get(k), float) else r.get(k, "?"))
title = "Inside Airbnb London: price, occupancy and fairness across areas"
intro = (f"One scrape of London listings, calendar and reviews from insideairbnb.com (CC BY 4.0). {r.get('listings after cleaning', '?')} listings after cleaning; "
         f"{pc('share of listings with empty price')} show no price (they have no bookable night). Whole boroughs ({r.get('exam boroughs', '?')}) were sealed for a final exam. "
         f"Exam R-squared {f3('EXAM R2')} (typical miss {pc('EXAM typical miss (MdAPE)')}) against {f3('EXAM best baseline R2')} for the best simple rule ({r.get('EXAM best baseline', '?')}). "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
