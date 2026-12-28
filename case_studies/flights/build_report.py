"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/flights_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "2015 US flights: who is late, why, and what can be known 2 hours before departure?"
intro = (f"All 2015 US domestic flights in the DOT on-time file ({r.get('flights in the file', '?'):,} flights; a weighted sample of {r.get('sample rows', '?'):,} rows is analysed). "
         f"Prediction moment: 2 hours before scheduled departure. Final exam (November to December, opened once): late-15+ AUC {r.get('EXAM AUC model', '?')} "
         f"against {r.get('EXAM AUC best rule', '?')} for the best simple rule ({r.get('exam best rule name', '?')}); the calibrated 80% range for minutes late covers "
         f"{r.get('EXAM coverage of 10-90 range, calibrated %', '?')}% of exam flights. {rep.count()} figures, each with a takeaway computed from the data.") if "EXAM AUC model" in r else \
        f"Smoke or partial run: {rep.count()} figures so far; exam results are not available yet."
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
