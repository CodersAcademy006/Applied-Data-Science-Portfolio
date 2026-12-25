"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/retailrocket_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Retailrocket: recommending items from views, carts and buys"
intro = (f"An online shop's event log (views, cart adds, purchases) with no ratings. {r.get('rows raw', '?'):,} raw events, {r.get('rows clean', '?'):,} after cleaning. "
         f"The last 21 days are a sealed exam. Best model on the exam: {r.get('EXAM best model (views)', '?')} with hit rate at 10 of {r.get('EXAM best hit@10 (views)', '?')} on {r.get('EXAM warm visitors (views)', '?')} warm visitors, "
         f"against {r.get('EXAM best simple baseline hit@10', '?')} for the best simple baseline. The model chosen on validation ({r.get('EXAM headline model', '?')}) scored {r.get('EXAM headline hit@10', '?'):.3f}, within the bootstrap range of the winner. {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
