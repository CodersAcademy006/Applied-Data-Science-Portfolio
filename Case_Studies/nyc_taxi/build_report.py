"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/nyc_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
g = lambda k, f="{}": f.format(r[k]) if k in r else "?"
title = "NYC yellow taxis: impossible trips, zone maps, trip time, tips and fares"
intro = (f"New York yellow-cab trips from the TLC public files. Working sample: {g('rows before cleaning', '{:,}')} trips, {g('rows after cleaning', '{:,}')} after {g('share removed %')}% were removed by 16 named validity rules. "
         f"Final exam week ({g('exam first day')} to {g('exam last day')}, opened once): trip time at booking misses by {g('duration exam MAE trees at booking', '{:.2f}')} minutes "
         f"against {g('duration exam MAE best at-booking baseline', '{:.2f}')} for the best simple rule ({g('duration exam best at-booking baseline')}); the 10th to 90th range covers {g('duration range coverage exam (target 0.80)', '{:.3f}')} of trips. "
         f"Card tip share: the model misses by {g('tip exam MAE points boosted trees', '{:.2f}')} points on average and a flat guess misses by {g('tip exam MAE points same guess', '{:.2f}')}, {'so it adds almost nothing' if abs(r.get('tip exam MAE points same guess', 0) - r.get('tip exam MAE points boosted trees', 0)) < .02 * r.get('tip exam MAE points same guess', 1) else 'so it adds something'}. "
         f"Metered fare: published formula {g('fare exam MAE $ published meter formula', '{:.2f}')} dollars, formula plus trees {g('fare exam MAE $ formula plus trees on the leftover', '{:.2f}')}. "
         f"{rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
