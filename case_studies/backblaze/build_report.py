"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/backblaze_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Backblaze Drive Stats: how long do drives live, and can SMART warn 30 days ahead?"
intro = (f"Daily health readings of a large hard-drive fleet. {r.get('fleet drives (pass 1)', '?')} drives, {r.get('failed drives (pass 1)', '?')} failures, "
         f"fleet failure rate {r.get('fleet AFR %', '?')} % a year. Survival shape: {r.get('bathtub verdict', '?')}. "
         f"Final exam (later days, unseen drives, opened once): average precision {r.get('EXAM AP champion', '?')} against {r.get('EXAM AP best baseline rule', '?')} for the best simple rule "
         f"and {r.get('EXAM AP no skill', '?')} for no skill. {rep.count()} figures, each with a takeaway computed from the data. Data: Backblaze Drive Stats (credit Backblaze).")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
