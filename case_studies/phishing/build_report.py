"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/phish_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
f = lambda k, fmt="{:.1f}": fmt.format(r[k]) if k in r else "?"
title = "Phishing web pages: what does a missed phish cost?"
intro = (f"11,430 web pages (about half phishing) from a public Kaggle file, 87 columns each. The study prices the two mistakes (a missed phish costs 10 false alarms, an assumption) and picks the flag threshold from the cost curve. "
         f"Final exam, 20% of registered domains opened once: AUC {f('EXAM AUC', '{:.4f}')}, cost {f('EXAM cost per 1,000', '{:.0f}')} per 1,000 pages "
         f"(95% range {f('EXAM cost range low', '{:.0f}')} to {f('EXAM cost range high', '{:.0f}')}) against {f('EXAM cost, flag everything', '{:.0f}')} for flagging everything. "
         f"Recall after cheap attacker edits: {f('recall after all cheap columns overwritten', '{:.3f}')} (clean {f('recall clean', '{:.3f}')}). {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
