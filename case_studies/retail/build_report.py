"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/retail_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
title = "Online Retail II: who buys again within 90 days?"
intro = (f"A UK online gift wholesaler, 1 Dec 2009 to 9 Dec 2011. Rows without a Customer ID are {r.get('guest rows (no Customer ID) % of raw rows', '?')}% of the raw file and are left out. "
         f"{r.get('customers with sales', '?')} registered customers are studied. Final exam (cutoff 2011-09-09, opened once): model AUC {r.get('EXAM AUC', '?')} "
         f"against {r.get('EXAM AUC best baseline rule', '?')} for the best simple rule ({r.get('baseline best rule', '?')}). {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
