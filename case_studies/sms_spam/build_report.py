"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/sms_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
main = r.get("main model", "?")
g = lambda k, m=main, fmt="{:.3f}": fmt.format(r[k][m]) if k in r and m in r[k] else "?"
title = "SMS spam: catching junk without blocking real messages"
intro = (f"5,574 text messages (13% spam) from the UCI SMS Spam Collection. The study prices the two mistakes (a blocked real message costs 10 missed spam, an assumption), compares TF-IDF naive Bayes, logistic regression and a small boosted model, and tests them on spam rewritten by hand. "
         f"Final exam, 20% of near-copy clusters opened once, main model ({main}): catch {g('exam catch', fmt='{:.3f}')}, real messages blocked {g('exam false-block rate', fmt='{:.4f}')}, cost {g('exam cost per 1,000', fmt='{:.1f}')} per 1,000 messages. "
         f"On the hand-written attack set the same model catches {g('attack: hand-written spam catch overall', fmt='{:.3f}')} of spam. {rep.count()} figures, each with a takeaway computed from the data.")
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
