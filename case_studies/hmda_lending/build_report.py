"""Build reports/report.html and reports/report.pdf from saved figures, captions and results."""
import pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report

rep = Report(HERE)
r = rep.res
title = "Washington mortgages 2016: how much of the approval gap survives matching?"
intro = (f"{r['applications with a decision']:,} mortgage applications with a lender decision. Black applicants were denied {r['raw gap all rows Black (points)']:.1f} points more often than White applicants; "
         f"matched up to county level ({100*r['county rung share Black']:.0f}% of Black applicants find a match) the gap is {r['county rung gap Black (points)']:.1f} points; with neighbourhood and lender added it is {r['matched gap Black (points)']:.1f}, on only {100*r['matched share Black']:.0f}% of them. "
         f"Hispanic: {r['raw gap all rows Hispanic (points)']:.1f} raw, {r['county rung gap Hispanic (points)']:.1f} county, {r['matched gap Hispanic (points)']:.1f} with lender. "
         f"The file has no credit score, so the leftover is a question and proves nothing about its cause. {rep.count()} figures.")
rep.html(title, intro)
rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.count(), "figures")
