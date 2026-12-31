"""Rebuild reports/report.html and report.pdf from the saved figures, captions, results and narrative.json (no notebook re-run)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reportkit import Report

rep = Report(Path(__file__).resolve().parent)
title = "Credit card fraud: catching 74 frauds in a sealed two-day test"
print(rep.html(title))
print(rep.pdf(title, "Case study report"))
