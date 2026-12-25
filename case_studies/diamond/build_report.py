"""Rebuild reports/report.html and report.pdf from the saved figures, captions, results and narrative.json (no notebook re-run)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reportkit import Report

rep = Report(Path(__file__).resolve().parent)
print(rep.html("Diamond price prediction"))
print(rep.pdf("Diamond price prediction", "Case study report"))
