"""Rebuild reports/report.html and report.pdf from the saved figures, captions, results and narrative.json."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from reportkit import Report

rep = Report(HERE)
print(rep.html("Reading Mars from raw grids"))
print(rep.pdf("Reading Mars from raw grids", "Case study report"))
