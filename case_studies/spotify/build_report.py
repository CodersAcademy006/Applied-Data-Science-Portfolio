"""Build reports/report.html and reports/report.pdf from saved figures, captions and results.
  python build_report.py [project_dir]     (default: this folder; smoke runs pass /tmp/spotify_smoke)"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from reportkit import Report
rep = Report(sys.argv[1] if len(sys.argv) > 1 else HERE)
r = rep.res
g = lambda k: r.get(k, "?")
title = "Spotify Tracks: how popular, and which genre?"
intro = (f"{g('rows'):,} track rows from {g('genres')} genres ({g('distinct track ids'):,} distinct track ids, {g('distinct main artists'):,} main artists). "
         f"Two linked questions, always validated by holding out whole artists. Final exam (about 20% of artists, opened once): "
         f"popularity share explained by audio {g('EXAM share of popularity explained by audio')}, by audio plus genre {g('EXAM share explained by audio + genre')}; "
         f"genre top-1 {g('EXAM genre top-1: family then genre')} and top-5 {g('EXAM genre top-5: family then genre')} for the family-first model. "
         f"{rep.count()} figures, each with a takeaway computed from the data.") if isinstance(g('rows'), int) else f"{rep.count()} figures, each with a takeaway computed from the data."
rep.html(title, intro); rep.pdf(title, "Applied Data Science Portfolio, case study", intro)
print("built", rep.dir / "report.html", rep.dir / "report.pdf", rep.count(), "figures")
