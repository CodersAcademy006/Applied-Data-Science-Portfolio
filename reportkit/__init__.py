"""Shared helper for case-study notebooks: save figures with a one-line takeaway,
record headline results, enforce stage timeouts, and build the PDF report."""
import json, signal, time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt

STYLE = {"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.alpha": .25, "axes.titleweight": "bold", "font.size": 10}
plt.rcParams.update(STYLE)


class Report:
    def __init__(self, project_dir, seed=42):
        self.dir = Path(project_dir) / "reports"
        (self.dir / "figures").mkdir(parents=True, exist_ok=True)
        self.cap_f, self.res_f = self.dir / "captions.json", self.dir / "results.json"
        self.caps = json.loads(self.cap_f.read_text()) if self.cap_f.exists() else {}
        self.res = json.loads(self.res_f.read_text()) if self.res_f.exists() else {}
        self.seed = seed

    def fig(self, fig, name, takeaway, section=""):
        """Save fig as figures/NN_name.png, store its takeaway, show it, print the takeaway."""
        if name in self.caps:
            n = self.caps[name]["n"]
        else:
            n = len(self.caps) + 1
        path = self.dir / "figures" / f"{n:02d}_{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        self.caps[name] = {"n": n, "file": path.name, "takeaway": takeaway, "section": section}
        self.cap_f.write_text(json.dumps(self.caps, indent=1))
        from IPython.display import display, Markdown
        display(fig)
        display(Markdown(f"**Fig {n}. Takeaway:** {takeaway}"))
        plt.close(fig)

    def result(self, key, value):
        self.res[key] = value
        self.res_f.write_text(json.dumps(self.res, indent=1, default=float))

    def count(self):
        return len(self.caps)

    def pdf(self, title, subtitle="", intro=""):
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table
        from PIL import Image as PI
        st = getSampleStyleSheet()
        doc = SimpleDocTemplate(str(self.dir / "report.pdf"), pagesize=A4, title=title,
                                leftMargin=1.8*cm, rightMargin=1.8*cm, topMargin=1.6*cm, bottomMargin=1.6*cm)
        s = [Paragraph(title, st["Title"]), Paragraph(subtitle, st["Normal"]), Spacer(1, 10)]
        if intro:
            s += [Paragraph(intro, st["BodyText"]), Spacer(1, 10)]
        if self.res:
            rows = [["Result", "Value"]] + [[k, f"{v:.4g}" if isinstance(v, float) else str(v)] for k, v in self.res.items()]
            s += [Paragraph("Headline results", st["Heading2"]), Table(rows, hAlign="LEFT"), PageBreak()]
        last = None
        for name, c in sorted(self.caps.items(), key=lambda kv: kv[1]["n"]):
            if c["section"] != last:
                s.append(Paragraph(c["section"] or "Figures", st["Heading2"])); last = c["section"]
            p = self.dir / "figures" / c["file"]
            w, h = PI.open(p).size
            width = 16.5 * cm
            s += [Image(str(p), width=width, height=width * h / w),
                  Paragraph(f"<b>Fig {c['n']}.</b> {c['takeaway']}", st["BodyText"]), Spacer(1, 12)]
        doc.build(s)
        return self.dir / "report.pdf"


@contextmanager
def stage(name, seconds=300):
    """Hard timeout for a stage (macOS/Linux): a stuck cell ends itself."""
    def boom(*_): raise TimeoutError(f"stage '{name}' exceeded {seconds}s")
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(seconds); t = time.time()
    try:
        yield
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
        print(f"[stage] {name}: {time.time()-t:.1f}s")
