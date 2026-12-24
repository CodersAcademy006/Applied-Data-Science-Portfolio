"""Shared helper for case-study notebooks: save figures with a one-line takeaway,
record headline results, enforce stage timeouts, and build the PDF report."""
import json, platform, signal, time
from importlib import metadata
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt

STYLE = {"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.alpha": .25, "axes.titleweight": "bold", "font.size": 10}
plt.rcParams.update(STYLE)


def environment():
    """Where this run happened and with which library versions, so a reader can tell why numbers or errors may differ on another machine."""
    libs = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "statsmodels", "lifelines", "shap", "matplotlib", "torch"]:
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"where": "kaggle" if Path("/kaggle").exists() else "local", "python": platform.python_version(),
            "platform": platform.platform(), "libraries": libs}

def wrap_long_labels(fig):
    """Break axis labels that are longer than their axis onto two lines, so they are not cut at the picture edge."""
    import textwrap
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_window_extent(r)
        for lab, room, side in ((ax.xaxis.label, box.width, "width"), (ax.yaxis.label, box.height, "height")):
            t = lab.get_text()
            if t and "\n" not in t and getattr(lab.get_window_extent(r), side) > room:
                lab.set_text(textwrap.fill(t, max(12, len(t) // 2 + 4)))


class Report:
    def __init__(self, project_dir, seed=42):
        self.dir = Path(project_dir) / "reports"
        (self.dir / "figures").mkdir(parents=True, exist_ok=True)
        (self.dir / "environment.json").write_text(json.dumps(environment(), indent=1))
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
        wrap_long_labels(fig)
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

    def html(self, title, intro=""):
        """One self-contained HTML page: sidebar by section, every figure with its takeaway, click to zoom."""
        import base64, html as H
        secs = {}
        for name, c in sorted(self.caps.items(), key=lambda kv: kv[1]["n"]):
            secs.setdefault(c["section"] or "Figures", []).append(c)
        nav = "".join(f'<a href="#s{i}">{H.escape(k)} <span>{len(v)}</span></a>' for i, (k, v) in enumerate(secs.items()))
        body = ""
        for i, (k, v) in enumerate(secs.items()):
            body += f'<h2 id="s{i}">{H.escape(k)}</h2><div class="grid">'
            for c in v:
                b64 = base64.b64encode((self.dir / "figures" / c["file"]).read_bytes()).decode()
                body += (f'<figure><img loading="lazy" src="data:image/png;base64,{b64}" onclick="z(this)">'
                         f'<figcaption><b>Fig {c["n"]}</b> {H.escape(c["takeaway"])}</figcaption></figure>')
            body += "</div>"
        res = "".join(f"<tr><td>{H.escape(k)}</td><td>{v:.4g}</td></tr>" if isinstance(v, float) else f"<tr><td>{H.escape(k)}</td><td>{H.escape(str(v))}</td></tr>" for k, v in self.res.items())
        page = f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>{H.escape(title)}</title>
<style>body{{margin:0;font:15px/1.5 -apple-system,system-ui,sans-serif;color:#1d1d1f;display:flex}}nav{{position:sticky;top:0;height:100vh;width:250px;flex:none;overflow:auto;padding:20px;background:#f5f5f7;box-sizing:border-box}}
nav h1{{font-size:17px;margin:0 0 14px}}nav a{{display:flex;justify-content:space-between;padding:6px 8px;border-radius:8px;color:#1d1d1f;text-decoration:none}}nav a:hover{{background:#e8e8ed}}nav span{{color:#86868b}}
main{{padding:28px 36px;max-width:1500px}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:22px}}figure{{margin:0;background:#fff;border:1px solid #e5e5ea;border-radius:14px;padding:12px}}
img{{width:100%;border-radius:8px;cursor:zoom-in}}figcaption{{padding:8px 4px 2px;color:#424245}}table{{border-collapse:collapse}}td{{padding:4px 14px 4px 0;border-bottom:1px solid #eee}}
#o{{display:none;position:fixed;inset:0;background:#000d;z-index:9;align-items:center;justify-content:center;cursor:zoom-out}}#o img{{max-width:95vw;max-height:95vh;width:auto;cursor:zoom-out}}
@media(max-width:800px){{nav{{display:none}}.grid{{grid-template-columns:1fr}}main{{padding:16px}}}}</style>
<nav><h1>{H.escape(title)}</h1>{nav}</nav><main><p>{H.escape(intro)}</p><h2>Headline numbers</h2><table>{res}</table>{body}</main>
<div id=o onclick="this.style.display='none'"><img id=oi></div><script>function z(i){{document.getElementById('oi').src=i.src;document.getElementById('o').style.display='flex'}}</script>"""
        out = self.dir / "report.html"; out.write_text(page); return out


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
