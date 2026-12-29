import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportkit import Report, stage

def test_fig_pdf(tmp_path):
    r = Report(tmp_path)
    f, ax = plt.subplots(); ax.plot([1, 2, 3])
    r.fig(f, "line", "goes up", "Demo"); r.result("x", 0.5)
    assert (tmp_path / "reports/figures/01_line.png").exists() and r.count() == 1
    assert r.pdf("T").stat().st_size > 1000

def test_stage_timeout():
    import time, pytest
    with pytest.raises(TimeoutError):
        with stage("slow", 1): time.sleep(3)

def test_html(tmp_path):
    r = Report(tmp_path); f, ax = plt.subplots(); ax.plot([1, 2])
    r.fig(f, "a", "t <b>", "S"); h = r.html("T").read_text()
    assert "Fig 1" in h and "&lt;b&gt;" in h


def test_environment_is_recorded(tmp_path):
    import json
    Report(tmp_path)
    env = json.loads((tmp_path / "reports" / "environment.json").read_text())
    assert env["where"] in ("kaggle", "local") and env["python"] and "numpy" in env["libraries"]

def test_long_label_is_wrapped(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportkit import wrap_long_labels
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.set_ylabel("a very long label that is much taller than this small plot")
    ax.set_xlabel("short")
    wrap_long_labels(fig)
    assert "\n" in ax.get_ylabel() and "\n" not in ax.get_xlabel()

def test_empty_narrative_sections(tmp_path):
    import json
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "narrative.json").write_text(json.dumps({"aim": "a", "questions": [], "limitations": []}))
    r = Report(tmp_path); f, ax = plt.subplots(); ax.plot([1, 2])
    r.fig(f, "a", "t", "S")
    assert r.pdf("T").exists() and "Limitations" not in r.html("T").read_text()
