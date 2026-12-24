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
