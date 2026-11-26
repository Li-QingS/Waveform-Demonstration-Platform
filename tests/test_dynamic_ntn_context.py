"""AI must separate dynamic measured windows, model traces and static results."""
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
import pyqtgraph as pg
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout

from waveform_sim.ui.platform_ai_context import build_platform_context


def test_dynamic_context_requires_counts_and_excludes_hidden_static_curves():
    app = QApplication.instance() or QApplication([])
    page = QWidget()
    layout = QVBoxLayout(page)
    old = pg.PlotWidget(title="Legacy static")
    old.plot([0, 1], [10, 20], name="old-result")
    layout.addWidget(old)
    panel = QWidget(page)
    page.dynamic_ntn_panel = panel
    panel_layout = QVBoxLayout(panel)
    measured = pg.PlotWidget(title="SER")
    measured.plot([0, 100], [0, 0], name="OFDM SER")
    panel_layout.addWidget(measured)
    trace = pg.PlotWidget(title="路径总功率与各径增益幅度")
    trace.plot([0, 1], [1, 2], name="generated channel")
    panel_layout.addWidget(trace)
    layout.addWidget(panel)
    data = {"active": True, "running": False, "has_results": False,
            "config": {"channel": {"seed": 42}}, "latest_window": None}
    panel.is_active = lambda: data["active"]
    panel.ai_context = lambda: data
    workspace = SimpleNamespace(_current_page=page, _current_index=1)
    window = SimpleNamespace(current_mode="simulation", workspaces={"simulation": workspace})
    initial = build_platform_context(window)
    assert not initial["platform_context"]["has_results"]
    assert not initial["chart_context"]["has_data"]
    assert all(c["title"] != "Legacy static" for c in initial["chart_context"]["charts"])
    data.update(has_results=True, latest_window={"waveforms": {"OFDM": {"symbol_errors": 0, "total_symbols": 64}}})
    result = build_platform_context(window)
    assert result["platform_context"]["has_results"]
    assert result["chart_context"]["has_data"]
    channel = next(c for c in result["chart_context"]["charts"] if "路径" in c["title"])
    assert all(s["kind"] == "reference" for s in channel["series"])
    data["active"] = False
    static = build_platform_context(window)
    assert all(c["title"] not in {"SER", "路径总功率与各径增益幅度"} for c in static["chart_context"]["charts"])
    page.close()
    page.deleteLater()
    app.processEvents()
