import json
import os
import threading
import time
from dataclasses import asdict

import pytest
import numpy as np


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")

from PyQt5.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget
from PyQt5.QtTest import QTest
from PyQt5.QtCore import QEvent
import pyqtgraph as pg


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _dispose_context_windows(app):
    """Delete each test's native Qt tree before the next assistant is shown."""
    from waveform_sim.ui.main_window import MainWindow

    existing = {widget for widget in app.topLevelWidgets() if isinstance(widget, MainWindow)}
    yield
    created = [widget for widget in app.topLevelWidgets()
               if isinstance(widget, MainWindow) and widget not in existing]
    for window in created:
        assert window.close()
        window.deleteLater()
    # close() hides a window. Flush deletion while its Python wrappers are still
    # retained here, rather than letting cyclic GC destroy Qt trees during show().
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert not any(isinstance(widget, MainWindow) and widget not in existing
                   for widget in app.topLevelWidgets())


def _page(title="Test page"):
    page = QWidget()
    page.setWindowTitle(title)
    layout = QVBoxLayout(page)
    page.mode_tabs = QTabWidget(page)
    page.mode_tabs.addTab(QWidget(), "Results")
    layout.addWidget(page.mode_tabs)

    page.start_button = QPushButton("Start", page)
    layout.addWidget(page.start_button)
    page.modulation_combo = QComboBox(page)
    page.modulation_combo.addItems(["QPSK", "16QAM"])
    layout.addWidget(QLabel("Modulation", page))
    layout.addWidget(page.modulation_combo)
    page.snr_spin = QDoubleSpinBox(page)
    page.snr_spin.setValue(12.5)
    layout.addWidget(QLabel("Eb/N0", page))
    layout.addWidget(page.snr_spin)
    page.frames_spin = QSpinBox(page)
    page.frames_spin.setValue(10)
    layout.addWidget(page.frames_spin)
    page.enabled_check = QCheckBox("Adaptive", page)
    page.enabled_check.setChecked(True)
    layout.addWidget(page.enabled_check)
    return page


def _install_active_page(window, mode, index, page):
    workspace = window.workspaces[mode]
    page.setParent(workspace.tabs.widget(index))
    workspace.pages[index] = page
    workspace._current_index = index
    workspace._current_page = page
    window.current_mode = mode
    return workspace


def test_home_and_all_platform_page_ids_are_routed_without_loading_pages(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    try:
        home = build_platform_context(window)
        assert home["platform_context"]["page_id"] == "home"
        assert window.simulation_workspace.pages == {}
        assert window.hardware_workspace.pages == {}

        cases = (
            ("simulation", 0, "simulation.fdidm"),
            ("simulation", 1, "simulation.ofdm"),
            ("simulation", 2, "simulation.otfs"),
            ("simulation", 3, "simulation.afdm"),
            ("simulation", 4, "simulation.compare"),
            ("hardware", 0, "hardware.fdidm"),
            ("hardware", 1, "hardware.link"),
        )
        for mode, index, expected_id in cases:
            page = _page(expected_id)
            _install_active_page(window, mode, index, page)
            context = build_platform_context(window)
            assert context["platform_context"]["page_id"] == expected_id
            assert expected_id in context["context_id"]
            assert context["chart_context"]["source"] == "current_page_charts"
    finally:
        window.close()


def test_active_page_context_does_not_create_other_pages_or_start_backends(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    try:
        window.open_workspace("simulation")
        active = window.simulation_workspace._current_page
        assert set(window.simulation_workspace.pages) == {0}
        assert window.hardware_workspace.pages == {}
        context = build_platform_context(window)
        assert context["platform_context"]["page_id"] == "simulation.fdidm"
        assert set(window.simulation_workspace.pages) == {0}
        assert window.hardware_workspace.pages == {}
        assert active is window.simulation_workspace._current_page
    finally:
        window.close()


def test_original_positive_ber_is_retained_on_log_plot_and_saved_result_config_wins(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    page = _page("OFDM")
    plot = pg.PlotWidget(title="BER vs Eb/N0")
    plot.setLabel("bottom", "Eb/N0", units="dB")
    plot.setLabel("left", "BER")
    plot.setLogMode(y=True)
    curve = plot.plot([0.0, 5.0, 10.0], [1e-1, 1e-3, 1e-5], name="measured BER")
    page.layout().addWidget(plot)
    page._study_config = {"snr_db": 8.0, "frames": 40}
    page._study_results = [{"axis_value": 8.0, "ber": 0.001}]
    page.snr_spin.setValue(20.0)
    _install_active_page(window, "simulation", 1, page)
    try:
        context = build_platform_context(window)
        chart = next(chart for chart in context["chart_context"]["charts"] if chart["title"] == "BER vs Eb/N0")
        series = next(series for series in chart["series"] if series["name"] == "measured BER")
        assert chart["log_axes"]["y"] is True
        assert series["y_min"] == pytest.approx(1e-5)
        assert series["samples"][1][1] == pytest.approx(1e-3)
        assert context["platform_context"]["result_config"] == {"snr_db": 8.0, "frames": 40}
        assert any(item["attr_name"] == "snr_spin" and item["value"] == 20.0 for item in context["platform_context"]["controls"]["parameters"])
        json.dumps(context, allow_nan=False)
    finally:
        window.close()


def test_context_survives_home_and_revisit_with_bounded_cached_results(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    page = _page("Compare")
    page._live_config = {"seed": 42, "snr_db": 12.0}
    page._has_live_result = True
    page._last_live_snapshot = {"left": {"frames": 5, "ber": 0.0}, "raw_iq": [1, 2, 3]}
    _install_active_page(window, "simulation", 4, page)
    try:
        before = build_platform_context(window)
        window.show_home()
        assert build_platform_context(window)["platform_context"]["page_id"] == "home"
        window.current_mode = "simulation"
        window.simulation_workspace._current_page = page
        window.simulation_workspace._current_index = 4
        after = build_platform_context(window)
        assert before["platform_context"]["result_config"] == after["platform_context"]["result_config"]
        assert "raw_iq" not in json.dumps(after, ensure_ascii=True).lower()
        assert len(after["platform_context"]["cached_results"]) <= 12
        json.dumps(after, allow_nan=False)
    finally:
        window.close()


def test_image_context_is_bounded_and_uses_actual_cached_cells(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    page = _page("OTFS")
    plot = pg.PlotWidget(title="Delay Doppler")
    page.layout().addWidget(plot)
    page.dd_image = pg.ImageItem(axisOrder="row-major")
    page.dd_image.setImage(np.array([[0.0, -5.0, -10.0], [-2.0, -1.0, -8.0]]))
    plot.addItem(page.dd_image)
    _install_active_page(window, "simulation", 2, page)
    try:
        context = build_platform_context(window)
        image_chart = next(chart for chart in context["chart_context"]["charts"] if "image" in chart)
        image = image_chart["image"]
        assert image["shape"] == [2, 3]
        assert image["finite_cells"] == 6
        assert image["max"] == pytest.approx(0.0)
        assert len(image["samples"]) <= 40
        assert context["platform_context"]["has_results"] is True
        json.dumps(context, allow_nan=False)
    finally:
        window.close()


def test_unsaved_editable_live_config_is_not_reported_as_result_config(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    page = _page("OTFS")
    page._study_config = {"frames": 99}
    page._study_results = []
    page._live_config = {"snr_db": 3.0}
    page._last_live_snapshot = {}
    _install_active_page(window, "simulation", 2, page)
    try:
        context = build_platform_context(window)
        assert context["platform_context"]["result_config"] is None
        assert context["platform_context"]["result_configs"] == {}
        assert context["platform_context"]["has_results"] is False
    finally:
        window.close()


def test_compare_scan_subview_selects_scan_config_and_marks_wilson_reference(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    page = _page("Compare")
    page.tabs = QTabWidget(page)
    page.tabs.addTab(QWidget(), "实时对比")
    page.tabs.addTab(QWidget(), "自动扫描")
    page.tabs.setCurrentIndex(1)
    page._has_live_result = True
    page._live_config = {"source": "live"}
    page._last_live_snapshot = {"left": {"frames": 2}}
    scan = {"config": {"source": "scan"}, "cfo": {"OFDM": {"x": [0.0], "ber": [0.0]}}}
    page._scan_snapshot = lambda: scan
    page.scan_cfo_plot = pg.PlotWidget(title="BER vs CFO")
    page.scan_cfo_plot.ofdm_zero_curve = page.scan_cfo_plot.plot([0.0], [0.0038])
    page.scan_cfo_plot.ofdm_zero_curve.hide()
    page.scan_cfo_plot.decision_curve = page.scan_cfo_plot.plot([0.0], [0.1], name="decision EVM")
    page.layout().addWidget(page.scan_cfo_plot)
    _install_active_page(window, "simulation", 4, page)
    try:
        context = build_platform_context(window)
        assert "自动扫描" in context["context_id"]
        assert "自动扫描" in context["chart_context"]["selected_tab"]
        assert context["platform_context"]["result_config"] == {"source": "scan"}
        assert context["platform_context"]["result_configs"] == {"live": {"source": "live"}, "scan": {"source": "scan"}}
        chart = next(chart for chart in context["chart_context"]["charts"] if chart["title"] == "BER vs CFO")
        by_name = {series["name"]: series for series in chart["series"]}
        zero = next(series for series in chart["series"] if series["attr_name"].endswith("ofdm_zero_curve"))
        assert zero["kind"] == "reference"
        assert by_name["decision EVM"]["kind"] == "measured"
        assert "visible" in zero
        json.dumps(context, allow_nan=False)
    finally:
        window.close()


def test_real_pages_snapshot_without_starting_backends(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    try:
        expected = []
        for mode, count in (("simulation", 5), ("hardware", 2)):
            window.open_workspace(mode)
            workspace = window.workspaces[mode]
            for index in range(count):
                workspace.tabs.setCurrentIndex(index)
                app.processEvents()
                context = build_platform_context(window)
                expected.append(context["platform_context"]["page_id"])
                assert context["platform_context"]["guide"]["workflows"]
                assert context["platform_context"]["running"] is False
                json.dumps(context, allow_nan=False)
        window.open_workspace("simulation")
        compare = window.workspaces["simulation"]
        compare.tabs.setCurrentIndex(4)
        app.processEvents()
        compare.pages[4].tabs.setCurrentIndex(1)
        app.processEvents()
        scan_context = build_platform_context(window)
        assert "自动扫描" in scan_context["context_id"]
        assert scan_context["chart_context"]["selected_tab"].startswith("自动扫描")
        assert len(set(expected)) == 7
    finally:
        window.close()


@pytest.mark.parametrize("axis", ["cfo", "doppler"])
@pytest.mark.parametrize("coordinates", [[], [0.0], [0.0, 100.0]])
def test_scan_numpy_coordinates_use_point_count_instead_of_truth_value(app, axis, coordinates):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    page = _page("Compare")
    page._scan_results = {
        "config": {"source": "scan"},
        axis: {"OFDM": {"x": np.asarray(coordinates), "ber": np.zeros(len(coordinates))}},
    }
    _install_active_page(window, "simulation", 4, page)
    try:
        context = build_platform_context(window)
        platform = context["platform_context"]
        assert platform["has_results"] is bool(coordinates)
        assert platform["result_config"] == ({"source": "scan"} if coordinates else None)
        assert bool(platform["cached_results"]) is bool(coordinates)
        json.dumps(context, allow_nan=False)
    finally:
        window.close()


def test_real_multi_point_scan_results_can_open_the_assistant(app):
    from waveform_sim.ui.compare_workers import _ScanWorker
    from waveform_sim.ui.main_window import MainWindow

    window = MainWindow()
    try:
        window.open_workspace("simulation")
        window.simulation_workspace.tabs.setCurrentIndex(4)
        page = window.simulation_workspace.pages[4]
        params = dict(snr_db=12.0, mod_order="QPSK", frames=1, seed=42,
                      receiver_mode="full_mmse", cfo_axis=np.array([0.0, 100.0]),
                      doppler_axis=np.array([0.0]), fixed_cfo=0.0, fixed_doppler=0.0)
        _ScanWorker(page._scan_results, page._scan_lock, threading.Event(), params).run()
        assert page._scan_results["done"] and not page._scan_results["error"]
        assert isinstance(page._scan_results["cfo"]["OFDM"]["x"], np.ndarray)
        page._refresh_scan_plots()
        page.tabs.setCurrentIndex(1)

        dialog = window.ai_assistant.open()
        platform = dialog._platform_context["platform_context"]
        assert platform["has_results"] is True
        assert platform["result_config"]["frames"] == 1
        assert platform["result_configs"]["scan"]["cfo_axis"]["array_shape"] == [2]
        assert dialog._platform_context["chart_context"]["has_data"] is True
        json.dumps(dialog._platform_context, allow_nan=False)
    finally:
        window.close()


def test_fresh_simulation_pages_have_no_experimental_results(app):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    try:
        window.open_workspace("simulation")
        for index in range(5):
            window.simulation_workspace.tabs.setCurrentIndex(index)
            context = build_platform_context(window)
            assert context["platform_context"]["running"] is False
            assert context["platform_context"]["has_results"] is False
            assert context["chart_context"]["has_data"] is False
            if index == 1:
                profile = next(series for chart in context["chart_context"]["charts"]
                               for series in chart["series"] if series["attr_name"] == "channel_scatter")
                assert profile["finite_points"] > 0
                assert profile["kind"] == "reference"
        assert window.hardware_workspace.pages == {}
    finally:
        window.close()


def test_fresh_ofdm_result_shortcut_stays_local_with_static_profile(app):
    from waveform_sim.ui.main_window import MainWindow

    window = MainWindow()
    config_calls = []
    try:
        window.open_workspace("simulation")
        window.simulation_workspace.tabs.setCurrentIndex(1)
        dialog = window.ai_assistant.open()
        dialog._config_provider = lambda: config_calls.append(True)
        dialog.quick_buttons[1].click()
        assert config_calls == []
        assert dialog.messages[-1] == {"role": "assistant", "content": "当前还没有可解释的结果图，请先运行测试。"}
        assert dialog._analysis_active is False
    finally:
        window.close()


@pytest.mark.parametrize("source", ["study", "live"])
def test_zero_error_results_keep_their_chart_analysis_evidence(app, source):
    from waveform_sim.ui.main_window import MainWindow
    from waveform_sim.ui.platform_ai_context import build_platform_context

    window = MainWindow()
    page = _page("OFDM")
    plot = pg.PlotWidget(title="Zero-error BER")
    page.layout().addWidget(plot)
    page.zero_curve = plot.plot([0.0], [0.0038], name="Wilson upper bound")
    if source == "study":
        page._study_results = [{"ber": 0.0, "errors": 0, "bits": 1000}]
        page._study_config = {"frames": 10}
    else:
        page._last_live_snapshot = {"cumulative_bits": 1000, "cumulative_ber": 0.0}
        page._live_config = {"frames": 10}
    _install_active_page(window, "simulation", 1, page)
    try:
        context = build_platform_context(window)
        assert context["chart_context"]["charts"][0]["series"][0]["kind"] == "reference"
        assert context["platform_context"]["has_results"] is True
        assert context["platform_context"]["result_config"] == {"frames": 10}
        assert context["chart_context"]["has_data"] is True
    finally:
        window.close()


def test_real_ofdm_zero_error_live_result_keeps_run_config_after_stop_and_edits(app, monkeypatch):
    from waveform_sim.ui.main_window import MainWindow

    window = MainWindow()
    runner = None
    try:
        window.simulation_workspace.tabs.setCurrentIndex(1)
        window.open_workspace("simulation")
        page = window.simulation_workspace.pages[1]
        page.preset_combo.setCurrentIndex(page.preset_combo.findData("awgn"))
        page.fft_combo.setCurrentIndex(page.fft_combo.findData(64))
        page.velocity_spin.setValue(0.0)
        page.snr_spin.setValue(50.0)
        page.seed_spin.setValue(42)
        page._on_start_clicked()
        runner = page.tb
        assert runner is not None
        run_config = asdict(runner.config)

        deadline = time.monotonic() + 3.0
        while runner.snapshot().get("frames", 0) < 1:
            assert time.monotonic() < deadline, "OFDM did not publish a complete numerical frame"
            QTest.qWait(10)
        assert page._on_stop_clicked()
        assert page.tb is None and not runner._thread.is_alive()
        page.snr_spin.setValue(5.0)
        page.seed_spin.setValue(987)

        context = window.ai_assistant.snapshot()
        platform = context["platform_context"]
        assert platform["running"] is False
        assert platform["has_results"] is True
        assert platform["result_config"] == run_config
        assert platform["result_configs"]["live"] == run_config
        live = next(result["value"] for result in platform["cached_results"] if result["name"] == "live")
        assert live["frames"] >= 1 and live["cumulative_bits"] > 0
        assert live["cumulative_errors"] == 0 and live["cumulative_ber"] == 0.0
        edited = {item["attr_name"]: item["value"] for item in platform["controls"]["parameters"]}
        assert edited["snr_spin"] == 5.0 and edited["seed_spin"] == 987
        zero = next(series for chart in context["chart_context"]["charts"]
                    for series in chart["series"] if series["attr_name"] == "live_zero_curve")
        assert zero["kind"] == "reference" and zero["finite_points"] >= 1
        assert zero["y_min"] > 0.0
        assert context["chart_context"]["has_data"] is True
        json.dumps(context, allow_nan=False)

        # A new run has no result until its first complete frame. Old plots must
        # not survive with their original configuration ownership discarded.
        class PendingRunner:
            def __init__(self, config):
                self.config = config

            def start(self):
                pass

            def stop(self):
                pass

            def wait(self, timeout=None):
                pass

            def snapshot(self):
                return {}

        monkeypatch.setattr("waveform_sim.ui.ofdm_tab.OfdmNtnRunner", PendingRunner)
        page._on_start_clicked()
        pending = window.ai_assistant.snapshot()
        assert pending["platform_context"]["running"] is True
        assert pending["platform_context"]["has_results"] is False
        assert pending["platform_context"]["result_config"] is None
        assert pending["chart_context"]["has_data"] is False
    finally:
        try:
            if runner is not None:
                runner.stop()
                runner.wait(timeout=3.0)
        finally:
            window.close()
