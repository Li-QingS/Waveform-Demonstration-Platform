"""Shared software-page experiments, replay and run ownership through Qt."""
import os
import json
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from waveform_sim.simulation import dynamic_waveform_compare as experiment
from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNConfig, DynamicNTNRunContext
from waveform_sim.ui import dynamic_ntn_widgets
from waveform_sim.ui.afdm_tab import AfdmTab
from waveform_sim.ui.dynamic_ntn_widgets import DynamicNTNExperimentPanel
from waveform_sim.ui.fdidm_tab import FDIDMTab
from waveform_sim.ui.ofdm_tab import OfdmTab
from waveform_sim.ui.otfs_tab import OTFSTab
from waveform_sim.ui.waveform_compare_tab import WaveformCompareTab


PAGE_CLASSES = (FDIDMTab, OfdmTab, OTFSTab, AfdmTab, WaveformCompareTab)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def tabs(page):
    return page.tabs if isinstance(page, WaveformCompareTab) else page.plot_tabs


def activate(page):
    panel = page.dynamic_ntn_panel
    # These tests exercise the original pass-frame/replay contract. The
    # comparison's new stress default has its own resource/CSI tests.
    if isinstance(page, WaveformCompareTab) and panel.runner is None and panel.loaded_context is None:
        panel.preset_combo.setCurrentIndex(panel.preset_combo.findData("baseline"))
        panel._apply_research_preset()
    tabs(page).setCurrentWidget(panel)
    return panel


def wait_until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Dynamic NTN worker did not finish"
        QTest.qWait(10)


def cleanup(page, app):
    page.suspend_tasks()
    assert page.close()
    page.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


@pytest.mark.parametrize("page_class", PAGE_CLASSES)
def test_every_page_runs_real_finite_windows_and_keeps_static_results(app, page_class, tmp_path):
    page = page_class()
    try:
        panel = activate(page)
        assert type(panel) is DynamicNTNExperimentPanel and panel.is_active()
        assert not page.live_runner.is_running() if isinstance(page, WaveformCompareTab) else page.tb is None
        if not isinstance(page, WaveformCompareTab):
            assert page.controls_panel.isHidden()
        panel.duration_spin.setValue(.0006)
        panel.windows_spin.setValue(2)
        panel.snr_edit.setText("8, 16")
        assert panel.start(), panel.status_label.text()
        assert not panel.start()  # Never replace an existing worker.
        wait_until(lambda: not panel.is_running())
        panel.refresh()
        snapshot = panel.snapshot()
        assert snapshot["status"] == "completed", snapshot["error"]
        assert len(snapshot["windows"]) == 4
        assert panel.metrics_table.rowCount() == len(panel.waveforms)
        assert panel.ai_context()["has_results"] and panel.last_result
        assert panel.export_results(tmp_path / "run.json")
        assert panel.export_results(tmp_path / "run.csv")
        for row in snapshot["windows"]:
            for metrics in row["waveforms"].values():
                assert metrics["ser"] == metrics["symbol_errors"] / metrics["total_symbols"]
                assert metrics["total_symbols"] > 0 and metrics["sample_count"] > 0
        trace = snapshot["channel_trace"]
        np.testing.assert_allclose(panel.gain_curves[0].xData, trace["times_s"])
        np.testing.assert_allclose(panel.gain_curves[0].yData,
                                   10*np.log10(np.maximum(trace["equivalent_channel_power"], 1e-30)))
        np.testing.assert_allclose([line.value() for line in panel.stage_lines], [40, 60])
        previous = panel.runner
        tabs(page).setCurrentIndex(0)
        assert not panel.is_active() and not panel.is_running()
        assert panel.runner is previous and panel.ai_context()["has_results"]
        if not isinstance(page, WaveformCompareTab):
            assert not page.controls_panel.isHidden()
        tabs(page).setCurrentWidget(panel)
        assert panel.runner is previous and not panel.is_running()
        assert panel.reset() and not panel.ai_context()["has_results"]
    finally:
        cleanup(page, app)


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_cross_page_import_replays_exact_short_context_without_resampling(app, tmp_path, suffix):
    source = OfdmTab()
    targets = []
    try:
        panel = activate(source)
        panel.duration_spin.setValue(512 / 960000)
        panel.windows_spin.setValue(2)
        assert panel.start(), panel.status_label.text()
        wait_until(lambda: not panel.is_running())
        panel.refresh()
        path = tmp_path / ("trajectory" + suffix)
        assert panel.export_results(path)
        context = panel.runner.context
        times = np.linspace(0, context.config.duration_s, 17)
        expected = context.state_at(times)
        for page_class in (OTFSTab, AfdmTab, FDIDMTab, WaveformCompareTab):
            page = page_class()
            targets.append(page)
            target = activate(page)
            target.fs_spin.setValue(1920)
            target.duration_spin.setValue(.02)
            assert target.load_trajectory(path)
            assert target.collect_configs()[0] is target.loaded_context.config
            assert target.loaded_context.config == context.config
            assert not target.fs_spin.isEnabled() and not target.duration_spin.isEnabled()
            assert not target.seed_spin.isEnabled()
            actual = target.loaded_context.state_at(times)
            for name in ("times_s", "pass_progress", "stage", "path_gains", "orbital_doppler_hz",
                         "residual_cfo_hz", "doppler_spread_hz", "path_loss_db", "large_scale_gain",
                         "delays_s", "powers_linear"):
                np.testing.assert_array_equal(actual[name], expected[name])
            target.windows_spin.setValue(2)
            assert target.start(), target.status_label.text()
            wait_until(lambda: not target.is_running())
            target.refresh()
            assert target.snapshot()["status"] == "completed"
            assert target.snapshot()["channel_config"] == panel.snapshot()["channel_config"]
            assert target.reset() and target.fs_spin.isEnabled() and target.duration_spin.isEnabled()
    finally:
        for page in targets:
            cleanup(page, app)
        cleanup(source, app)


@pytest.mark.parametrize("page_class", [OfdmTab, WaveformCompareTab])
def test_stop_timeout_retains_owner_and_rolls_back_navigation(app, monkeypatch, page_class):
    entered, release = threading.Event(), threading.Event()
    original = experiment.simulate_dynamic_frame

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(experiment, "simulate_dynamic_frame", blocked)
    page = page_class()
    panel = activate(page)
    try:
        panel.duration_spin.setValue(.0006)
        panel.windows_spin.setValue(2)
        assert panel.start()
        wait_until(entered.is_set)
        owner = panel.runner
        assert not panel.stop()
        assert panel.runner is owner and owner.is_alive()
        assert not panel.start() and not panel.reset()
        with pytest.raises(TimeoutError):
            page.suspend_tasks()
        tabs(page).setCurrentIndex(0)
        assert tabs(page).currentWidget() is panel
        assert page.close() is False
        assert not panel.start_button.isEnabled()
    finally:
        release.set()
        wait_until(lambda: not panel.is_running())
        panel.refresh()
        assert panel.snapshot()["status"] == "cancelled"
        cleanup(page, app)


def test_invalid_parameters_and_failed_start_keep_previous_results(app, monkeypatch):
    panel = DynamicNTNExperimentPanel(("OFDM",))
    try:
        panel.duration_spin.setValue(.0006)
        panel.windows_spin.setValue(2)
        assert panel.start()
        wait_until(lambda: not panel.is_running())
        panel.refresh()
        owner, result = panel.runner, panel.last_result
        panel.knots_edit.setText("invalid")
        panel.profile_combo.setCurrentIndex(0)  # Qt callback must contain invalid input.
        assert not panel.start()
        assert panel.runner is owner and panel.last_result is result
        panel.knots_edit.setText("0, .5, 1")
        panel.spread_edit.setText("100,100,100")

        class BrokenRunner(experiment.DynamicNTNRunner):
            def start(self):
                raise RuntimeError("thread start failed")

        monkeypatch.setattr(dynamic_ntn_widgets, "DynamicNTNRunner", BrokenRunner)
        assert not panel.start()
        assert panel.runner is owner and panel.last_result is result
        assert "thread start failed" in panel.status_label.text()
        assert panel.start_button.isEnabled()
    finally:
        panel.stop()
        panel.close()


def test_worker_error_can_be_reset_and_restarted(app, monkeypatch):
    panel = DynamicNTNExperimentPanel(("OFDM",))
    try:
        panel.duration_spin.setValue(.0006)
        panel.windows_spin.setValue(2)
        original = experiment.simulate_dynamic_frame
        monkeypatch.setattr(experiment, "simulate_dynamic_frame",
                            lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad frame")))
        assert panel.start()
        wait_until(lambda: not panel.is_running())
        panel.refresh()
        assert panel.snapshot()["status"] == "error" and "bad frame" in panel.status_label.text()
        assert panel.start_button.isEnabled() and not panel.export_button.isEnabled()
        assert panel.reset()
        monkeypatch.setattr(experiment, "simulate_dynamic_frame", original)
        assert panel.start()
        wait_until(lambda: not panel.is_running())
        panel.refresh()
        assert panel.snapshot()["status"] == "completed" and panel.last_result
    finally:
        panel.stop()
        panel.close()


def test_delay_image_combines_coincident_paths_coherently(app):
    panel = DynamicNTNExperimentPanel(("OFDM",))
    try:
        trace = {"pass_progress": [0, 1], "times_s": [0, .02],
                 "orbital_doppler_hz": [1, -1], "residual_cfo_hz": [0, 0],
                 "doppler_spread_hz": [2, 2], "path_loss_db": [1, 1],
                 "path_gains": {"real": [[1, -1], [1, -1]], "imag": [[0, 0], [0, 0]]},
                 "delays_s": [0, 0], "equivalent_channel_power": [0, 0]}
        panel._render_channel(trace)
        assert np.max(panel.channel_image.image) == -120  # Destructive interference.
        np.testing.assert_array_equal(panel.gain_curves[0].xData, [0, .02])
    finally:
        panel.close()


def test_fdidm_repeated_suspend_keeps_pending_static_refresh(app):
    page = FDIDMTab()
    try:
        page._last_search_result = {"existing": True}
        page._initial_refresh_timer.stop()
        page._auto_refresh_timer.start()
        activate(page)
        assert page._refresh_on_resume
        page.suspend_tasks()  # Starting a dynamic run suspends the same page again.
        assert page._refresh_on_resume
        tabs(page).setCurrentIndex(0)
        assert page._auto_refresh_timer.isActive()
    finally:
        cleanup(page, app)


def test_new_import_replaces_result_ownership_only_after_success(app, tmp_path):
    panel = DynamicNTNExperimentPanel(("OFDM",))
    try:
        panel.duration_spin.setValue(.0006)
        panel.windows_spin.setValue(2)
        assert panel.start()
        wait_until(lambda: not panel.is_running())
        panel.refresh()
        owner = panel.runner
        invalid = tmp_path / "invalid.json"
        invalid.write_text("not json", encoding="utf-8")
        assert not panel.load_trajectory(invalid)
        assert panel.runner is owner and panel.ai_context()["has_results"]
        context = DynamicNTNRunContext.create(DynamicNTNConfig(duration_s=.0006, seed=123))
        path = tmp_path / "other.json"
        path.write_text(json.dumps(context.export_trajectory()), encoding="utf-8")
        assert panel.load_trajectory(path)
        assert panel.runner is None and panel.last_result is None
        assert not panel.ai_context()["has_results"] and not panel.export_button.isEnabled()
        assert panel.metrics_table.rowCount() == 0
        assert not panel.export_results(tmp_path / "stale.json")
        assert panel.start()
        wait_until(lambda: not panel.is_running())
        panel.refresh()
        assert panel.snapshot()["trajectory_id"] == context.trajectory_id
        assert panel.snapshot()["trajectory_id"] != owner.snapshot()["trajectory_id"]
    finally:
        panel.stop()
        panel.close()
