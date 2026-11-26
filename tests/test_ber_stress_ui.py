"""A comparison view must identify its metric, scenario and pooled evidence."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from waveform_sim.ui.dynamic_ntn_widgets import DynamicNTNExperimentPanel
from waveform_sim.simulation.dynamic_waveform_compare import DynamicNTNRunner


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(app):
    panel = DynamicNTNExperimentPanel(("OFDM", "OTFS", "AFDM"))
    yield panel
    panel.stop(strict=True)
    panel.close()
    panel.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_comparison_default_is_a_labeled_ber_stress_experiment(app):
    panel = DynamicNTNExperimentPanel(("OFDM", "OTFS", "AFDM"), default_scenario="increasing_dynamics")
    try:
        channel, link, experiment = panel.collect_configs()
        assert experiment.scenario == "increasing_dynamics"
        assert panel.metric_combo.currentData() == "ber"
        assert panel.source_combo.currentData() == "aggregate"
        assert link.receiver_mode == "domain_budget" and link.csi_mode == "pilot_tracking"
        assert link.receiver_row_budget == 9 and link.receiver_iterations == 8 and link.pilot_blocks == 3
        assert link.fft_len == 64 and link.n_slots == 12 and link.cp_len == 8
        assert channel.sample_rate_hz == 960000
        assert link.ebn0_db == 12.0
        assert experiment.ebn0_db_values == (24.0,)
        assert experiment.window_count == 31 and experiment.repetitions == 8
        assert channel.profile == "NTN-TDLA100-200"
        assert list(panel._phase_layers[0][2][i].toPlainText() for i in range(3)) == ["低动态", "中动态", "高动态"]
        assert not panel.closest_line.isVisible()
        assert "BER" in panel.ser_plot.getAxis("left").labelText
    finally:
        panel.close()
        panel.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


def test_tracking_pilots_follow_data_span_and_allow_a_manual_larger_budget(panel):
    panel.csi_combo.setCurrentIndex(panel.csi_combo.findData("pilot_tracking"))
    assert panel.pilot_blocks_spin.value() == 3
    panel.slots_spin.setValue(7)
    assert panel.pilot_blocks_spin.value() == 5
    panel.slots_spin.setValue(4)
    assert panel.pilot_blocks_spin.value() == 3
    panel.pilot_blocks_spin.setValue(9)
    assert panel.collect_configs()[1].pilot_blocks == 9
    assert "9" in panel.configuration_label.text()


def test_tracking_recommendation_does_not_change_pilot_controls_while_running(panel, monkeypatch):
    panel.csi_combo.setCurrentIndex(panel.csi_combo.findData("pilot_tracking"))
    panel.pilot_blocks_spin.setValue(7)
    monkeypatch.setattr(panel, "is_running", lambda: True)
    panel.slots_spin.setValue(7)
    assert panel.pilot_blocks_spin.value() == 7


def test_switching_metric_renders_actual_bit_counts_and_keeps_zero_marker(panel):
    panel.duration_spin.setValue(6 * 128 / 960000)
    panel.windows_spin.setValue(2)
    panel.snr_edit.setText("8")
    assert panel.start()
    deadline = time.monotonic() + 12
    while panel.is_running():
        assert time.monotonic() < deadline
        QTest.qWait(10)
    panel.refresh()
    windows = panel.snapshot()["windows"]
    panel.metric_combo.setCurrentIndex(panel.metric_combo.findData("ber"))
    for name in panel.waveforms:
        expected = np.asarray([w["waveforms"][name]["bit_errors"] / w["waveforms"][name]["total_bits"] for w in windows])
        observed = panel.ser_curves[name].yData
        if np.any(expected > 0):
            np.testing.assert_allclose(observed[expected > 0], expected[expected > 0])
        np.testing.assert_array_equal(panel.zero_curves[name].xData, [100*w["progress_end"] for w, value in zip(windows, expected) if value == 0])
    assert "BER" in panel.ser_plot.getAxis("left").labelText
    assert panel.ai_context()["metric"] == "ber"


def test_raw_windows_keep_a_separate_five_window_median_trend(panel):
    panel.duration_spin.setValue(6 * 128 / 960000)
    panel.windows_spin.setValue(6)
    panel.snr_edit.setText("8")
    assert panel.start()
    deadline = time.monotonic() + 12
    while panel.is_running():
        assert time.monotonic() < deadline
        QTest.qWait(10)
    panel.refresh()
    for name in panel.waveforms:
        raw = panel.ser_curves[name]
        trend = panel.trend_curves[name]
        assert raw.xData is not None and trend.xData is not None
        assert len(raw.xData) == len(trend.xData) == 6
        assert np.all(np.isfinite(trend.yData))
    assert "中位趋势" in panel.zero_note.text()


@pytest.mark.parametrize("preset,m,t,cp,pilots", [("stress", 64, 12, 8, 3), ("stress_resolved", 256, 4, 16, 3)])
def test_stress_presets_preserve_four_complete_frames_per_window_after_ui_rounding(panel, preset, m, t, cp, pilots):
    panel.preset_combo.setCurrentIndex(panel.preset_combo.findData(preset))
    panel._apply_research_preset()
    channel, link, experiment = panel.collect_configs()
    job = DynamicNTNRunner(channel_config=channel, waveform_config=link, experiment_config=experiment)
    assert link.fft_len == m and link.n_slots == t and link.cp_len == cp and link.pilot_blocks == pilots
    assert channel.sample_rate_hz == m * 15000
    assert job.frame_count == experiment.window_count * 4 == 124


def test_aggregate_view_uses_pooled_counts_in_plot_table_and_ai(panel):
    panel.duration_spin.setValue(256 / 960000)
    panel.windows_spin.setValue(2)
    panel.repetitions_spin.setValue(2)
    panel.snr_edit.setText("8")
    assert panel.start()
    deadline = time.monotonic() + 12
    while panel.is_running():
        assert time.monotonic() < deadline
        QTest.qWait(10)
    panel.refresh()
    panel.metric_combo.setCurrentIndex(panel.metric_combo.findData("ber"))
    panel.source_combo.setCurrentIndex(panel.source_combo.findData("aggregate"))
    snapshot = panel.snapshot()
    assert len(snapshot["progress_summary"]) == 2
    selected = panel.ai_context()["selected_window"]
    assert selected["scope"] == "independent_trajectory_aggregate"
    assert selected["trajectory_count"] == 2
    assert "trajectory_id" not in selected
    assert panel.ai_context()["curve_source"] == "aggregate"
    for index, name in enumerate(panel.waveforms):
        raw = [w["waveforms"][name] for w in snapshot["windows"] if w["window_index"] == selected["window_index"]]
        assert selected["waveforms"][name]["bit_errors"] == sum(w["bit_errors"] for w in raw)
        assert selected["waveforms"][name]["total_bits"] == sum(w["total_bits"] for w in raw)
        assert panel.metrics_table.item(index, 5).text() == f'{sum(w["bit_errors"] for w in raw)}/{sum(w["total_bits"] for w in raw)}'
    assert "示例" in panel.inspection_label.text()
    # A partially published trajectory has real raw windows, but still has no
    # formal independent-trajectory curve for the selected aggregate view.
    panel.runner = None
    panel._snapshot = {**snapshot, "windows": snapshot["windows"][:1], "progress_summary": []}
    panel._render_windows(panel.snapshot())
    assert panel.ai_context()["selected_window"] is None
    assert not panel.ai_context()["has_results"]
