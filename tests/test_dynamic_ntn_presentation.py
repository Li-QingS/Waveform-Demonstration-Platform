"""Visible phase/replay presentation must stay tied to the selected experiment."""
import copy
import json
import os
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QVBoxLayout, QWidget

from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNConfig, DynamicNTNRunContext, DynamicNTNChannel
from waveform_sim.ui.dynamic_ntn_widgets import DynamicNTNExperimentPanel, STAGE_NAMES
from waveform_sim.ui.platform_ai_context import build_platform_context


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def view(app):
    page = QWidget()
    layout = QVBoxLayout(page)
    panel = DynamicNTNExperimentPanel(("OFDM", "OTFS", "AFDM"), page, active_view=lambda: True)
    page.dynamic_ntn_panel = panel
    layout.addWidget(panel)
    page.resize(1400, 900)
    panel.duration_spin.setValue(.0016)  # Twelve complete default-resource frames.
    panel.windows_spin.setValue(3)
    yield page, panel
    panel.stop(strict=True)
    page.close()
    page.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def run(panel):
    assert panel.start(), panel.status_label.text()
    deadline = time.monotonic() + 15
    while panel.is_running():
        assert time.monotonic() < deadline, "Dynamic presentation run timed out"
        QTest.qWait(10)
    panel.refresh()
    result = panel.snapshot()
    assert result["status"] == "completed", result["error"]
    return result


def context_for(page):
    workspace = SimpleNamespace(_current_page=page, _current_index=4)
    window = SimpleNamespace(current_mode="simulation", workspaces={"simulation": workspace})
    return build_platform_context(window)["platform_context"]


def select_group(panel, repetition, snr):
    panel.follow_check.setChecked(False)
    index = next((i for i in range(panel.group_combo.count())
                  if panel.group_combo.itemData(i) == (repetition, float(snr))), -1)
    assert index >= 0
    panel.group_combo.setCurrentIndex(index)
    panel.window_slider.setValue(0)


def test_custom_phase_marker_and_closest_reference_follow_frozen_and_imported_config(view, tmp_path):
    _, panel = view
    panel.knots_edit.setText("0, .3, 1")
    panel.radial_edit.setText("1, 0, -1")
    panel.bounds_edit.setText(".2, .7")
    run(panel)
    np.testing.assert_allclose([line.value() for line in panel.stage_lines], [20, 70])
    assert panel.closest_line.value() == pytest.approx(30)
    for _, regions, labels, closest, _ in panel._phase_layers:
        assert closest.value() == pytest.approx(30)
        assert [region.getRegion() for region in regions] == [(0, 20), (20, 70), (70, 100)]
        assert [label.toPlainText() for label in labels] == list(STAGE_NAMES)
    # Editing controls after completion must not relabel the frozen run.
    panel.bounds_edit.setText(".4, .6")
    panel.radial_edit.setText("1, -1, -1")
    panel.refresh()
    np.testing.assert_allclose([line.value() for line in panel.stage_lines], [20, 70])
    assert panel.closest_line.value() == pytest.approx(30)
    imported = DynamicNTNRunContext.create(DynamicNTNConfig(duration_s=.0016,
        progress_knots=(0, .7, 1), radial_projection_values=(1, 0, -1), stage_bounds=(.6, .9)))
    path = tmp_path / "other_stage.json"
    path.write_text(json.dumps(imported.export_trajectory()), encoding="utf-8")
    assert panel.load_trajectory(path)
    np.testing.assert_allclose([line.value() for line in panel.stage_lines], [60, 90])
    assert panel.closest_line.value() == pytest.approx(70)
    assert "60" in panel.phase_label.text() and "90" in panel.phase_label.text()


def test_replay_slider_and_group_selection_bind_metrics_cursor_channel_and_ai(view):
    page, panel = view
    panel.snr_edit.setText("8, 16")
    panel.repetitions_spin.setValue(2)
    snapshot = run(panel)
    assert panel.group_combo.count() == 4
    last = snapshot["windows"][-1]
    assert panel.ai_context()["selected_window"] == last
    for repetition, snr in ((0, 8), (0, 16), (1, 8)):
        select_group(panel, repetition, snr)
        expected = next(w for w in snapshot["windows"] if (w["repetition"], w["ebn0_db"]) == (repetition, snr))
        assert not panel.follow_check.isChecked()
        assert panel.ai_context()["selected_window"] == expected
        midpoint = (expected["progress_start"] + expected["progress_end"]) / 2
        assert panel.progress_cursor.value() == pytest.approx(100 * midpoint)
        assert panel.pass_progress_bar.value() == round(1000 * midpoint)
        for _, _, _, _, cursor in panel._phase_layers:
            assert cursor.value() == pytest.approx(100 * midpoint)
        for row, name in enumerate(panel.waveforms):
            values = expected["waveforms"][name]
            assert panel.metrics_table.item(row, 1).text() == f"{values['ser']:.4g}"
            assert panel.metrics_table.item(row, 4).text() == f"{values['symbol_errors']}/{values['total_symbols']}"
        assert expected["trajectory_id"] in panel.trajectory_label.text()
        # A prior repetition has different fading: its actual gain plot must be
        # replaced along with its metrics, rather than retaining the last run.
        trajectory = panel.last_result["trajectories"][repetition]
        ctx = DynamicNTNRunContext.from_trajectory(trajectory)
        times = np.asarray(panel.gain_curves[0].xData)
        gains = ctx.state_at(times)["path_gains"]
        channel = DynamicNTNChannel(ctx)
        impulse = np.zeros((len(times), channel.max_delay_samples + 1), complex)
        for path, (delay, kernel) in enumerate(zip(channel.integer_delays, channel.path_kernels)):
            impulse[:, delay:delay + len(kernel)] += gains[:, path, None] * kernel
        expected_power = 10*np.log10(np.maximum(np.sum(np.abs(impulse)**2, axis=1), 1e-30))
        np.testing.assert_allclose(panel.gain_curves[0].yData, expected_power, atol=1e-12)
        ai = context_for(page)
        assert ai["displayed_metrics"]["window_index"] == expected["window_index"]
        assert ai["displayed_metrics"]["ebn0_db"] == snr
        assert ai["displayed_metrics"]["repetition"] == repetition
        assert ai["displayed_metrics"]["trajectory_id"] == expected["trajectory_id"]


def test_phase_table_displays_all_published_raw_counts_of_selected_group(view):
    _, panel = view
    panel.bounds_edit.setText(".25, .75")
    panel.windows_spin.setValue(2)  # Both windows cross one phase boundary.
    panel.snr_edit.setText("6, 14")
    snapshot = run(panel)
    for snr in (6., 14.):
        select_group(panel, 0, snr)
        summaries = [r for r in snapshot["phase_summary"] if r["repetition"] == 0 and r["ebn0_db"] == snr]
        assert len(summaries) == 3
        assert [r["frames"] for r in summaries] == [3, 6, 3]
        assert panel.phase_table.rowCount() == 9
        shown = {(panel.phase_table.item(row, 0).text(), panel.phase_table.item(row, 1).text()): row
                 for row in range(panel.phase_table.rowCount())}
        for phase in summaries:
            for name, values in phase["waveforms"].items():
                index = shown[(STAGE_NAMES[phase["stage_index"]], name)]
                assert panel.phase_table.item(index, 2).text() == str(phase["frames"])
                assert panel.phase_table.item(index, 3).text() == f"{values['ser']:.5g}"
                assert panel.phase_table.item(index, 6).text() == f"{values['symbol_errors']}/{values['total_symbols']}"
        for name in panel.waveforms:
            assert sum(r["waveforms"][name]["total_symbols"] for r in summaries) == sum(
                w["waveforms"][name]["total_symbols"] for w in snapshot["windows"] if w["ebn0_db"] == snr)


def test_reset_and_import_clear_selected_window_phase_counts_and_old_cursors(view, tmp_path):
    page, panel = view
    run(panel)
    panel.window_slider.setValue(0)
    assert panel.ai_context()["selected_window"] is not None
    assert panel.phase_table.rowCount() > 0
    assert panel.reset()
    for item in (panel.ai_context(), context_for(page)):
        assert not item["has_results"]
    assert panel.ai_context()["selected_window"] is None
    assert panel.ai_context()["phase_summary"] == []
    assert panel.phase_table.rowCount() == panel.metrics_table.rowCount() == 0
    assert panel.group_combo.count() == panel.window_slider.maximum() == 0
    assert panel.progress_cursor.value() == panel.pass_progress_bar.value() == 0
    run(panel)
    imported = DynamicNTNRunContext.create(DynamicNTNConfig(duration_s=.0016, seed=987,
        radial_projection_values=(1, .8, .5)))
    path = tmp_path / "new_without_zero_crossing.json"
    path.write_text(json.dumps(imported.export_trajectory()), encoding="utf-8")
    assert panel.load_trajectory(path)
    assert panel.ai_context()["selected_window"] is None
    assert panel.ai_context()["phase_summary"] == []
    assert not panel.ai_context()["has_results"]
    assert panel.phase_table.rowCount() == panel.metrics_table.rowCount() == 0
    assert panel.progress_cursor.value() == panel.pass_progress_bar.value() == 0
    assert not panel.closest_line.isVisible()  # No zero crossing, no invented midpoint.
    assert not context_for(page)["has_results"]


def test_isolated_nonzero_ser_has_visible_sample_symbol_without_replacing_zero_counts(view):
    _, panel = view
    panel.duration_spin.setValue(384/960000)
    panel.windows_spin.setValue(3)
    panel.snr_edit.setText("100")
    panel.csi_combo.setCurrentIndex(panel.csi_combo.findData("ideal"))
    measured = run(panel)
    assert all(w["waveforms"]["OTFS"]["symbol_errors"] == 0 for w in measured["windows"])
    # A rendering-contract fixture represents one counted decision between zero
    # windows. It is not a claim that this error came from the preceding link.
    fixture = copy.deepcopy(measured)
    middle = fixture["windows"][1]["waveforms"]["OTFS"]
    middle.update(symbol_errors=1, ser=1/middle["total_symbols"], bit_errors=1, ber=1/middle["total_bits"])
    panel._render_windows(fixture)
    curve = panel.ser_curves["OTFS"]
    assert curve.opts["symbol"] is not None, "A pen alone loses isolated positive SER samples"
    assert curve.opts["symbolSize"] > 0
    np.testing.assert_allclose(curve.yData[1], 1/middle["total_symbols"])
    assert np.isnan(curve.yData[0]) and np.isnan(curve.yData[2])
    assert len(panel.zero_curves["OTFS"].xData) == 2
    assert [w["waveforms"]["OTFS"]["symbol_errors"] for w in measured["windows"]] == [0, 0, 0]


def test_unobserved_closest_phase_is_marked_without_zero_error_rate(view):
    _, panel = view
    panel.duration_spin.setValue(256/960000)
    panel.windows_spin.setValue(2)
    panel.bounds_edit.setText(".45, .55")
    snapshot = run(panel)
    assert {row["stage_index"] for row in snapshot["phase_summary"]} == {0, 2}
    assert panel.phase_table.rowCount() == 9
    closest_rows = [i for i in range(panel.phase_table.rowCount())
                    if panel.phase_table.item(i, 0).text() == STAGE_NAMES[1]]
    assert len(closest_rows) == 3
    for row in closest_rows:
        assert panel.phase_table.item(row, 2).text() == "0"
        assert all(panel.phase_table.item(row, column).text() == "—" for column in (3, 4, 5))
    assert sum(r["frames"] for r in snapshot["phase_summary"]) == 2


def test_zero_error_ebn0_summary_remains_visible_and_keeps_real_counts(view):
    _, panel = view
    panel.duration_spin.setValue(256 / 960000)
    panel.windows_spin.setValue(1)
    panel.velocity_spin.setValue(0)
    panel.spread_edit.setText("0, 0, 0")
    panel.loss_edit.setText("0, 0, 0")
    panel.snr_edit.setText("80, 100")
    run(panel)

    summary = panel.last_result["summary"]
    assert all(row["symbol_errors"] == 0 and row["total_symbols"] == 128 for row in summary)
    for name in panel.waveforms:
        markers = panel.snr_zero_curves[name]
        np.testing.assert_array_equal(markers.xData, [80, 100])
        assert np.all(np.isfinite(markers.getData()[1]))
        assert markers.opts["symbol"] == "t"
        assert panel.snr_curves[name].yData is None or not np.any(np.isfinite(panel.snr_curves[name].yData))
    assert "零" in panel.snr_zero_note.text() and "上界" in panel.snr_zero_note.text()
    assert all(row["ser"] == 0 and row["ci95"] is None for row in summary)


def test_summary_distinguishes_positive_samples_zero_markers_and_uncertainty(view):
    _, panel = view
    summary = [
        {"waveform": name, "ebn0_db": snr, "ser": value, "ci95": interval}
        for name in panel.waveforms
        for snr, value, interval in ((4, .1, [.05, .2]), (8, 0., None), (12, .02, [.01, .04]))
    ]
    original = copy.deepcopy(summary)
    panel._render_summary(summary)
    for name in panel.waveforms:
        positive = panel.snr_curves[name]
        np.testing.assert_allclose(positive.yData[[0, 2]], [.1, .02])
        assert np.isnan(positive.yData[1])
        zero = panel.snr_zero_curves[name]
        np.testing.assert_array_equal(zero.xData, [8])
        assert 0 < zero.yData[0] < .02
        np.testing.assert_array_equal(panel.snr_intervals[name].opts["x"], [4, 12])
    assert summary == original

    panel._render_summary([{"waveform": name, "ebn0_db": 20, "ser": .03, "ci95": None}
                           for name in panel.waveforms])
    for name in panel.waveforms:
        assert panel.snr_zero_curves[name].xData is None or panel.snr_zero_curves[name].xData.size == 0
        assert panel.snr_intervals[name].opts["x"].size == 0


@pytest.mark.parametrize("clear_action", ["reset", "import", "new_run"])
def test_summary_zero_markers_are_cleared_with_the_previous_result(view, tmp_path, clear_action):
    _, panel = view
    panel._render_summary([{"waveform": name, "ebn0_db": 12, "ser": 0., "ci95": None}
                           for name in panel.waveforms])
    assert all(curve.xData.size == 1 for curve in panel.snr_zero_curves.values())
    if clear_action == "reset":
        assert panel.reset()
    elif clear_action == "import":
        context = DynamicNTNRunContext.create(DynamicNTNConfig(duration_s=.0016))
        path = tmp_path / "trajectory.json"
        path.write_text(json.dumps(context.export_trajectory()), encoding="utf-8")
        assert panel.load_trajectory(path)
    else:
        assert panel.start()
    assert all(curve.xData is None or curve.xData.size == 0 for curve in panel.snr_zero_curves.values())
