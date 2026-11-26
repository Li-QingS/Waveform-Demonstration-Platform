"""The experiment selector owns both configuration scope and result view."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from waveform_sim.ui.ofdm_tab import OfdmTab
from waveform_sim.ui.otfs_tab import OTFSTab
from waveform_sim.ui.afdm_tab import AfdmTab
from waveform_sim.ui.fdidm_tab import FDIDMTab


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        QTest.qWait(10)


def dispose(page, app):
    deadline = time.monotonic() + 5
    while True:
        try:
            page.suspend_tasks()
            break
        except TimeoutError:
            assert time.monotonic() < deadline
            QTest.qWait(30)
    assert page.close()
    page.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


@pytest.mark.parametrize("factory", [OfdmTab, OTFSTab, AfdmTab, FDIDMTab])
def test_one_mode_selector_controls_both_sides_and_task_buttons(app, factory):
    page = factory()
    try:
        assert page.plot_tabs.tabBar().isHidden()
        assert page.parameter_tabs.tabBar().isHidden()
        assert page.parameter_tabs.count() == 1
        assert page.experiment_combo.currentIndex() == page.plot_tabs.currentIndex() == 0
        assert [group.isHidden() for group in page._workflow_groups][:2] == [False, False]
        assert page.btn_auto_ber_snr.isHidden()
        assert not page.btn_start.isHidden()
        page.experiment_combo.setCurrentIndex(1)
        assert page.plot_tabs.currentIndex() == 1
        assert page.get_experiment_context()["mode"] == "study"
        if factory is not FDIDMTab:
            assert [group.isHidden() for group in page._workflow_groups] == [True, True, False]
            assert page.btn_start.isHidden() and not page.btn_auto_ber_snr.isHidden()
            assert not page.edit_shared_config_button.isHidden()
            assert "共享" in page.shared_config_note.text() or "基准" in page.shared_config_note.text()
            page.edit_shared_config_button.click()
            assert page.experiment_combo.currentIndex() == 0
        else:
            assert all(not group.isHidden() for group in page._workflow_groups)
            assert "自适应" in page.btn_start.text()
        page.experiment_combo.setCurrentIndex(2)
        assert page.plot_tabs.currentWidget() is page.dynamic_ntn_panel
        assert page.controls_panel.isHidden()
        page.plot_tabs.setCurrentIndex(0)  # Programmatic callers retain their API.
        assert page.experiment_combo.currentIndex() == 0
        assert not page.controls_panel.isHidden()
    finally:
        dispose(page, app)


@pytest.mark.parametrize("factory", [OfdmTab, OTFSTab, AfdmTab])
def test_channel_summary_separates_edited_baseline_from_existing_result(app, factory):
    page = factory()
    try:
        frozen = page._collect_config()
        page._live_config = frozen
        page._last_live_snapshot = {"frames": 1}
        page.profile_combo.setCurrentText("AWGN")
        QTest.qWait(60)
        context = page.get_experiment_context()
        assert context["config_source"] == "result"
        assert context["result_config"]["profile"] == frozen.profile
        assert context["next_config"]["profile"] == "AWGN"
        assert "AWGN" in page.workflow_summary_label.text()
        assert frozen.profile in page.workflow_summary_label.text()
        assert "下一次" in page.workflow_summary_label.text()
        assert "已显示结果" in page.workflow_summary_label.text()
        page._last_live_snapshot = None
        page._select_experiment(1)
        assert "AWGN" in page.workflow_summary_label.text()
        assert "基准" in page.workflow_summary_label.text()
    finally:
        dispose(page, app)


@pytest.mark.parametrize("factory", [OfdmTab, OTFSTab, AfdmTab])
def test_real_scan_selects_scope_before_creating_worker(app, factory):
    page = factory()
    try:
        page.preset_combo.setCurrentIndex(page.preset_combo.findData("awgn"))
        page.scan_values_edit.setText("8")
        page.scan_frames_spin.setValue(1)
        assert page.experiment_combo.currentIndex() == 0
        page._start_auto_ber_snr_sweep()
        wait_until(lambda: not page._auto_ber_snr_active)
        assert page.experiment_combo.currentIndex() == page.plot_tabs.currentIndex() == 1
        assert len(page._study_results) == 1
        assert page.get_experiment_context()["result_config"]["profile"] == "AWGN"
        assert not page.btn_auto_ber_snr.isHidden()
        assert page.btn_start.isHidden()
    finally:
        dispose(page, app)


def test_mode_switch_timeout_rolls_back_selector_and_parameter_scope(app, monkeypatch):
    page = OfdmTab()
    original = page.suspend_tasks
    try:
        def pending():
            raise TimeoutError("worker still exiting")
        monkeypatch.setattr(page, "suspend_tasks", pending)
        page.experiment_combo.setCurrentIndex(1)
        assert page.experiment_combo.currentIndex() == page.plot_tabs.currentIndex() == 0
        assert [group.isHidden() for group in page._workflow_groups] == [False, False, True]
        assert "任务尚未停止" in page.status_text_label.text()
    finally:
        monkeypatch.setattr(page, "suspend_tasks", original)
        dispose(page, app)


def test_fdidm_research_can_start_its_actual_adaptive_backend(app):
    page = FDIDMTab()
    try:
        page._select_experiment(1)
        page.adaptive_controls.enable_check.setChecked(True)
        page._on_start_clicked()
        assert page.tb is not None
        wait_until(lambda: page.tb.get_last_metrics().get("total_bits", 0) > 0)
        assert page.tb.get_adaptive_status()["enabled"]
        assert page.plot_tabs.currentIndex() == 1
        assert page.experiment_combo.currentIndex() == 1
        assert not page.btn_stop.isHidden()
        context = page.get_experiment_context()
        assert context['config_source'] == 'running_runtime'
        assert context['result_config'] is None
        page.snr_spin.setValue(13.)
        assert page.tb.config.snr_db == pytest.approx(13.)
        page._refresh_workflow_summary()
        context = page.get_experiment_context()
        assert context['runtime_config']['snr_db'] == pytest.approx(13.)
        assert '实时生效' in page.workflow_summary_label.text()
        assert '下一次运行' not in page.workflow_summary_label.text()
    finally:
        dispose(page, app)
