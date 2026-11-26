"""FDIDM export actions and a footer sized to its two lines of text."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication

from waveform_sim.ui import fdidm_tab
from waveform_sim.ui.fdidm_tab import FDIDMTab


@pytest.fixture
def page():
    app = QApplication.instance() or QApplication([])
    previous_font = QFont(app.font())
    previous_style = app.style().objectName()
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei", 10))
    tab = FDIDMTab()
    tab.suspend_tasks()
    yield tab
    tab.suspend_tasks()
    tab.close()
    tab.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.setFont(previous_font)
    app.setStyle(previous_style)
    app.processEvents()


def test_footer_height_follows_text_size_instead_of_window_height(page):
    app = QApplication.instance()
    page.resize(1400, 900)
    page.show()
    app.processEvents()
    spacing = page.metric_detail_button.fontMetrics().lineSpacing()
    small_height = page.info_panel.height()
    assert 2 * spacing <= small_height <= 2 * spacing + 24
    chart_height = page.spectrum_plot.height()

    page.resize(1780, 1080)
    app.processEvents()
    assert page.info_panel.height() == small_height
    assert page.spectrum_plot.height() > chart_height

    app.setFont(QFont("Microsoft YaHei", 15))
    app.processEvents()
    spacing = page.metric_detail_button.fontMetrics().lineSpacing()
    assert 2 * spacing <= page.info_panel.height() <= 2 * spacing + 24
    assert page.info_panel.height() > small_height


def test_export_log_writes_current_page_snapshot_without_starting_receiver(page, tmp_path, monkeypatch):
    target = tmp_path / "fdidm-session.log"
    monkeypatch.setattr(fdidm_tab.QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(target), ""))
    monkeypatch.setattr(page, "_new_backend", lambda *_a, **_k: pytest.fail("Export must not start a receiver"))
    page.snr_spin.setValue(13.0)
    page.update_info_panel(
        metrics={"运行状态": "已停止；frame=37"},
        status_text="测试记录 sk-test-export-not-a-real-key Authorization: Bearer synthetic-token",
    )
    page.btn_export_log.click()
    saved = target.read_text(encoding="utf-8")
    assert "FDIDM" in saved and "状态快照" in saved
    assert "frame=37" in saved and "13.0" in saved
    assert "测试记录" in saved
    assert "sk-test-export-not-a-real-key" not in saved
    assert "synthetic-token" not in saved
    assert page.tb is None
    assert "测试记录" in page.status_text_label.text()


def test_cancel_log_export_preserves_page_status(page, monkeypatch):
    page.update_info_panel(status_text="原有计算记录")
    monkeypatch.setattr(fdidm_tab.QFileDialog, "getSaveFileName", lambda *_a, **_k: ("", ""))
    page.btn_export_log.click()
    assert page.status_text_label.text() == "原有计算记录"


def test_image_export_reports_false_save_result_instead_of_success(page, tmp_path, monkeypatch):
    class FailedImage:
        def save(self, _path, *_format):
            return False

    target = tmp_path / "no-image.png"
    monkeypatch.setattr(fdidm_tab.QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(target), ""))
    monkeypatch.setattr(page.plot_panel, "grab", lambda: FailedImage())
    page._export_current_image()
    assert "失败" in page.status_text_label.text()
    assert "已导出" not in page.status_text_label.text()


@pytest.mark.parametrize("size", [(1400, 900), (1910, 1200)])
def test_experiment_header_stays_one_row_when_switching_all_modes(page, size):
    app = QApplication.instance()
    page.resize(*size)
    page.show()
    app.processEvents()
    header = page.workflow_summary_label.parentWidget()
    compact_height = header.sizeHint().height()
    for mode in (0, 1, 2, 0):
        page.experiment_combo.setCurrentIndex(mode)
        app.processEvents()
        assert header.height() <= compact_height + 4
        assert not page.workflow_summary_label.wordWrap()
        assert page.main_splitter.height() >= page.height() - compact_height - 28



def test_default_dynamic_pass_uses_101_actual_windows_and_survives_preset_reload(page):
    import time
    from PyQt5.QtTest import QTest

    page.experiment_combo.setCurrentIndex(2)
    panel = page.dynamic_ntn_panel
    assert panel.windows_spin.value() == 101
    panel.preset_combo.setCurrentIndex(panel.preset_combo.findData("baseline"))
    panel._apply_research_preset()
    assert panel.windows_spin.value() == 101
    channel, _, _ = panel.collect_configs()
    assert channel.duration_s == pytest.approx(0.02)
    assert panel.start(), panel.status_label.text()
    deadline = time.monotonic() + 15
    while panel.is_running():
        assert time.monotonic() < deadline, "Dense FDIDM pass timed out"
        QTest.qWait(10)
    panel.refresh()
    result = panel.snapshot()
    assert result["status"] == "completed", result["error"]
    windows = result["windows"]
    assert [row["window_index"] for row in windows] == list(range(101))
    assert len(panel.ser_curves["FDIDM"].xData) == 101
    assert len(panel.trend_curves["FDIDM"].xData) == 101
    assert len(panel.stage_curves["FDIDM"].xData) == 3
    previous_end = 0.0
    for window in windows:
        assert window["progress_start"] == pytest.approx(previous_end)
        assert window["progress_end"] > window["progress_start"]
        previous_end = window["progress_end"]
        counts = window["waveforms"]["FDIDM"]
        assert counts["total_symbols"] > 0
        assert counts["ser"] == counts["symbol_errors"] / counts["total_symbols"]
    assert previous_end == pytest.approx(1.0)
