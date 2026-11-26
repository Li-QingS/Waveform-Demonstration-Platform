"""Research details open from compact entries without shrinking the SER plot."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QTableWidget, QTextBrowser

from waveform_sim.ui.fdidm_adaptive_widgets import AdaptiveProcessPlots


@pytest.fixture
def plots():
    app = QApplication.instance() or QApplication([])
    previous_font = QFont(app.font())
    app.setFont(QFont("Microsoft YaHei", 10))
    widget = AdaptiveProcessPlots()
    yield widget
    widget.close()
    widget.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.setFont(previous_font)
    app.processEvents()


def test_research_footer_stays_two_lines_as_window_grows(plots):
    app = QApplication.instance()
    plots.resize(950, 580)
    plots.show()
    app.processEvents()
    footer = plots.detail_footer
    small_footer_height = footer.height()
    line_spacing = plots.link_detail_button.fontMetrics().lineSpacing()
    assert 2 * line_spacing <= small_footer_height <= 2 * line_spacing + 24
    chart_height = plots.snr_plot.height()
    plots.resize(1250, 850)
    app.processEvents()
    assert footer.height() == small_footer_height
    assert plots.snr_plot.height() >= chart_height + 250
    assert plots.link_state_label.isHidden()
    assert plots.narration_label.isHidden()


def test_research_detail_entries_open_current_cached_status_and_narration(plots):
    app = QApplication.instance()
    plots.refresh(
        {"window_fill": 8, "window_frames": 16},
        [{"kind": "eval", "alpha": 0.2, "beta": 0.5,
          "rec_alpha": 0.3, "rec_beta": 0.7, "gain_db": 0.25,
          "stable_count": 1, "stable_required": 2, "action": "stable_pending"}],
        {"configured_snr_db": 11, "effective_snr_db": 10.5, "frame": 37,
         "alpha": 0.2, "beta": 0.5, "channel_type": "NTN-TDLA100-200"},
    )
    seen = []

    def inspect_status():
        dialog = app.activeModalWidget()
        if not isinstance(dialog, QDialog):
            return
        try:
            table = dialog.findChild(QTableWidget)
            if table is None:
                return
            text = " ".join(table.item(row, column).text()
                            for row in range(table.rowCount()) for column in range(table.columnCount()))
            seen.append(("status", table.rowCount(), text))
        finally:
            dialog.reject()

    QTimer.singleShot(0, inspect_status)
    plots.link_detail_button.click()
    assert len(seen) == 1 and seen[0][0] == "status"
    assert seen[0][1] > 3
    assert "10.500 dB" in seen[0][2] and "frame=37" in seen[0][2]

    def inspect_narration():
        dialog = app.activeModalWidget()
        if not isinstance(dialog, QDialog):
            return
        try:
            browser = dialog.findChild(QTextBrowser)
            if browser is not None:
                seen.append(("narration", browser.toPlainText()))
        finally:
            dialog.reject()

    QTimer.singleShot(0, inspect_narration)
    plots.narration_detail_button.click()
    assert len(seen) == 2 and seen[1][0] == "narration"
    assert "慢时标评估" in seen[1][1]
    assert "推荐尚未连续稳定" in seen[1][1]
    assert "10.500 dB" in plots.link_state_label.text()
    assert "推荐尚未连续稳定" in plots.narration_label.text()


def test_research_status_rows_reflow_at_actual_dialog_width(plots):
    app = QApplication.instance()
    plots.refresh({}, [], {
        "configured_snr_db": 10, "effective_snr_db": 16.266,
        "absolute_doppler_shift_hz": 52036,
        "doppler_compensation_ratio": 0.999,
        "residual_common_cfo_hz": 52.036,
    })
    sizes = {}

    def inspect_rows():
        dialog = app.activeModalWidget()
        if not isinstance(dialog, QDialog):
            return
        try:
            table = dialog.findChild(QTableWidget)
            if table is None:
                return
            QTest.qWait(20)
            sizes["first_row"] = table.rowHeight(0)
            sizes["line_spacing"] = table.fontMetrics().lineSpacing()
            dialog.resize(520, 460)
            QTest.qWait(20)
            sizes["narrow_column"] = table.columnWidth(1)
            # The real CJK status can fit on one line when Linux substitutes
            # a narrower font. Exercise wrapping with measured Latin words.
            sample = "Doppler 52036 Hz; "
            while table.fontMetrics().horizontalAdvance(sample) <= sizes["narrow_column"] + 20:
                sample += "Doppler 52036 Hz; "
            table.item(1, 1).setText(sample)
            sizes["text_width"] = table.fontMetrics().horizontalAdvance(sample)
            QTest.qWait(20)
            sizes["narrow_doppler_row"] = table.rowHeight(1)
            dialog.resize(1100, 460)
            QTest.qWait(20)
            sizes["wide_column"] = table.columnWidth(1)
            sizes["wide_doppler_row"] = table.rowHeight(1)
        finally:
            dialog.reject()

    QTimer.singleShot(0, inspect_rows)
    plots.link_detail_button.click()
    assert sizes["first_row"] <= 2 * sizes["line_spacing"] + 8
    assert sizes["narrow_column"] < sizes["text_width"] < sizes["wide_column"] - 20
    assert sizes["wide_doppler_row"] < sizes["narrow_doppler_row"]
