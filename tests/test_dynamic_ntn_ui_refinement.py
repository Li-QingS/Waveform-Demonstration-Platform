"""Dynamic NTN presentation stays compact, readable, and bound to live labels."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent, QTimer
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import QApplication, QDialog, QTableWidget
from waveform_sim.ui.dynamic_ntn_widgets import DynamicNTNExperimentPanel


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    original_font = QFont(app.font())
    app.setFont(QFont("Microsoft YaHei", 10))
    widget = DynamicNTNExperimentPanel(("OFDM", "OTFS", "AFDM"))
    widget.resize(1400, 900)
    widget.show()
    app.processEvents()
    yield widget
    widget.stop(strict=True)
    widget.close()
    widget.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.setFont(original_font)
    app.processEvents()


def test_dynamic_footer_moves_full_explanations_below_plot(panel):
    assert panel.width() <= 1400
    assert panel.ser_plot.geometry().height() > 300
    assert panel.run_status_button.mapTo(panel, panel.run_status_button.rect().topLeft()).y() > panel.ser_plot.mapTo(panel, panel.ser_plot.rect().bottomLeft()).y()
    assert panel.run_config_button.mapTo(panel, panel.run_config_button.rect().topLeft()).y() > panel.run_status_button.mapTo(panel, panel.run_status_button.rect().topLeft()).y()
    assert panel.metrics_table.width() > panel.run_status_button.width()
    assert not panel.status_label.isVisible()
    assert not panel.phase_label.isVisible()
    assert not panel.configuration_label.isVisible()
    assert not panel.start_button.icon().isNull()
    assert not panel.stop_button.icon().isNull()


def test_dynamic_detail_buttons_track_source_text_and_open_full_detail(panel):
    panel.status_label.setText("运行中，窗口 7；信道状态需要完整显示。")
    panel.configuration_label.setText("本次冻结配置：NTN-TDLC5-200，采样率 960 kHz；共同训练 CSI。")
    QApplication.processEvents()
    assert "窗口 7" in panel.run_status_button.toolTip()
    assert "NTN-TDLC5-200" in panel.run_config_button.toolTip()
    found = []
    def inspect_and_close():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, QDialog)
            table = dialog.findChild(QTableWidget)
            found.extend(table.item(row, 1).text() for row in range(table.rowCount()))
        finally:
            if isinstance(dialog, QDialog):
                dialog.reject()
    QTimer.singleShot(0, inspect_and_close)
    panel.run_config_button.click()
    assert any("共同训练 CSI" in value for value in found)


def test_dynamic_legends_use_readable_dark_text_after_path_refresh(panel):
    def assert_readable(plot):
        legend = plot.getPlotItem().legend
        assert legend is not None
        assert legend.opts["labelTextSize"] == "10pt"
        assert QColor(legend.opts["labelTextColor"]).lightness() < 90
        for _, item in legend.items:
            assert item.opts["size"] == "10pt"
            assert QColor(item.opts["color"]).lightness() < 90
    assert_readable(panel.ser_plot)
    trace = {"pass_progress": [0, 1], "times_s": [0, .02],
             "orbital_doppler_hz": [1, -1], "residual_cfo_hz": [0, 0],
             "doppler_spread_hz": [2, 2], "path_loss_db": [1, 1],
             "path_gains": {"real": [[1], [1]], "imag": [[0], [0]]},
             "delays_s": [0], "equivalent_channel_power": [1, 1]}
    panel._render_channel(trace)
    assert_readable(panel.gain_plot)


def test_typical_counts_fit_all_metric_columns_and_note_reserves_assistant_space(panel):
    from PyQt5.QtWidgets import QTableWidgetItem
    values = ("FDIDM", "0.1992", "0.1035", "63.3", "51/256", "53/512", "1", "0.991")
    panel.metrics_table.setRowCount(1)
    for column, value in enumerate(values):
        panel.metrics_table.setItem(0, column, QTableWidgetItem(value))
    QApplication.processEvents()
    table = panel.metrics_table
    assert sum(table.columnWidth(column) for column in range(table.columnCount())) <= table.viewport().width()
    assert panel.zero_note.contentsMargins().right() >= 76
    assert panel.zero_note.wordWrap()
