"""Show real software pages so hidden experiment tabs cannot widen the window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent
from PyQt5.QtGui import QFont
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from waveform_sim.ui.afdm_tab import AfdmTab
from waveform_sim.ui.fdidm_tab import FDIDMTab
from waveform_sim.ui.ofdm_tab import OfdmTab
from waveform_sim.ui.otfs_tab import OTFSTab
from waveform_sim.ui.waveform_compare_tab import WaveformCompareTab


@pytest.mark.parametrize("factory", [OfdmTab, OTFSTab, AfdmTab, FDIDMTab, WaveformCompareTab])
def test_shown_software_page_fits_1400_pixels_in_static_and_dynamic_modes(factory):
    app = QApplication.instance() or QApplication([])
    original_font = QFont(app.font())
    original_style = app.style().objectName()
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyle("Fusion")
    page = factory()
    try:
        page.resize(1400, 900)
        page.show()
        QTest.qWait(30)
        assert page.width() <= 1400
        assert page.minimumSizeHint().width() <= 1400
        if hasattr(page, "experiment_combo"):
            page.experiment_combo.setCurrentIndex(2)
        else:
            page.tabs.setCurrentWidget(page.dynamic_ntn_panel)
        QTest.qWait(30)
        assert page.width() <= 1400
        assert page.minimumSizeHint().width() <= 1400
        assert page.dynamic_ntn_panel.start_button.isVisible()
        assert page.dynamic_ntn_panel.phase_label.text()
        assert page.dynamic_ntn_panel.phase_label.height() >= page.dynamic_ntn_panel.phase_label.fontMetrics().lineSpacing()
    finally:
        page.suspend_tasks()
        page.close()
        page.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.setFont(original_font)
        app.setStyle(original_style)
        app.processEvents()
