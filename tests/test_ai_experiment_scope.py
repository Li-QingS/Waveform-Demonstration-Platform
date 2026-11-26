"""The active experiment owns the assistant's counts, charts and frozen config."""
import os
import time
from dataclasses import asdict
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from waveform_sim.ui.ofdm_tab import OfdmTab
from waveform_sim.ui.platform_ai_context import build_platform_context


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(app):
    page = OfdmTab()
    page.preset_combo.setCurrentIndex(page.preset_combo.findData("awgn"))
    page.fft_combo.setCurrentIndex(page.fft_combo.findData(64))
    page.snr_spin.setValue(50)
    page.seed_spin.setValue(42)
    yield page
    page.suspend_tasks()
    page.close()
    page.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def context_for(page):
    workspace = SimpleNamespace(_current_page=page, _current_index=1)
    window = SimpleNamespace(current_mode="simulation", workspaces={"simulation": workspace})
    return build_platform_context(window)


def wait_until(predicate, timeout=6):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        QTest.qWait(10)


def run_live(page):
    page._on_start_clicked()
    wait_until(lambda: page._last_live_snapshot is not None)
    config = asdict(page.tb.config)
    assert page._stop_live(strict=True)
    return config


def run_study(page):
    page.scan_values_edit.setText("50")
    page.scan_frames_spin.setValue(1)
    page._start_auto_ber_snr_sweep()
    wait_until(lambda: not page._auto_ber_snr_active)
    assert len(page._study_results) == 1
    return asdict(page._study_config)


def test_live_result_is_not_an_unrun_study_result(page):
    run_live(page)
    assert page._last_live_snapshot["cumulative_bits"] > 0
    page._select_experiment(1)
    assert not page._study_results

    context = context_for(page)
    platform = context["platform_context"]
    assert platform["experiment_workflow"]["mode"] == "study"
    assert not platform["has_results"]
    assert platform["cached_results"] == []
    assert platform["result_config"] is None
    assert platform["result_configs"] == {}
    assert platform["displayed_metrics"] == {}
    assert not context["chart_context"]["has_data"]
    assert all("constellation_scatter" != s["attr_name"]
               for c in context["chart_context"]["charts"] for s in c["series"])
    assert "metrics" not in platform["displayed_summary"]


def test_study_result_is_not_an_unrun_live_result(page):
    run_study(page)
    page._select_experiment(0)
    assert not page._last_live_snapshot

    context = context_for(page)
    platform = context["platform_context"]
    assert platform["experiment_workflow"]["mode"] == "live"
    assert not platform["has_results"]
    assert platform["cached_results"] == []
    assert platform["result_config"] is None
    assert platform["result_configs"] == {}
    assert not context["chart_context"]["has_data"]
    assert all(not s["attr_name"].startswith("_study_")
               for c in context["chart_context"]["charts"] for s in c["series"])
    assert "study_progress" not in platform["displayed_summary"]


def test_zero_error_live_keeps_its_config_and_counts_after_visiting_empty_study(page):
    config = run_live(page)
    assert page._last_live_snapshot["cumulative_errors"] == 0
    page._select_experiment(1)
    page._select_experiment(0)

    context = context_for(page)
    platform = context["platform_context"]
    assert platform["has_results"]
    assert context["chart_context"]["has_data"]
    assert platform["result_config"] == config
    assert platform["result_configs"] == {"live": config}
    assert [row["name"] for row in platform["cached_results"]] == ["live"]
    assert platform["cached_results"][0]["value"]["cumulative_errors"] == 0


def test_current_study_does_not_mix_older_live_count_or_config(page):
    old_config = run_live(page)
    page.snr_spin.setValue(20)
    config = run_study(page)
    assert config != old_config

    context = context_for(page)
    platform = context["platform_context"]
    assert platform["has_results"]
    assert context["chart_context"]["has_data"]
    assert platform["result_config"] == config
    assert platform["result_configs"] == {"study": config}
    assert [row["name"] for row in platform["cached_results"]] == ["study"]
