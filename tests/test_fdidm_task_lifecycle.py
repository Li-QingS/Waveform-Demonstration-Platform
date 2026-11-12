"""FDIDM must retain ownership until live and refresh workers actually exit."""
import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
from PyQt5.QtCore import QEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from waveform_sim.ui.fdidm_tab import FDIDMTab


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(app):
    tab = FDIDMTab()
    tab._initial_refresh_timer.stop()
    tab._auto_refresh_timer.stop()
    tab.adaptive_timer.stop()
    yield tab
    tab._set_all_refresh_stops()
    for name in ("_search_thread", "_alpha_thread", "_snr_thread"):
        worker = getattr(tab, name)
        if worker is not None:
            worker.join(timeout=2)
            assert not worker.is_alive()
    assert tab.close()
    tab.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _wait_until(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline, "FDIDM cleanup did not finish"
        QTest.qWait(10)


@pytest.mark.parametrize("failure", ["stop", "wait"])
def test_failed_stop_retains_live_owner_and_blocks_restart_and_navigation(page, monkeypatch, failure):
    class Backend:
        blocked = True

        def stop(self):
            if self.blocked and failure == "stop":
                raise RuntimeError("stop failed")

        def stop_adaptive_tuning(self, timeout=None):
            pass

        def wait(self, timeout=None):
            if self.blocked:
                raise TimeoutError("frame still running")

    backend = Backend()
    page.tb = backend
    page.adaptive_timer.start()
    attempts = []
    monkeypatch.setattr(page, "_new_backend", lambda: attempts.append(True))
    try:
        assert page._on_stop_clicked() is False
        assert page.tb is backend and page._live_stopping
        assert not page.btn_start.isEnabled()
        page._on_start_clicked()
        assert not attempts
        with pytest.raises(TimeoutError, match="FDIDM"):
            page.suspend_tasks()
        assert page.tb is backend and not page._tasks_suspended
        assert page.adaptive_timer.isActive()
        assert page.close() is False
    finally:
        backend.blocked = False
    _wait_until(lambda: page.tb is None)
    assert not page._live_stopping and page.btn_start.isEnabled()
    assert page.adaptive_timer.isActive()
    page.suspend_tasks()
    assert page._tasks_suspended
    assert not page.adaptive_timer.isActive()


def test_refresh_edits_coalesce_without_losing_the_three_old_workers(page, monkeypatch):
    release = threading.Event()
    workers = []
    for name in ("_search_thread", "_alpha_thread", "_snr_thread"):
        worker = threading.Thread(target=release.wait, daemon=True)
        setattr(page, name, worker)
        worker.start()
        workers.append(worker)
    restart = page._start_auto_ser_snr_refresh
    replacements = []
    monkeypatch.setattr(page, "_start_auto_ser_snr_refresh", lambda: replacements.append(True))
    try:
        restart()
        restart()
        assert page._refresh_pending and page._refresh_stopping
        assert workers == [page._search_thread, page._alpha_thread, page._snr_thread]
        assert page._search_stop.is_set() and page._alpha_stop.is_set() and page._snr_stop.is_set()
        assert not replacements
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=1)
    _wait_until(lambda: bool(replacements))
    assert replacements == [True]
    assert not page._refresh_pending and not page._refresh_stopping
    assert page._search_thread is page._alpha_thread is page._snr_thread is None


def test_refresh_context_retains_only_the_current_generation(page, monkeypatch):
    monkeypatch.setattr(page, "_search_worker", lambda *_args: None)
    for _ in range(12):
        page._start_auto_ser_snr_refresh()
        page._search_thread.join(timeout=1)
        assert not page._search_thread.is_alive()
        assert set(page._refresh_context_by_token) == {page._auto_scan_token}
        assert set(page._alpha_ser_floor_by_token) == {page._auto_scan_token}


def test_refresh_thread_start_failure_restores_controls(page, monkeypatch):
    def fail_start(_thread):
        raise RuntimeError("worker creation failed")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    page._start_auto_ser_snr_refresh()
    assert page._search_thread is None and page._search_active_token is None
    assert page.btn_auto_ber_snr.isEnabled() and not page.btn_stop_ber_snr.isEnabled()
    assert "worker creation failed" in page.status_text_label.text()


def test_real_backend_wait_reports_a_live_worker_and_pacing_is_interruptible(page, monkeypatch):
    backend = page._new_backend()
    entered, release = threading.Event(), threading.Event()

    def frame():
        entered.set()
        assert release.wait(3)

    monkeypatch.setattr(backend._backend, "_simulate_one_frame", frame)
    backend._backend.update_runtime_parameters(demo_frame_interval_s=30)
    backend.start()
    try:
        assert entered.wait(1)
        with pytest.raises(TimeoutError):
            backend.wait(timeout=.01)
    finally:
        backend.stop()
        release.set()
        backend.wait(timeout=1)
    assert not backend.is_alive()
