"""Backend replacement must wait for the previous radio flowgraph to stop."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")

from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QApplication

from waveform_sim.ui.hardware_test_tab import HardwareTestTab
from waveform_sim.ui.fdidm_hardware_test_tab import FDIDMHardwareTestTab


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(app):
    tab = HardwareTestTab()
    yield tab
    tab.backend = None  # Tests install only fakes, including intentionally failing ones.
    tab._hardware_recorder = None
    tab.close()
    tab.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def fdidm_page(app):
    tab = FDIDMHardwareTestTab()
    yield tab
    tab.backend = None
    tab.test_running = False
    tab.close()
    tab.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.mark.parametrize("failure", ["stop", "wait"])
def test_backend_replacement_aborts_if_previous_backend_cannot_stop_or_exit(
    page, monkeypatch, failure
):
    calls = []

    class PreviousBackend:
        def stop(self):
            calls.append("old.stop")
            if failure == "stop":
                raise RuntimeError("radio stop failed")

        def wait(self):
            calls.append("old.wait")
            if failure == "wait":
                raise RuntimeError("radio wait failed")

    class ReplacementBackend:
        def __init__(self, **_kwargs):
            calls.append("new.create")

    previous = PreviousBackend()
    page.backend = previous
    page.backend_waveform = "OFDM"
    page._backend_identity = page._current_identity()
    monkeypatch.setattr(page, "_load_backend_class", lambda _waveform: ReplacementBackend)
    monkeypatch.setattr(page, "_constructor_kwargs", lambda _waveform: {})
    monkeypatch.setattr(page, "_push_constellation_mode", lambda: None)
    monkeypatch.setattr(page, "_backend_summary", lambda: "fake backend")
    monkeypatch.setattr(page, "_refresh_plots_once", lambda: None)

    assert page._create_backend() is False

    assert page.backend is previous
    assert calls == (["old.stop"] if failure == "stop" else ["old.stop", "old.wait"])
    assert "取消创建新后端" in page.decode_status_label.text()


def test_backend_replacement_waits_and_releases_old_backend_before_creation(
    page, monkeypatch
):
    calls = []

    class PreviousBackend:
        def stop(self):
            calls.append("old.stop")

        def wait(self):
            calls.append("old.wait")

    class ReplacementBackend:
        def __init__(self, **_kwargs):
            calls.append(("new.create", page.backend))

    page.backend = PreviousBackend()
    page.backend_waveform = "OFDM"
    page._backend_identity = page._current_identity()
    monkeypatch.setattr(page, "_load_backend_class", lambda _waveform: ReplacementBackend)
    monkeypatch.setattr(page, "_constructor_kwargs", lambda _waveform: {})
    monkeypatch.setattr(page, "_push_constellation_mode", lambda: None)
    monkeypatch.setattr(page, "_backend_summary", lambda: "fake backend")
    monkeypatch.setattr(page, "_refresh_plots_once", lambda: None)

    assert page._create_backend() is True

    assert calls == ["old.stop", "old.wait", ("new.create", None)]
    assert isinstance(page.backend, ReplacementBackend)
    assert page.backend_waveform == "OFDM"


@pytest.mark.parametrize("failure", ["stop", "wait"])
def test_manual_release_retains_backend_and_recording_until_shutdown_succeeds(page, monkeypatch, failure):
    class Backend:
        fail = True

        def stop(self):
            if self.fail and failure == "stop":
                raise RuntimeError("radio stop failed")

        def wait(self):
            if self.fail and failure == "wait":
                raise RuntimeError("radio wait failed")

    class Recorder:
        run_dir = "fake-run"
        finished = False

        def finish(self, _summary):
            self.finished = True

    backend, recorder = Backend(), Recorder()
    page.backend = backend
    page.backend_waveform = "OFDM"
    identity = page._backend_identity = page._current_identity()
    page._hardware_recorder = recorder
    page.test_running = True
    page._backend_started_once = True
    page.rx_curve.setData([0, 1], [-20, -15])
    monkeypatch.setattr(page, "_capture_final_hardware_status", lambda: {})

    page._on_disconnect_clicked()

    assert page.backend is backend and page._backend_identity == identity
    assert page.test_running and page._backend_started_once and page.update_timer.isActive()
    assert page._hardware_recorder is recorder and not recorder.finished
    assert "释放失败" in page.decode_status_label.text()
    assert "USRP 已释放" not in page.decode_status_label.text()
    assert page.rx_curve.yData.tolist() == [-20, -15]

    backend.fail = False
    page._on_disconnect_clicked()
    assert page.backend is None and not page.test_running
    assert page._hardware_recorder is None and recorder.finished
    assert not page.update_timer.isActive()
    assert "USRP 已释放" in page.decode_status_label.text()


@pytest.mark.parametrize("failure", ["stop", "wait"])
def test_fdidm_failed_stop_keeps_running_state_and_blocks_restart(fdidm_page, monkeypatch, failure):
    class Backend:
        fail = True

        def stop(self):
            if self.fail and failure == "stop":
                raise RuntimeError("radio stop failed")

        def wait(self):
            if self.fail and failure == "wait":
                raise RuntimeError("radio wait failed")

        def configure(self, **_kwargs):
            pytest.fail("A failed stop must not allow reconfiguration or restart")

    backend = Backend()
    fdidm_page.backend = backend
    fdidm_page.test_running = True
    fdidm_page._on_stop_test_clicked()

    assert fdidm_page.backend is backend and fdidm_page.test_running
    assert fdidm_page.update_timer.isActive()
    assert not fdidm_page.btn_start_test.isEnabled() and not fdidm_page.btn_connect.isEnabled()
    assert fdidm_page.btn_stop_test.isEnabled()
    assert "停止失败" in fdidm_page.decode_status_label.text()
    fdidm_page._on_start_test_clicked()
    assert fdidm_page.backend is backend and fdidm_page.test_running

    backend.fail = False
    fdidm_page._on_stop_test_clicked()
    assert not fdidm_page.test_running and not fdidm_page.update_timer.isActive()
    assert fdidm_page.btn_start_test.isEnabled() and fdidm_page.btn_connect.isEnabled()


def test_fdidm_reconnect_failure_retains_old_handle_and_never_creates_another(fdidm_page, monkeypatch):
    class Backend:
        def stop(self):
            raise RuntimeError("radio stop failed")

    def unexpected_creation(**_kwargs):
        pytest.fail("Must not create a second backend while old shutdown has failed")

    monkeypatch.setattr(
        "waveform_sim.ui.fdidm_hardware_test_tab.FDIDMHardwareTest", unexpected_creation
    )
    backend = Backend()
    fdidm_page.backend = backend
    fdidm_page.test_running = True
    fdidm_page._on_connect_clicked()
    assert fdidm_page.backend is backend and fdidm_page.test_running
    assert not fdidm_page.btn_start_test.isEnabled() and fdidm_page.btn_stop_test.isEnabled()
    assert "停止失败" in fdidm_page.decode_status_label.text()
