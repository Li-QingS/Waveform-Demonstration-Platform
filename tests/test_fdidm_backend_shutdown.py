"""Exercise the actual FDIDM shutdown contract without importing UHD or using RF."""
import threading

import pytest

from waveform_sim.hardware.fdidm_hardtest import _LegacyFDIDMHardwareTest


class Graph:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls
        self.running = True
        self.fail_operation = None

    def stop(self):
        self.calls.append(f"{self.name}.stop")
        if self.fail_operation == "stop":
            raise RuntimeError("injected stop failure")

    def wait(self):
        self.calls.append(f"{self.name}.wait")
        if self.fail_operation == "wait":
            raise RuntimeError("injected wait failure")
        self.running = False


class Monitor:
    def __init__(self):
        self.alive = True
        self.timeouts = []

    def join(self, timeout=None):
        self.timeouts.append(timeout)

    def is_alive(self):
        return self.alive


@pytest.fixture
def backend():
    # Bypass construction: only Python state and controlled fake graphs exist.
    instance = _LegacyFDIDMHardwareTest.__new__(_LegacyFDIDMHardwareTest)
    instance._debug = lambda *_args: None
    instance._invalidate_alpha_beta_adaptation = lambda **_kwargs: None
    instance._gmi_controller = None
    instance._monitor_thread = None
    instance._monitor_stop = threading.Event()
    instance._running = True
    instance._status = "running"
    instance._frames_processed = instance._frames_decode_ok = instance._rx_samples_seen = 0
    instance.calls = []
    instance._tb_tx = Graph("TX", instance.calls)
    instance._tb_rx = Graph("RX", instance.calls)
    instance._tb = instance._tb_tx  # Historical alias must not stop TX twice.
    return instance


@pytest.mark.parametrize("operation", ["stop", "wait"])
def test_graph_failure_retains_running_backend_until_successful_retry(backend, operation):
    transmitter, receiver = backend._tb_tx, backend._tb_rx
    transmitter.fail_operation = operation

    with pytest.raises(RuntimeError, match="TX"):
        backend.stop()

    assert backend._tb_tx is transmitter and backend._tb_rx is receiver
    assert backend._running and backend._status != "stopped"
    assert transmitter.running and receiver.running
    assert not any(call.startswith("RX") for call in backend.calls)

    transmitter.fail_operation = None
    backend.calls.clear()
    backend.stop()
    backend.wait()

    assert backend.calls == ["TX.stop", "TX.wait", "RX.stop", "RX.wait"]
    assert not transmitter.running and not receiver.running
    assert not backend._running and backend._status == "stopped"


def test_monitor_timeout_retains_reference_and_defers_graph_teardown_until_retry(backend):
    monitor = Monitor()
    backend._monitor_thread = monitor

    with pytest.raises(TimeoutError):
        backend.stop()

    assert backend._monitor_thread is monitor
    assert backend._running and backend._status != "stopped"
    assert backend._monitor_stop.is_set()
    assert not backend.calls

    monitor.alive = False
    backend.stop()

    assert backend._monitor_thread is None
    assert backend.calls == ["TX.stop", "TX.wait", "RX.stop", "RX.wait"]
    assert not backend._running and backend._status == "stopped"


def test_wait_raises_on_live_monitor_without_discarding_its_reference(backend):
    monitor = Monitor()
    backend._monitor_thread = monitor

    with pytest.raises(TimeoutError):
        backend.wait(timeout=0.01)

    assert monitor.timeouts == [0.01]
    assert backend._monitor_thread is monitor
    assert backend._running and not backend.calls

    monitor.alive = False
    backend.wait(timeout=0.01)
    assert backend._monitor_thread is None


def test_rx_failure_does_not_report_stopped_and_is_retried(backend):
    backend._tb_rx.fail_operation = "wait"
    with pytest.raises(RuntimeError, match="RX"):
        backend.stop()

    assert not backend._tb_tx.running
    assert backend._tb_rx.running
    assert backend._running and backend._status != "stopped"

    backend._tb_rx.fail_operation = None
    backend.stop()
    assert not backend._tb_rx.running
    assert not backend._running and backend._status == "stopped"


def test_stop_retry_remembers_pending_teardown_when_running_flag_was_already_false(backend):
    monitor = Monitor()
    backend._monitor_thread = monitor
    backend._running = False

    with pytest.raises(TimeoutError):
        backend.stop()

    monitor.alive = False
    backend.stop()
    assert backend.calls == ["TX.stop", "TX.wait", "RX.stop", "RX.wait"]
    assert backend._monitor_thread is None and backend._status == "stopped"


def test_restart_cannot_clear_a_previous_live_monitor(backend):
    monitor = Monitor()
    backend._monitor_thread = monitor
    backend._monitor_stop.set()
    backend._running = False

    with pytest.raises(RuntimeError, match="监控线程"):
        backend.start()

    assert backend._monitor_thread is monitor
    assert backend._monitor_stop.is_set() and not backend.calls


@pytest.mark.parametrize("operation", ["stop", "wait"])
def test_real_backend_failure_propagates_to_hardware_page_release_guard(backend, operation):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt5")
    pytest.importorskip("pyqtgraph")
    from PyQt5.QtCore import QEvent
    from PyQt5.QtWidgets import QApplication
    from waveform_sim.ui.fdidm_hardware_test_tab import FDIDMHardwareTestTab

    app = QApplication.instance() or QApplication([])
    page = FDIDMHardwareTestTab()
    page.backend = backend
    page.test_running = True
    backend._tb_tx.fail_operation = operation
    try:
        with pytest.raises(RuntimeError, match="TX"):
            page.suspend_tasks()
        assert page.backend is backend
        assert page.test_running and backend._tb_tx.running
        assert not page.btn_start_test.isEnabled() and not page.btn_connect.isEnabled()
        assert page.btn_stop_test.isEnabled()
        assert "停止失败" in page.decode_status_label.text()
        assert "已停止并释放 USRP" not in page.decode_status_label.text()
    finally:
        page.backend = None  # Only fake radio graphs were installed.
        page.test_running = False
        page.close()
        page.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
