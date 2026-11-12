"""Shared complete-frame publication and lifecycle for the NTN live runners."""

import threading
import time


class _NtnRunner:
    _bits_floor = 0
    _retain_frame_on_error = True

    def __init__(self, config):
        self.config = config.validated()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._snapshot = {}

    def start(self):
        if self._thread is not None:
            raise RuntimeError(f"An {self._waveform} live runner can only be started once")
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"{self._waveform.lower()}-ntn-live")
        self._thread.start()

    def _run(self):
        errors = bits = failed = 0
        started = time.monotonic()
        frame_index = 0
        while not self._stop.is_set():
            try:
                frame = self._simulate_frame(frame_index)
                if self._stop.is_set():
                    break
                errors += int(frame["bit_errors"])
                bits += int(frame["total_bits"])
                failed += int(frame["frame_error"])
                frame_index += 1
                frame.update(
                    cumulative_errors=errors, cumulative_bits=bits,
                    cumulative_ber=errors / (max(bits, self._bits_floor) if self._bits_floor else bits),
                    cumulative_fer=failed / frame_index, frames=frame_index,
                    elapsed_s=time.monotonic() - started,
                )
                with self._lock:
                    self._snapshot = frame
            except InterruptedError:
                break
            except Exception as exc:
                with self._lock:
                    if not self._retain_frame_on_error:
                        self._snapshot = {}
                    self._snapshot = {**self._snapshot, "error": f"{type(exc).__name__}: {exc}"}
                break
            self._stop.wait(.08)

    def snapshot(self):
        # Numerical frame arrays are never modified after publication.
        with self._lock:
            return dict(self._snapshot)

    def stop(self):
        self._stop.set()

    def wait(self, timeout=1.5):
        worker = self._thread
        if worker is None or worker.ident is None:
            return
        if worker is threading.current_thread():
            raise RuntimeError(f"{self._waveform} runner cannot join itself")
        worker.join(timeout)
        if worker.is_alive():
            raise TimeoutError(f"{self._waveform} 仿真仍在停止，请稍后重试")
