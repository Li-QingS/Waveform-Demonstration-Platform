"""Threaded display adapter for the deterministic NTN OFDM experiment."""

from ..simulation.ofdm_ntn import simulate_frame
from .ntn_workers import _NtnRunner


class OfdmNtnRunner(_NtnRunner):
    _waveform = "OFDM"
    _bits_floor = 1
    _retain_frame_on_error = False

    def _simulate_frame(self, frame_index):
        return simulate_frame(self.config, frame_index, stop_event=self._stop)

    def wait(self, timeout=None):
        super().wait(timeout)
