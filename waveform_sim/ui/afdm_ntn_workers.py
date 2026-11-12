"""Bounded, cancellable live adapter for the CPP-AFDM NTN model."""

from ..simulation.afdm_ntn import simulate_frame
from .ntn_workers import _NtnRunner


class AfdmNtnRunner(_NtnRunner):
    _waveform = "AFDM"

    def _simulate_frame(self, frame_index):
        return simulate_frame(self.config, frame_index, stop_event=self._stop)
