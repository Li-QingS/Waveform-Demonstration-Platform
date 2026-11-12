"""Bounded, cancellable live adapter for the rectangular OTFS NTN model."""

from ..simulation.otfs_ntn import simulate_frame
from .ntn_workers import _NtnRunner


class OtfsNtnRunner(_NtnRunner):
    _waveform = "OTFS"

    def _simulate_frame(self, frame_index):
        return simulate_frame(self.config, frame_index, stop_event=self._stop)
