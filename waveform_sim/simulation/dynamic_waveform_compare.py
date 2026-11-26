"""Finite physical-time NTN experiments shared by single and paired waveform pages.

No Qt or hardware dependency. Complete paired windows are the publication unit;
the display may decimate these windows but exports always retain every row.
"""
from __future__ import annotations

import csv
import json
import math
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .dynamic_ntn_channel import DynamicNTNConfig, DynamicNTNRunContext, DynamicNTNChannel
from .dynamic_ntn_adapter import DynamicWaveformConfig, simulate_dynamic_frame, frame_sample_count
from .leo_ntn_channel import C_LIGHT

EXPERIMENT_VERSION = "dynamic-ntn-experiment-v1"
_COUNT_FIELDS = ("symbol_errors", "total_symbols", "bit_errors", "total_bits")
_ENERGY_FIELDS = ("evm_error_energy", "reference_energy", "tx_energy", "rx_energy")
_STAGES = ("Approaching", "Closest Approach", "Receding")


def _json_value(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    return value


def _channel_trace(context):
    state = context.state_at(np.linspace(0.0, context.config.duration_s, 401))
    channel = DynamicNTNChannel(context)
    # Equivalent FIR power includes coherent same-delay paths and overlapping
    # fractional-delay kernels, matching the actual sample propagation.
    impulse = np.zeros((401, channel.max_delay_samples + 1), dtype=complex)
    for path, (delay, kernel) in enumerate(zip(channel.integer_delays, channel.path_kernels)):
        impulse[:, delay:delay + len(kernel)] += state["path_gains"][:, path, None] * kernel[None]
    state["equivalent_channel_power"] = np.sum(np.abs(impulse)**2, axis=1)
    state["trajectory_id"] = context.trajectory_id
    state["display_note"] = "401 model-state samples for display; complete trajectory is stored analytically"
    return _json_value(state)


@dataclass(frozen=True)
class DynamicExperimentConfig:
    waveforms: tuple = ("OFDM", "OTFS", "AFDM")
    ebn0_db_values: tuple = (12.0,)
    repetitions: int = 1
    window_count: int = 20
    scenario: str = "pass"

    def validated(self):
        names = tuple(dict.fromkeys(str(n).upper() for n in self.waveforms))
        if not names or any(n not in ("OFDM", "OTFS", "AFDM", "FDIDM") for n in names):
            raise ValueError("Select one supported waveform or OFDM/OTFS/AFDM together")
        if len(names) > 1 and ("FDIDM" in names or set(names) != {"OFDM", "OTFS", "AFDM"}):
            raise ValueError("Dynamic comparison contains OFDM, OTFS and AFDM only")
        snrs = tuple(float(v) for v in self.ebn0_db_values)
        if not snrs or len(snrs) > 25 or any(not math.isfinite(v) or not -30 <= v <= 100 for v in snrs):
            raise ValueError("Provide 1..25 finite Eb/N0 values in [-30, 100] dB")
        if len(set(snrs)) != len(snrs):
            raise ValueError("Eb/N0 points must be unique")
        for name, maximum in (("repetitions", 20), ("window_count", 500)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        if len(snrs) * self.repetitions * self.window_count > 10000:
            raise ValueError("Experiment exceeds 10000 complete windows; reduce its size")
        scenario = str(self.scenario).lower()
        if scenario not in {"pass", "increasing_dynamics"}:
            raise ValueError("Unsupported dynamic experiment scenario")
        return replace(self, waveforms=names, ebn0_db_values=snrs, scenario=scenario)


def _finish_metrics(row):
    row["ser"] = row["symbol_errors"] / row["total_symbols"]
    row["ber"] = row["bit_errors"] / row["total_bits"]
    row["evm_percent"] = 100 * math.sqrt(row["evm_error_energy"] / max(row["reference_energy"], 1e-300))
    row["tx_power"] = row["tx_energy"] / row["sample_count"]
    row["rx_power"] = row["rx_energy"] / row["sample_count"]
    row["information_rate_bps"] = row["total_bits"] / (row["time_end_s"] - row["time_start_s"])
    return row


def _empty_metrics(waveforms):
    return {name: {**{key: 0 for key in _COUNT_FIELDS}, **{key: 0.0 for key in _ENERGY_FIELDS},
                   "sample_count": 0, "receiver_complexity_proxy": 0, "receiver_iterations_max": 0}
            for name in waveforms}


def _add_metrics(target, measured):
    for key in _COUNT_FIELDS + _ENERGY_FIELDS + ("sample_count",):
        target[key] += measured[key]
    target["receiver_method"] = measured.get("receiver_method", "unspecified")
    target["receiver_complexity_proxy"] += measured.get("receiver_complexity_proxy", 0)
    target["receiver_iterations_max"] = max(target["receiver_iterations_max"], measured.get("receiver_iterations_max", 0))
    if "estimated_channel_energy" in measured:
        channel_energy = float(measured["estimated_channel_energy"])
        target["estimated_channel_energy"] = target.get("estimated_channel_energy", 0.0) + channel_energy
        target["retained_estimated_energy"] = target.get("retained_estimated_energy", 0.0) + channel_energy*float(measured["retained_energy_fraction"])
        target["retained_energy_fraction"] = target["retained_estimated_energy"] / max(target["estimated_channel_energy"], 1e-300)
        target["receiver_coefficients_per_row"] = max(target.get("receiver_coefficients_per_row", 0), measured.get("receiver_coefficients_per_row", 0))


def _phase_summary(bins):
    return [{**group, "waveforms": {
        name: _finish_metrics({**row, "time_start_s": group["time_start_s"], "time_end_s": group["time_end_s"]})
        for name, row in group["waveforms"].items()}}
        for _, group in sorted(bins.items())]


def _trajectory_summary(windows, waveforms, snrs):
    """Independent-trajectory resampling, never pretend adjacent frames are IID."""
    result = []
    for snr in snrs:
        for name in waveforms:
            trajectories = {}
            for window in windows:
                if window["ebn0_db"] != snr:
                    continue
                counts = window["waveforms"][name]
                pair = trajectories.setdefault(window["repetition"], [0, 0, 0, 0])
                pair[0] += counts["symbol_errors"]
                pair[1] += counts["total_symbols"]
                pair[2] += counts["bit_errors"]
                pair[3] += counts["total_bits"]
            pairs = np.asarray(list(trajectories.values()), dtype=float)
            if not len(pairs):
                continue
            row = {"waveform": name, "ebn0_db": snr, "trajectory_count": len(pairs),
                   "symbol_errors": int(pairs[:, 0].sum()), "total_symbols": int(pairs[:, 1].sum()),
                   "bit_errors": int(pairs[:, 2].sum()), "total_bits": int(pairs[:, 3].sum())}
            row["ser"] = row["symbol_errors"] / row["total_symbols"]
            row["ber"] = row["bit_errors"] / row["total_bits"]
            if len(pairs) < 2 or row["symbol_errors"] == 0:
                row.update(ci95=None, ber_ci95=None, interval_method="insufficient_independent_trajectories_or_zero_events")
            else:
                rng = np.random.default_rng(7021)
                indices = rng.integers(0, len(pairs), size=(1000, len(pairs)))
                samples = pairs[indices].sum(axis=1)
                row.update(ci95=np.quantile(samples[:, 0] / samples[:, 1], [.025, .975]).tolist(),
                           ber_ci95=np.quantile(samples[:, 2] / samples[:, 3], [.025, .975]).tolist(),
                           interval_method="independent_trajectory_cluster_bootstrap")
            result.append(row)
    return result


def _complete_trajectory_windows(windows, window_count):
    groups = {}
    for window in windows:
        groups.setdefault((window["repetition"], window["ebn0_db"]), []).append(window)
    return {key: {w["window_index"]: w for w in group}
            for key, group in groups.items()
            if len(group) == window_count and {w["window_index"] for w in group} == set(range(window_count))}


def _progress_summary(windows, waveforms, snrs, window_count):
    """Pool matching locations, resampling independent complete trajectories."""
    groups = _complete_trajectory_windows(windows, window_count)
    result = []
    for snr in snrs:
        replicas = [group for (rep, point), group in sorted(groups.items()) if point == snr]
        count = len(replicas)
        if not count:
            continue
        # Identical resampling indices retain the pairing between waveforms.
        indices = np.random.default_rng(7021).integers(0, count, size=(1000, count)) if count > 1 else None
        for index in range(window_count):
            raw = [replica[index] for replica in replicas]
            template = raw[0]
            start, end = template["time_start_s"], template["time_end_s"]
            rows = _empty_metrics(waveforms)
            for name, row in rows.items():
                for window in raw:
                    _add_metrics(row, window["waveforms"][name])
                row.update(time_start_s=start, time_end_s=end)
                _finish_metrics(row)
                observation_s = sum(w["time_end_s"] - w["time_start_s"] for w in raw)
                row["information_rate_bps"] = row["total_bits"] / observation_s
                row["observation_duration_s"] = observation_s
                for metric, errors, total in (("ber", "bit_errors", "total_bits"),
                                               ("ser", "symbol_errors", "total_symbols")):
                    interval = None
                    if indices is not None and row[errors] > 0:
                        counts = np.asarray([[w["waveforms"][name][errors], w["waveforms"][name][total]]
                                             for w in raw], dtype=np.int64)
                        sampled = counts[indices].sum(axis=1)
                        interval = np.quantile(sampled[:, 0] / sampled[:, 1], [.025, .975]).tolist()
                    row[f"{metric}_ci95"] = interval
                row["interval_method"] = ("independent_trajectory_cluster_bootstrap" if count > 1
                                          else "insufficient_independent_trajectories")
            public_channel = {key: value for key, value in template["channel"].items()
                              if key not in {"path_gains", "delays_s", "powers_linear"}}
            result.append({"run_id": template["run_id"], "scope": "independent_trajectory_aggregate",
                           "ebn0_db": snr, "window_index": index, "trajectory_count": count,
                           "trajectory_ids": [w["trajectory_id"] for w in raw],
                           "receiver_mode": template["receiver_mode"], "csi_mode": template["csi_mode"],
                           "time_start_s": start, "time_end_s": end,
                           "progress_start": template["progress_start"], "progress_end": template["progress_end"],
                           "channel": public_channel, "channel_scope": "shared_configured_parameters",
                           "waveforms": rows})
    return result


class DynamicNTNRunner:
    """One finite, stoppable background job; instances are never reused."""

    def __init__(self, context=None, waveform_config=None, experiment_config=None, channel_config=None):
        self.context = (DynamicNTNRunContext.from_trajectory(context.export_trajectory()) if context is not None
                        else DynamicNTNRunContext.create(channel_config or DynamicNTNConfig()))
        self.waveform_config = waveform_config or DynamicWaveformConfig()
        self.config = (experiment_config or DynamicExperimentConfig()).validated()
        # Validate even before a thread is started or a page changes its state.
        self.waveform_config = self.waveform_config.validated()
        if self.waveform_config.receiver_mode in {"practical", "domain_budget"} and "FDIDM" in self.config.waveforms:
            raise ValueError("FDIDM dynamic experiments require the full_mmse receiver")
        if self.config.scenario == "increasing_dynamics":
            cfg = self.context.config
            orbital = cfg.carrier_frequency_hz * cfg.velocity_kmh / 3.6 / C_LIGHT
            signed_residual = orbital * (1-cfg.compensation_ratio) * np.asarray(cfg.radial_projection_values) + cfg.residual_cfo_hz
            residual = np.abs(signed_residual)
            crosses_zero = np.any((signed_residual[:-1] < 0) & (signed_residual[1:] > 0)) or np.any((signed_residual[:-1] > 0) & (signed_residual[1:] < 0))
            if crosses_zero or np.any(np.diff(residual) < -1e-8) or np.any(np.diff(cfg.doppler_spread_hz_values) < -1e-8):
                raise ValueError("递增压力实验要求残余 CFO 绝对值和 Doppler 扩展 non-decreasing")
        self.frame_samples = frame_sample_count(self.waveform_config, self.context)
        self.frame_count = int(math.floor(self.context.config.duration_s * self.context.config.sample_rate_hz / self.frame_samples + 1e-10))
        if self.frame_count < self.config.window_count:
            raise ValueError("Duration must contain at least one complete frame per statistics window")
        if self.frame_count * len(self.config.ebn0_db_values) * self.config.repetitions > 20000:
            raise ValueError("Experiment exceeds 20000 frames; reduce duration, SNR points or repetitions")
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._windows = []
        self._phase_bins = {}
        self._traces = {}
        self._contexts = []
        self._state = {"status": "ready", "error": "", "run_id": self.context.run_id,
                       "trajectory_id": self.context.trajectory_id, "windows": [], "phase_summary": [],
                       "progress_summary": [], "done": False,
                       "experiment_config": asdict(self.config), "waveform_config": asdict(self.waveform_config),
                       "channel_config": asdict(self.context.config), "progress": 0.0}

    def start(self):
        if self._thread is not None:
            raise RuntimeError("A dynamic NTN job can only be started once")
        self._thread = threading.Thread(target=self._run, daemon=True, name="dynamic-ntn")
        self._thread.start()

    def stop(self):
        self._stop.set()

    def wait(self, timeout=5.0):
        worker = self._thread
        if worker is None or worker.ident is None:
            return
        if worker is threading.current_thread():
            raise RuntimeError("Cannot join the dynamic NTN worker from itself")
        worker.join(timeout)
        if worker.is_alive():
            raise TimeoutError("动态 NTN 仿真仍在停止，请稍后重试")

    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self):
        with self._lock:
            # Window dictionaries are append-only and never mutated after publish.
            return {**self._state, "windows": list(self._windows)}

    def channel_trace_for(self, repetition):
        """Read a prepared display trace; never evaluate channel state in UI."""
        with self._lock:
            return self._traces.get(repetition)

    def _publish(self, **values):
        with self._lock:
            self._state.update(values)

    def _run(self):
        total = self.config.repetitions * len(self.config.ebn0_db_values) * self.config.window_count
        completed = 0
        try:
            self._publish(status="running")
            for repetition in range(self.config.repetitions):
                if self._stop.is_set():
                    raise InterruptedError()
                context = self.context if repetition == 0 else DynamicNTNRunContext.create(
                    replace(self.context.config, seed=self.context.config.seed + repetition))
                self._contexts.append(context)
                trace = _channel_trace(context)
                with self._lock:
                    self._traces[repetition] = trace
                    self._state.update(trajectory_id=context.trajectory_id, repetition=repetition,
                                       channel_trace=trace)
                for snr in self.config.ebn0_db_values:
                    link = replace(self.waveform_config, ebn0_db=snr, seed=self.waveform_config.seed + repetition)
                    adaptive_state = {}
                    for window_index, frames in enumerate(np.array_split(np.arange(self.frame_count), self.config.window_count)):
                        rows = _empty_metrics(self.config.waveforms)
                        window_phases = {}
                        alpha_history = []
                        adaptive_events = []
                        receiver_diagnostics = []
                        for index in frames:
                            if self._stop.is_set():
                                raise InterruptedError()
                            frame = simulate_dynamic_frame(context, int(index), self.config.waveforms,
                                                           config=link, stop_event=self._stop,
                                                           adaptive_state=adaptive_state)
                            if link.csi_mode == "pilot_tracking" or link.receiver_mode == "domain_budget":
                                metadata = frame.get("metadata", {})
                                receiver_diagnostics.append({"frame_index": int(index),
                                    **{key: value for key, value in metadata.items() if key.startswith("pilot_")},
                                    "waveforms": {name: {key: value for key, value in measured.items()
                                        if key in {"receiver_method", "receiver_coefficients_per_row", "receiver_iterations_max",
                                                   "retained_energy_fraction", "residual_energy_fraction"}}
                                        for name, measured in frame["waveforms"].items()}})
                            if frame.get("adaptive_event") is not None:
                                adaptive_events.append(frame["adaptive_event"])
                            frame_start = int(index)*self.frame_samples/context.config.sample_rate_hz
                            frame_end = (int(index)+1)*self.frame_samples/context.config.sample_rate_hz
                            progress = (frame_start + frame_end)/(2*context.config.duration_s)
                            low, high = context.config.stage_bounds
                            stage_index = 0 if progress < low else (1 if progress <= high else 2)
                            phase_key = (repetition, snr, stage_index)
                            phase = window_phases.setdefault(phase_key, {
                                "run_id": self.context.run_id, "trajectory_id": context.trajectory_id,
                                "repetition": repetition, "ebn0_db": snr, "stage_index": stage_index,
                                "receiver_mode": link.receiver_mode, "csi_mode": link.csi_mode,
                                "stage": _STAGES[stage_index], "classification": "frame_midpoint",
                                "progress_start": (0.0, low, high)[stage_index],
                                "progress_end": (low, high, 1.0)[stage_index],
                                "time_start_s": frame_start, "time_end_s": frame_end, "frames": 0,
                                "waveforms": _empty_metrics(self.config.waveforms)})
                            phase["time_end_s"] = frame_end
                            phase["frames"] += 1
                            for name in self.config.waveforms:
                                measured = frame["waveforms"][name]
                                _add_metrics(rows[name], measured)
                                _add_metrics(phase["waveforms"][name], measured)
                                if name == "FDIDM":
                                    alpha_history.append({"frame_index": int(index),
                                                          "alpha": measured.get("alpha", link.fdidm_alpha),
                                                          "beta": measured.get("beta", link.fdidm_beta)})
                        if self._stop.is_set():
                            raise InterruptedError()
                        start_s = int(frames[0]) * self.frame_samples / context.config.sample_rate_hz
                        end_s = (int(frames[-1]) + 1) * self.frame_samples / context.config.sample_rate_hz
                        for row in rows.values():
                            row.update(time_start_s=start_s, time_end_s=end_s)
                            _finish_metrics(row)
                        midpoint = (start_s + end_s) / 2
                        state = context.state_at(midpoint)
                        window = {"run_id": self.context.run_id, "trajectory_id": context.trajectory_id,
                                  "repetition": repetition, "ebn0_db": snr, "window_index": window_index,
                                  "receiver_mode": link.receiver_mode, "csi_mode": link.csi_mode,
                                  "time_start_s": start_s, "time_end_s": end_s,
                                  "progress_start": start_s / context.config.duration_s,
                                  "progress_end": end_s / context.config.duration_s,
                                  "channel": _json_value(state), "waveforms": rows,
                                   "fdidm_parameters": alpha_history, "adaptive_events": adaptive_events,
                                   "receiver_diagnostics": receiver_diagnostics}
                        completed += 1
                        with self._lock:
                            self._windows.append(window)
                            for key, phase in window_phases.items():
                                if key not in self._phase_bins:
                                    self._phase_bins[key] = phase
                                else:
                                    accumulated = self._phase_bins[key]
                                    accumulated["time_end_s"] = phase["time_end_s"]
                                    accumulated["frames"] += phase["frames"]
                                    for name in self.config.waveforms:
                                        _add_metrics(accumulated["waveforms"][name], phase["waveforms"][name])
                            self._state.update(progress=completed / total, trajectory_id=context.trajectory_id,
                                               current_time_s=end_s, pass_progress=end_s / context.config.duration_s,
                                               stage=_json_value(context.state_at(min(end_s, context.config.duration_s))["stage"]),
                                               repetition=repetition, ebn0_db=snr,
                                               phase_summary=_phase_summary(self._phase_bins))
                    # Do not mix early windows from more runs than late ones.
                    self._publish(progress_summary=_progress_summary(
                        self.snapshot()["windows"], self.config.waveforms,
                        self.config.ebn0_db_values, self.config.window_count))
            self._publish(status="completed", done=True)
        except InterruptedError:
            self._publish(status="cancelled", done=True)
        except Exception as exc:
            self._publish(status="error", error=f"{type(exc).__name__}: {exc}", done=True)

    def export_result(self):
        snapshot = self.snapshot()
        contexts = self._contexts or [self.context]
        # Never derive confidence intervals from unfinished trajectories.
        completed_groups = _complete_trajectory_windows(snapshot["windows"], self.config.window_count)
        formal_windows = [window for group in completed_groups.values() for window in group.values()]
        return _json_value({"schema": EXPERIMENT_VERSION, **snapshot,
                            "trajectories": [c.export_trajectory() for c in contexts],
                            "summary": _trajectory_summary(formal_windows, self.config.waveforms, self.config.ebn0_db_values),
                            "progress_summary": _progress_summary(formal_windows, self.config.waveforms,
                                                                  self.config.ebn0_db_values, self.config.window_count),
                            "frame_samples": self.frame_samples, "frames_per_trajectory": self.frame_count,
                            "unused_tail_s": self.context.config.duration_s - self.frame_count * self.frame_samples / self.context.config.sample_rate_hz,
                            "assumptions": {"power_units": "normalized complex baseband energy per sample",
                                            "noise": "variance=complete_frame_energy/(information_bits*10**(EbN0_dB/10))",
                                            "timing": "ideal frame timing; ordinary CP; explicit finite fractional-delay FIR",
                                            "ser": "actual QAM hard decisions; zero remains zero",
                                            "interval_unit": "independent complete trajectories"}})


def save_dynamic_result(path, result):
    """CSV is self-contained: exact trajectory records plus normal metric columns."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        path.write_text(json.dumps(_json_value(result), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return
    columns = ["record_type", "trajectory_index", "trajectory_id", "repetition", "ebn0_db", "waveform",
               "time_start_s", "time_end_s", "progress_start", "progress_end", "ser", "ber", "evm_percent",
               *_COUNT_FIELDS, *_ENERGY_FIELDS, "sample_count", "tx_power", "rx_power", "information_rate_bps",
               "orbital_doppler_hz", "residual_cfo_hz", "doppler_spread_hz", "path_loss_db",
               "stage", "classification", "frames", "receiver_method", "receiver_iterations_max",
               "receiver_complexity_proxy", "receiver_mode", "csi_mode", "scope", "trajectory_count",
               "ber_ci95", "ser_ci95", "payload_json"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        metadata = {k: v for k, v in result.items()
                    if k not in {"windows", "trajectories", "channel_trace", "phase_summary", "progress_summary"}}
        writer.writerow({"record_type": "experiment", "payload_json": json.dumps(_json_value(metadata), allow_nan=False)})
        for index, trajectory in enumerate(result.get("trajectories", [])):
            writer.writerow({"record_type": "trajectory", "trajectory_index": index,
                             "payload_json": json.dumps(trajectory, allow_nan=False)})
        for window in result.get("windows", []):
            for name, values in window["waveforms"].items():
                writer.writerow({**window, **window.get("channel", {}), **values, "waveform": name,
                                 "record_type": "window", "payload_json": json.dumps(window, allow_nan=False)})
        for phase in result.get("phase_summary", []):
            for name, values in phase["waveforms"].items():
                writer.writerow({**phase, **values, "waveform": name, "record_type": "phase",
                                 "payload_json": json.dumps(phase, allow_nan=False)})
        for window in result.get("progress_summary", []):
            for name, values in window["waveforms"].items():
                writer.writerow({**window, **values, "waveform": name, "record_type": "progress",
                                 "payload_json": json.dumps(window, allow_nan=False)})


def load_dynamic_trajectory(path):
    """Import standalone trajectory JSON or a full experiment JSON/CSV."""
    path = Path(path)
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Trajectory file exceeds 64 MiB")
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            payload = next((json.loads(row["payload_json"]) for row in csv.DictReader(stream)
                            if row.get("record_type") == "trajectory"), None)
        if payload is None:
            raise ValueError("CSV has no complete trajectory record")
    else:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if "trajectories" in payload:
            if payload.get("schema") != EXPERIMENT_VERSION or not payload["trajectories"]:
                raise ValueError("Unsupported experiment schema or missing trajectory")
            payload = payload["trajectories"][0]
    return DynamicNTNRunContext.from_trajectory(payload)
