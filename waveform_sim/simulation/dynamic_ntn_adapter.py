"""Actual, paired waveform transmissions through one frozen dynamic NTN run.

The legacy static/standalone transceivers are intentionally left untouched.
Pilot CSI uses only the common training observation and known delay kernels.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from waveform_sim.core.modem import bits_per_symbol, qam_modulate, qam_demodulate
from waveform_sim.core.transforms import fdidm_modulate, fdidm_demodulate, gamma_matrix
from waveform_sim.simulation.compare_scan_backend import (
    ScanConfig, WaveformScanSimulator, _sparse_pcg_mmse,
    PRACTICAL_CG_MAX_ITERATIONS,
)
from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNChannel
from waveform_sim.simulation.fdidm_adaptive import DEFAULT_ADAPTIVE_CONFIG, FDIDMSimAdaptiveMixin
from waveform_sim.simulation.shared_waveform_benchmark import SharedWaveformBenchmark


@dataclass(frozen=True)
class DynamicWaveformConfig:
    fft_len: int = 16
    n_slots: int = 4
    cp_len: int = 8
    ebn0_db: float = 12.0
    mod_order: str = "QPSK"
    seed: int = 42
    csi_mode: str = "pilot"
    receiver_mode: str = "full_mmse"
    fdidm_alpha: float = 0.0
    fdidm_beta: float = 0.0
    fdidm_adaptive: bool = False
    afdm_c1: float | None = None
    afdm_c2: float | None = None
    pilot_blocks: int = 1
    receiver_row_budget: int = 7
    receiver_iterations: int = 8

    def validated(self):
        scan = ScanConfig(self.fft_len, self.n_slots, self.cp_len,
                          channel_model="awgn", afdm_c1=self.afdm_c1,
                          afdm_c2=self.afdm_c2).validated()
        if scan.n_slots > 64 or scan.fft_len * scan.n_slots > 1024:
            raise ValueError("Dynamic resources are limited to 64 slots and 1024 QAM symbols per frame")
        modulation = {4: "QPSK", 16: "16QAM", 64: "64QAM"}.get(self.mod_order, str(self.mod_order).upper())
        bits_per_symbol(modulation)
        if isinstance(self.seed, (bool, np.bool_)) or not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        ebn0 = _finite(self.ebn0_db, "ebn0_db")
        if not -100 <= ebn0 <= 160:
            raise ValueError("ebn0_db must lie between -100 and 160")
        if self.csi_mode not in {"pilot", "pilot_tracking", "ideal"} or self.receiver_mode not in {"full_mmse", "practical", "domain_budget"}:
            raise ValueError("Unsupported dynamic CSI or receiver mode")
        for name, maximum in (("pilot_blocks", 9), ("receiver_row_budget", 1024), ("receiver_iterations", 64)):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        if self.csi_mode == "pilot_tracking" and self.pilot_blocks < 3:
            raise ValueError("Tracking CSI requires at least three common pilot blocks")
        if self.receiver_mode == "domain_budget" and self.receiver_row_budget > scan.fft_len*scan.n_slots:
            raise ValueError("Receiver row budget exceeds the waveform resource count")
        if not isinstance(self.fdidm_adaptive, (bool, np.bool_)):
            raise ValueError("fdidm_adaptive must be boolean")
        if self.fdidm_adaptive and scan.fft_len * scan.n_slots > DEFAULT_ADAPTIVE_CONFIG["max_order"]:
            raise ValueError("adaptive FDIDM resource order exceeds the controller budget")
        for value in (self.fdidm_alpha, self.fdidm_beta):
            if not 0 <= _finite(value, "FDIDM index") <= 2:
                raise ValueError("FDIDM alpha/beta must lie in [0, 2]")
        return replace(self, fft_len=scan.fft_len, n_slots=scan.n_slots, cp_len=scan.cp_len,
                       mod_order=modulation, seed=int(self.seed), ebn0_db=ebn0, afdm_c1=scan.afdm_c1,
                       afdm_c2=scan.afdm_c2, fdidm_alpha=float(self.fdidm_alpha), fdidm_beta=float(self.fdidm_beta),
                       pilot_blocks=int(self.pilot_blocks), receiver_row_budget=int(self.receiver_row_budget),
                       receiver_iterations=int(self.receiver_iterations))


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _check_cancel(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError("Dynamic NTN simulation cancelled")


def frame_sample_count(config, context):
    """Charged samples: all common training blocks, payload CPs and FIR flush."""
    cfg = config.validated()
    channel = DynamicNTNChannel(context)
    if cfg.cp_len < channel.max_delay_samples:
        raise ValueError("cp_len must cover the complete fractional-delay kernel support")
    return (cfg.n_slots + cfg.pilot_blocks) * (cfg.fft_len + cfg.cp_len) + channel.max_delay_samples


def pilot_slot_indices(n_slots, pilot_blocks):
    """A single leading pilot retains the historical layout exactly."""
    if pilot_blocks == 1:
        return (0,)
    return tuple(int(v) for v in np.ceil(np.linspace(0, n_slots+pilot_blocks-1, pilot_blocks)))


def _prefix(blocks, cp):
    return np.concatenate((blocks[:, -cp:], blocks), axis=1) if cp else blocks.copy()


def _transmit(simulator, name, symbols, alpha, beta):
    if name != "FDIDM":
        return simulator._transmit(name, symbols)
    tf = fdidm_modulate(symbols.reshape(-1), simulator.M, simulator.T, alpha, beta)
    return np.fft.ifft(tf.reshape(simulator.T, simulator.M), axis=1, norm="ortho")


def _receive(simulator, name, time_symbols, alpha, beta):
    if name != "FDIDM":
        return simulator._receive(name, time_symbols).reshape(-1)
    tf = np.fft.fft(time_symbols, axis=1, norm="ortho")
    return fdidm_demodulate(tf.reshape(-1), simulator.M, simulator.T, alpha, beta)


def _pilot_matrix(channel, pilot, received, m, cp):
    # Identical path kernels cannot be distinguished by a single training block.
    # Estimate their sum, then regularize near-collinear fractional-delay columns.
    kernels = {}
    for delay, kernel in zip(channel.integer_delays, channel.path_kernels):
        key = (int(delay), np.asarray(kernel).tobytes())
        kernels[key] = (int(delay), np.asarray(kernel))
    rows = np.arange(m)
    operators = []
    for delay, kernel in kernels.values():
        h = np.zeros((m, m), dtype=np.complex128)
        for offset, value in enumerate(kernel):
            h[rows, (rows - delay - offset) % m] += value
        operators.append(h)
    useful = pilot[cp:cp + m]
    design = np.column_stack([h @ useful for h in operators])
    u, s, vh = np.linalg.svd(design, full_matrices=False)
    ridge = max(float(s[0] ** 2) * 1e-8, 1e-30)
    gains = vh.conj().T @ ((s / (s * s + ridge)) * (u.conj().T @ received))
    return sum((gain * h for gain, h in zip(gains, operators)), np.zeros((m, m), complex))


class _EstimatedCSIScore:
    """Search-only Gaussian prediction for the actual full LMMSE receiver.

    This contains estimated CSI, never physical gains or future samples. The
    existing coarse/fine optimizer accepts its small ``evaluate`` interface.
    """
    def __init__(self, matrices, scale, noise_variance, simulator, mod_order):
        m, t = simulator.M, simulator.T
        self.m, self.t, self.mod_order = m, t, mod_order
        self.error_tf = np.zeros((t, m, m), complex)
        identity = np.eye(m)
        for slot, h in enumerate(matrices):
            a = scale * h
            w = np.linalg.solve(a.conj().T @ a + noise_variance * identity + 1e-12 * identity,
                                a.conj().T)
            residual = w @ a - identity
            covariance = residual @ residual.conj().T + noise_variance * (w @ w.conj().T)
            self.error_tf[slot] = simulator.F @ covariance @ simulator.Fh

    def evaluate(self, waveform, snr_db, alpha, beta):
        spatial = gamma_matrix(self.m, alpha)
        diagonal = np.real(np.sum(spatial.conj()[None, :, :] * (self.error_tf @ spatial), axis=1))
        variance = np.maximum((np.abs(gamma_matrix(self.t, -beta)) ** 2).T @ diagonal, 0)
        order = 2 ** bits_per_symbol(self.mod_order)
        return {"ser": float(np.mean(SharedWaveformBenchmark.qam_ser_from_error_variance(variance, order)))}


def _adaptive_update(state, snapshot, cfg, frame_index, stop_event):
    settings = {**DEFAULT_ADAPTIVE_CONFIG, **state.get("config", {})}
    history = state.setdefault("history", [])
    history.append(snapshot)
    del history[:-max(1, int(settings["window_frames"]))]
    interval = max(1, int(settings["interval_frames"]))
    if (frame_index + 1) % interval:
        return None
    count = max(1, min(len(history), int(settings["ensemble_snapshots"])))
    snapshots = [history[i] for i in np.linspace(0, len(history) - 1, count, dtype=int)]
    alpha, beta = state["alpha"], state["beta"]
    recommendation = SharedWaveformBenchmark.optimize_fdidm_over_ensemble(
        snapshots, cfg.ebn0_db, alpha, beta, settings["coarse_step"], settings["fine_step"],
        settings["decision_ser_floor"], stop_event)
    _check_cancel(stop_event)
    candidate = (recommendation["recommended_alpha"], recommendation["recommended_beta"])
    anchor = state.get("candidate")
    stable = FDIDMSimAdaptiveMixin._adaptive_same_search_region(
        anchor, candidate, (alpha, beta), max(settings["coarse_step"], settings["fine_step"]))
    state["stable_count"] = state.get("stable_count", 0) + 1 if stable else 1
    if not stable:
        state["candidate"] = candidate
    else:
        state.setdefault("candidate", candidate)
    cooldown = frame_index - state.get("last_switch_frame", -10**9) >= int(settings["cooldown_frames"])
    ready = (state["stable_count"] >= int(settings["stability_evals"]) and cooldown
             and recommendation["predicted_improvement_db"] >= float(settings["min_improvement_db"])
             and sum(abs(a - b) for a, b in zip(candidate, (alpha, beta))) >= 0.5 * settings["fine_step"])
    event = {**recommendation, "frame_index": frame_index, "effective_frame_index": frame_index + 1,
             "from_alpha": alpha, "from_beta": beta, "applied": bool(ready and settings["auto_apply"]),
             "prediction_source": "past_common_pilot_estimated_csi",
             "receiver_policy": "full_lmmse_time_domain", "support_selection_source": "estimated_csi",
             "search_mode": "estimated_csi_coarse_fine_full_lmmse"}
    if event["applied"]:
        state["alpha"], state["beta"] = candidate
        state["last_switch_frame"], state["stable_count"] = frame_index, 0
        state.pop("candidate", None)
    state.setdefault("events", []).append(event)
    del state["events"][:-int(settings["history_limit"])]
    return event


def simulate_dynamic_frame(context, frame_index, waveforms=("OFDM", "OTFS", "AFDM"),
                           config=DynamicWaveformConfig(), stop_event=None, adaptive_state=None):
    """Return a complete paired frame, or raise without returning a partial set.

    ``adaptive_state`` is caller-owned and specific to one frozen run. FDIDM
    switches take effect on the next frame; all waveform samples in this frame
    use the same bits, physical time, training, unit noise and energy budgets.
    """
    _check_cancel(stop_event)
    cfg = config.validated()
    if isinstance(frame_index, (bool, np.bool_)) or not isinstance(frame_index, (int, np.integer)) or frame_index < 0:
        raise ValueError("frame_index must be a non-negative integer")
    names = tuple(dict.fromkeys([waveforms.upper()] if isinstance(waveforms, str) else (str(n).upper() for n in waveforms)))
    if not names or any(n not in {"FDIDM", "OFDM", "OTFS", "AFDM"} for n in names):
        raise ValueError("Unsupported dynamic waveform selection")
    if cfg.receiver_mode in {"practical", "domain_budget"} and "FDIDM" in names:
        raise ValueError("FDIDM dynamic experiments require the full_mmse receiver")
    if cfg.fdidm_adaptive and "FDIDM" in names and adaptive_state is None:
        raise ValueError("adaptive FDIDM requires a run-owned adaptive_state dictionary")
    channel = DynamicNTNChannel(context)
    frame_samples = frame_sample_count(cfg, context)
    start, end = int(frame_index) * frame_samples, (int(frame_index) + 1) * frame_samples
    fs = float(context.config.sample_rate_hz)
    if end > math.floor(float(context.config.duration_s) * fs + 1e-7):
        raise ValueError("Complete frame lies outside the frozen run duration")
    simulator = WaveformScanSimulator(ScanConfig(cfg.fft_len, cfg.n_slots, cfg.cp_len,
        subcarrier_spacing=fs / cfg.fft_len, channel_model="awgn", afdm_c1=cfg.afdm_c1, afdm_c2=cfg.afdm_c2))
    m, t, cp = cfg.fft_len, cfg.n_slots, cfg.cp_len
    stride = m + cp
    pilot_slots = pilot_slot_indices(t, cfg.pilot_blocks)
    data_slots = tuple(slot for slot in range(t+cfg.pilot_blocks) if slot not in pilot_slots)
    total_bits = m * t * bits_per_symbol(cfg.mod_order)
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 0, int(frame_index)]))
    tx_bits = rng.integers(0, 2, total_bits, dtype=np.uint8)
    symbols = qam_modulate(tx_bits, cfg.mod_order).reshape(t, m)
    pilot_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 1, int(frame_index)]))
    pilot_qam = qam_modulate(pilot_rng.integers(0, 2, cfg.pilot_blocks * m * 2, dtype=np.uint8), "QPSK").reshape(cfg.pilot_blocks, m)
    pilot_blocks = _prefix(np.fft.ifft(pilot_qam, axis=1, norm="ortho"), cp)
    energy = float(frame_samples)
    pilot_energy, data_energy = energy*cfg.pilot_blocks/(t+cfg.pilot_blocks), energy*t/(t+cfg.pilot_blocks)
    for block in pilot_blocks:
        block *= math.sqrt((pilot_energy/cfg.pilot_blocks) / float(np.vdot(block, block).real))
    pilot = pilot_blocks.reshape(-1)
    variance = energy / (total_bits * 10 ** (cfg.ebn0_db / 10))
    noise_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 2, int(frame_index)]))
    noise = math.sqrt(variance / 2) * (noise_rng.standard_normal(frame_samples) + 1j * noise_rng.standard_normal(frame_samples))
    if cfg.pilot_blocks == 1:
        pilot_received = channel.apply_channel(pilot, start_sample=start) + noise[:stride]
        pilot_received_blocks = pilot_received.reshape(1, stride)
    else:
        # CP covers the full FIR support, so useful pilot observations are
        # independent of the preceding data. This common component gives the
        # exact same useful observations as each actual paired transmission.
        training_component = np.zeros(frame_samples, complex)
        for slot, block in zip(pilot_slots, pilot_blocks):
            training_component[slot*stride:(slot+1)*stride] = block
        observation = channel.apply_channel(training_component, start_sample=start) + noise
        pilot_received_blocks = np.asarray([observation[slot*stride:(slot+1)*stride] for slot in pilot_slots])
        pilot_received = pilot_received_blocks.reshape(-1)
    tracking_metadata = {}
    if cfg.csi_mode == "pilot_tracking":
        from .dynamic_ntn_tracking import estimate_tracking_matrices
        from .leo_ntn_channel import C_LIGHT

        public = context.config
        orbital = public.carrier_frequency_hz*(public.velocity_kmh/3.6)/C_LIGHT
        frequency_bound = (orbital*(1-public.compensation_ratio)*max(abs(v) for v in public.radial_projection_values)
                           + abs(public.residual_cfo_hz) + max(public.doppler_spread_hz_values))
        estimated_matrices, tracking_metadata = estimate_tracking_matrices(
            pilot_blocks[:, cp:], pilot_received_blocks[:, cp:], pilot_slots, data_slots,
            cp_len=cp, integer_delays=channel.integer_delays, path_kernels=channel.path_kernels,
            sample_rate_hz=fs, frequency_bound_hz=frequency_bound,
            noise_variance=variance, doppler_spread_bound_hz=max(public.doppler_spread_hz_values),
            stop_event=stop_event)
        estimated = estimated_matrices
    else:
        estimated = _pilot_matrix(channel, pilot_blocks[0], pilot_received_blocks[0, cp:], m, cp)
        estimated_matrices = [estimated]*t
    receiver_matrices = ([channel.channel_matrix(start, m, cp, slot_index=slot) for slot in data_slots]
                         if cfg.csi_mode == "ideal" else estimated_matrices)
    decompositions = ([np.linalg.eigh(h.conj().T @ h) for h in receiver_matrices]
                      if cfg.receiver_mode == "full_mmse" else None)
    alpha, beta = cfg.fdidm_alpha, cfg.fdidm_beta
    pending_adaptive = None
    if cfg.fdidm_adaptive and "FDIDM" in names:
        pending_adaptive = {**adaptive_state,
                            "history": list(adaptive_state.get("history", [])),
                            "events": list(adaptive_state.get("events", []))}
        identity = (context.run_id, cfg)
        if adaptive_state.get("run_context", identity) != identity:
            raise ValueError("adaptive_state belongs to a different frozen run or resource configuration")
        if frame_index <= adaptive_state.get("last_frame_index", -1):
            raise ValueError("adaptive frames must advance monotonically")
        pending_adaptive["run_context"] = identity
        pending_adaptive.setdefault("alpha", alpha)
        pending_adaptive.setdefault("beta", beta)
        alpha, beta = float(pending_adaptive["alpha"]), float(pending_adaptive["beta"])
        if any(not np.isfinite(v) or not 0 <= v <= 2 for v in (alpha, beta)):
            raise ValueError("adaptive FDIDM indices must lie in [0, 2]")
    output = {}
    adaptive_snapshot = None
    for name in names:
        _check_cancel(stop_event)
        raw = _prefix(_transmit(simulator, name, symbols, alpha, beta), cp).reshape(-1)
        scale = math.sqrt(data_energy / float(np.vdot(raw, raw).real))
        if cfg.pilot_blocks == 1:
            tx = np.concatenate((pilot, scale * raw, np.zeros(channel.max_delay_samples, complex)))
        else:
            tx = np.zeros(frame_samples, complex)
            for slot, block in zip(pilot_slots, pilot_blocks):
                tx[slot*stride:(slot+1)*stride] = block
            for slot, block in zip(data_slots, (scale*raw).reshape(t, stride)):
                tx[slot*stride:(slot+1)*stride] = block
        clean = channel.apply_channel(tx, start_sample=start)
        received = clean + noise
        useful = np.asarray([received[slot*stride+cp:(slot+1)*stride] for slot in data_slots])
        iterations_max = complexity = 0
        domain_diagnostics = {}
        if cfg.receiver_mode == "domain_budget":
            from .dynamic_domain_receiver import decode_domain_budget

            decoded, domain_diagnostics = decode_domain_budget(
                name, useful, np.asarray(receiver_matrices), simulator, scale, variance,
                cfg.receiver_row_budget, cfg.receiver_iterations, stop_event)
            receiver_method = domain_diagnostics.get("receiver_method", "waveform_domain_pcg_lmmse")
            coefficients_per_row = domain_diagnostics.get("receiver_coefficients_per_row", cfg.receiver_row_budget)
            iterations_max = domain_diagnostics.get("receiver_iterations_max", 0)
            complexity = domain_diagnostics.get("receiver_complexity_proxy", 0)
        elif cfg.receiver_mode == "practical" and name == "OFDM":
            decoded_blocks = []
            for slot, h in enumerate(receiver_matrices):
                _check_cancel(stop_event)
                diagonal = scale * np.diag(simulator.F @ h @ simulator.Fh)
                observation = np.fft.fft(useful[slot], norm="ortho")
                decoded_blocks.append(observation * diagonal.conj() /
                                      (np.abs(diagonal)**2 + variance + 1e-12))
            decoded = np.asarray(decoded_blocks).reshape(-1)
            receiver_method, coefficients_per_row, complexity = "ofdm_one_tap", 1, t*m
        elif cfg.receiver_mode == "practical":
            decoded_time = []
            for slot, h in enumerate(receiver_matrices):
                _check_cancel(stop_event)
                estimate, iterations, applications = _sparse_pcg_mmse(
                    h, useful[slot], scale, variance, 1e-12,
                    max_iterations=PRACTICAL_CG_MAX_ITERATIONS, stop_event=stop_event)
                decoded_time.append(estimate)
                iterations_max = max(iterations_max, iterations)
                complexity += applications
            decoded = _receive(simulator, name, np.asarray(decoded_time), alpha, beta)
            receiver_method = "sparse_pcg_lmmse"
            coefficients_per_row = int(math.ceil(complexity / (t*m)))
        else:
            decoded_time = []
            for slot, h in enumerate(receiver_matrices):
                _check_cancel(stop_event)
                eigenvalues, eigenvectors = decompositions[slot]
                rhs = scale * h.conj().T @ useful[slot]
                denominator = scale * scale * np.maximum(eigenvalues, 0) + variance + 1e-12
                decoded_time.append(eigenvectors @ ((eigenvectors.conj().T @ rhs) / denominator))
            decoded = _receive(simulator, name, np.asarray(decoded_time), alpha, beta)
            receiver_method, coefficients_per_row, complexity = "full_lmmse_time_domain", m, t*m**3
        rx_bits = qam_demodulate(decoded, cfg.mod_order)
        errors = rx_bits != tx_bits
        symbol_errors = int(np.count_nonzero(np.any(errors.reshape(-1, bits_per_symbol(cfg.mod_order)), axis=1)))
        reference = symbols.reshape(-1)
        evm_error = float(np.sum(np.abs(decoded - reference) ** 2))
        reference_energy = float(np.sum(np.abs(reference) ** 2))
        output[name] = {"waveform": name, "symbol_errors": symbol_errors, "total_symbols": m * t,
            "bit_errors": int(np.count_nonzero(errors)), "total_bits": total_bits,
            "ser": symbol_errors / (m * t), "ber": float(np.mean(errors)),
            "evm_error_energy": evm_error, "reference_energy": reference_energy,
            "evm_percent": 100 * math.sqrt(evm_error / reference_energy),
            "tx_energy": float(np.vdot(tx, tx).real), "rx_energy": float(np.vdot(received, received).real),
            "rx_clean_energy": float(np.vdot(clean, clean).real), "sample_count": frame_samples,
            "tx_power": float(np.mean(np.abs(tx) ** 2)), "rx_power": float(np.mean(np.abs(received) ** 2)),
            "alpha": alpha if name == "FDIDM" else None, "beta": beta if name == "FDIDM" else None,
            "data_scale": scale, "tx_bits": tx_bits.copy(), "rx_bits": rx_bits,
            "tx_symbols": reference.copy(), "rx_symbols": decoded, "tx_samples": tx,
            "rx_samples": received, "rx_clean_samples": clean, "noise_samples": noise.copy(),
            "estimated_channel": estimated.copy(), "csi_mode": cfg.csi_mode,
            "receiver_method": receiver_method, "receiver_coefficients_per_row": coefficients_per_row,
            "receiver_iterations_max": iterations_max, "receiver_complexity_proxy": complexity,
            "afdm_c1": cfg.afdm_c1, "afdm_c2": cfg.afdm_c2}
        output[name].update(domain_diagnostics)
        if name == "FDIDM" and cfg.fdidm_adaptive:
            adaptive_snapshot = _EstimatedCSIScore(estimated_matrices, scale, variance, simulator, cfg.mod_order)
    _check_cancel(stop_event)
    event = (_adaptive_update(pending_adaptive, adaptive_snapshot, cfg, int(frame_index), stop_event)
             if adaptive_snapshot is not None else None)
    if adaptive_snapshot is not None:
        pending_adaptive["last_frame_index"] = int(frame_index)
        adaptive_state.clear()
        adaptive_state.update(pending_adaptive)
    return {"waveforms": output, "frame_index": int(frame_index), "start_sample": start, "end_sample": end,
        "frame_samples": frame_samples, "start_time_s": start / fs, "end_time_s": end / fs,
        "pilot_energy": pilot_energy, "data_energy": data_energy, "noise_variance": variance,
        "pilot_samples": pilot.copy(), "pilot_received": pilot_received.copy(),
        "pilot_received_useful": pilot_received_blocks[:, cp:].copy(),
        "pilot_slots": pilot_slots, "data_slots": data_slots,
        "adaptive_event": event, "metadata": {"csi_mode": cfg.csi_mode, "receiver_mode": cfg.receiver_mode,
        "comparison_scope": ("waveform_and_receiver_structure" if cfg.receiver_mode == "practical" else
                             "common_waveform_domain_budget" if cfg.receiver_mode == "domain_budget" else "common_full_lmmse_reference"),
        "receiver_budget_note": "decoder coefficient/application proxy only; excludes CSI, matrix construction and transforms; not measured FLOPs or runtime",
        "pilot_tracking": "one static training snapshot; no within-frame Doppler/ICI tracking",
        "ideal_csi_reference": cfg.csi_mode == "ideal", "prefix": "ordinary_cp",
        "pilot_blocks": cfg.pilot_blocks, "pilot_slots": pilot_slots, "data_slots": data_slots,
        "pilot_overhead_fraction": cfg.pilot_blocks/(t+cfg.pilot_blocks),
        "decode_delay_samples": frame_samples,
        "receiver_row_budget": cfg.receiver_row_budget, "receiver_iteration_budget": cfg.receiver_iterations,
        "guard_samples": channel.max_delay_samples,
        "receiver_assumptions": "known timing, delay kernels and transmit scaling; no oracle Doppler in pilot CSI",
        "power_units": "normalized_reference", "snr_axis": "Eb/N0 including pilot, CP and guard energy",
        **tracking_metadata}}
