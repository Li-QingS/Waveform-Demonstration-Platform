# -*- coding: utf-8 -*-

from __future__ import annotations

import logging
import hashlib
import math
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np

from waveform_sim.gmi.model import ChannelState, ExperimentResources, ReceiverSpec
from waveform_sim.gmi.selector import RobustnessProfile

from .stream import SampleRing as _SampleRing
from .channel import NTNTDLChannel as _NTNTDLChannel
from .fec import FECMixin
from .fdidm_adaptive import FDIDMAdaptiveMixin, GMIAdaptiveController
from .timing import (
    DEFAULT_MIN_ABS_DELAY,
    FractionalDelayEstimate,
    estimate_fractional_delay,
    fractional_delay_correct,
)
from .evidence import (
    KnownSymbolMetrics,
    PilotFitMetrics,
    TxPowerContract,
    TxPowerMetrics,
    create_power_contract,
    frame_structure_metrics,
    measure_known_symbols,
    measure_pilot_fit,
    scale_waveform_to_rms,
)


def project_log_directory() -> Path:
    """Return the repository-local directory used for FDIDM log exports."""
    return Path(__file__).resolve().parents[2] / "log"


# Host-side guard for the FDIDM RF validation path.  UHD/daughterboard
# reported ranges are intentionally not used as the safety policy: a device
# can advertise a wider range than is appropriate for an antenna or direct
# loopback bench.  The limit is a *configuration ceiling*, not a claim about
# radiated power; the waveform peak limiter and external attenuation remain
# mandatory for a direct RF connection.
FDIDM_GAIN_MIN_DB = 0.0
FDIDM_GAIN_MAX_DB = 45.0


def validate_fdidm_gain(value: Any, *, name: str = "gain") -> float:
    """Validate and normalize one FDIDM TX/RX gain setting.

    Keeping this check at every public entry point (constructor, ``configure``
    and the live setters) prevents an out-of-range value from bypassing the
    UI and reaching UHD.  Non-finite values are rejected explicitly because
    ``float('nan')`` would otherwise make comparisons and change detection
    unreliable.
    """

    try:
        gain = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric dB value") from exc
    if not math.isfinite(gain):
        raise ValueError(f"{name} must be finite")
    if gain < FDIDM_GAIN_MIN_DB or gain > FDIDM_GAIN_MAX_DB:
        raise ValueError(
            f"{name} must be between {FDIDM_GAIN_MIN_DB:.0f} and "
            f"{FDIDM_GAIN_MAX_DB:.0f} dB (FDIDM host limit)"
        )
    return gain


@dataclass
class WaveformBuildResult:
    """Complete deterministic build result before it is committed to runtime."""

    text: str
    payload: bytes
    frame: bytes
    frame_bits: np.ndarray
    coded_frame_bits: np.ndarray
    bits_frames: List[np.ndarray]
    first_x_cross: np.ndarray
    first_x_tf: np.ndarray
    tx_waveform: np.ndarray
    base_cycle_len: int
    uhd_repeats: int
    tdl_prerendered: bool
    power_metrics: TxPowerMetrics
    known_reference_symbols: np.ndarray


class _LegacyFDIDMHardwareTest(FECMixin, FDIDMAdaptiveMixin):
    # Public aliases make the host-side RF limit discoverable to UI and
    # integration callers without duplicating magic numbers.
    GAIN_MIN_DB = FDIDM_GAIN_MIN_DB
    GAIN_MAX_DB = FDIDM_GAIN_MAX_DB
    APP_MAGIC = b"MTPK"
    PILOT_SEED = 0xFD1D_0017  # deterministic pilot generator
    DEFAULT_PILOT_SYMBOL = (1.0 + 1.0j) / np.sqrt(2.0)
    ALPHA_BETA_SIGNALING_MODE = "shared_memory"  # Phase 1 only; see class docstring

    def __init__(
            self,
            carrier_freq: float = 2.4e9,
            samp_rate: float = 1_000_000.0,  # v17: 1 MHz is an integer divisor of B210's 52 MHz MCR
            tx_gain: float = 20.0,  # v17: lower default; loopback safety
            rx_gain: float = 20.0,  # v17: lower default; loopback safety
            device_type: str = "USRP B210",
            serial: Optional[str] = None,
            tx_antenna: str = "TX/RX",
            rx_antenna: str = "RX2",
            tx_text: str = "FDIDM OK",
            mod_order: str = "QPSK",
            equalizer: str = "MMSE",
            alpha: float = 0.5,
            beta: float = 1.0,
            fdidm_alpha: Optional[float] = None,
            fdidm_beta: Optional[float] = None,
            fdidm_m: int = 16,
            fdidm_n: int = 16,
            cp_len: int = 4,
            tx_frame_count: int = 4,
            inter_frame_guard_len: int = 64,
            evm_average_frames: int = 8,
            training_amplitude: float = 1.0,
            training_probe_guard_len: int = 16,  # legacy; ignored in v17
            max_full_htf_order: int = 4096,  # maximum order for full paper H_TF estimation
            channel_estimator: str = "full_htf",  # "full_htf" = paper Eq.(20)/(29) matrix receiver; "tdl_param" = software-TDL basis; "diag_tf" = fast diagnostic mode
            full_htf_update_interval_frames: int = 10000,  # kept for backward compatibility; one-shot mode ignores it
            full_htf_once: bool = False,
            process_interval_ms: float = 200.0,      # throttle heavy Python decoding to avoid UHD RX overflow
            usrp_buffer_frames: int = 2048,          # UHD streamer buffer hint for Windows/B210 stability
            tx_min_waveform_duration_ms: float = 500.0,  # repeat the FDIDM super-cycle into a long UHD-friendly vector
            tx_max_waveform_samples: int = 1_048_576,    # cap the Python list handed to vector_source_c
            tx_prerender_tdl_before_rf: bool = True,     # kept for API compatibility; TDL->RF is always pre-rendered
            enable_realtime_scheduling: bool = True,
            cfo_search_enable: bool = True,          # resolve repeated-preamble CFO aliases for high Doppler
            cfo_search_max_hz: float = 50_000.0,     # scan range for common Doppler / oscillator offset
            residual_cfo_max_hz: float = 5_000.0,    # sanity limit for pilot residual CFO refinement
            startup_settle_ms: float = 800.0,        # drop dirty RX/probe windows after every USRP start
            startup_settle_windows: int = 3,         # additional fresh probe vectors to ignore after start/reconfigure
            sync_half_len: Optional[int] = None,     # hardware default is long; offline fixtures may pin legacy geometry
            cfo_scan_min_score: float = 0.55,        # non-alias CFO must score at least this well without a lock/hint
            preamble_refine_min_score: float = 0.20, # require a known-preamble match before channel estimation
            cfo_scan_jump_guard_hz: float = 12_000.0,# reject low-score CFO jumps far from last good CFO/hint
            coding_scheme: str = "conv12",          # "none" or "conv12" (rate-1/2 convolutional + interleaver)
            coding_interleaver: bool = True,
            channel_mode: str = "rf",               # RF-only, RF->TDL, or TDL->RF; baseband-only loopback is disabled
            software_channel_model: Optional[str] = None,  # legacy alias; baseband-only TDL names map to RF->TDL
            log_to_stdout: bool = False,
            log_file_path: Optional[str] = None,
            debug_log_max_entries: int = 5000,
            # A bench RF link adds a group delay that is not an integer number
            # of samples.  Preamble correlation resolves the integer part; the
            # residual fraction is measured against the known pilot and
            # removed before channel estimation.
            enable_fractional_timing: bool = True,
            fractional_timing_min_abs: float = DEFAULT_MIN_ABS_DELAY,
            fractional_timing_half_taps: int = 16,
            # None keeps the UHD automatic analog filter choice.  An explicit
            # value removes a session-to-session non-determinism observed on
            # the B210, where the same 500 kS/s request produced a 56 MHz
            # analog bandwidth in one run and 1 MHz in the next.
            analog_bandwidth_hz: Optional[float] = None,
            tdl_rms_delay_spread_ns: float = 1000.0,
            tdl_doppler_hz: float = 0.0,             # common satellite Doppler shift applied to all taps
            tdl_doppler_spread_hz: float = 0.0,      # local scattering Doppler spread for Rayleigh taps
            tdl_snr_db: float = 35.0,
            tdl_seed: int = 0x38811,
            tdl_normalize_power: bool = True,
            # v28: parametric TDL receiver. It estimates path gains from one dense TF pilot,
            # then reconstructs H_TF from a known TDL-A/C/D delay/Doppler basis.
            tdl_param_num_sinusoids: int = 8,
            tdl_param_max_paths: int = 96,
            tdl_param_ridge: float = 1e-7,
            tdl_param_prune_db: float = -90.0,
            auto_tdl_param_for_software: bool = True,
            # Paper-guided, channel-adaptive alpha/beta control.  The optimizer
            # uses the measured H_TF and noise variance, evaluates the paper's
            # ZF/MMSE SER objective over alpha,beta in [0, 2], and publishes a
            # recommendation.  The UI applies it in its own thread so the RX
            # monitor never performs a live GNU Radio waveform swap.
            adaptive_alpha_beta_enable: bool = False,
            adaptive_alpha_beta_coarse_step: float = 0.25,
            adaptive_alpha_beta_fine_step: float = 0.05,
            adaptive_alpha_beta_interval_frames: int = 8,
            adaptive_alpha_beta_min_improvement_db: float = 0.5,
            adaptive_alpha_beta_stability_evals: int = 2,
            adaptive_alpha_beta_cooldown_frames: int = 16,
            adaptive_alpha_beta_max_order: int = 512,
            adaptive_alpha_beta_min_sync_metric: float = 0.30,
            adaptive_alpha_beta_require_good_frame: bool = False,
            adaptive_alpha_beta_rcond: float = 1e-6,
            gmi_adaptive_enable: bool = False,
            gmi_receiver_mode: str = "diagonal",
            gmi_catalogue_cap: int = 16,
            gmi_robustness_profile: str = "standard",
            **_legacy_ignored: Any,
    ):
        self.carrier_freq = float(carrier_freq)
        self.sample_rate = float(samp_rate)
        self.samp_rate = self.sample_rate
        self.tx_gain = validate_fdidm_gain(tx_gain, name="TX gain")
        self.rx_gain = validate_fdidm_gain(rx_gain, name="RX gain")
        self.device_type = str(device_type)
        self.serial = serial
        self.tx_antenna = str(tx_antenna)
        self.rx_antenna = str(rx_antenna)

        self.M = int(max(4, min(int(fdidm_m), 64)))
        self.N = int(max(1, min(int(fdidm_n), 64)))
        self.cp_len = int(max(0, min(int(cp_len), max(self.M - 1, 0))))
        self.alpha = float(alpha if fdidm_alpha is None else fdidm_alpha)
        self.beta = float(beta if fdidm_beta is None else fdidm_beta)
        self.mod_order = str(mod_order).upper()
        self.equalizer = str(equalizer).upper()
        if self.mod_order not in ("QPSK", "16QAM", "64QAM"):
            raise ValueError(f"Unsupported modulation: {self.mod_order}")
        if self.equalizer not in ("ZF", "MMSE"):
            raise ValueError(f"Unsupported equalizer: {self.equalizer}")
        self.bits_per_symbol = self._get_bits_per_symbol(self.mod_order)
        self.subcarrier_spacing = self.sample_rate / max(self.M, 1)

        self.tx_frame_count = int(max(1, min(int(tx_frame_count), 32)))
        self.inter_frame_guard_len = int(max(0, min(int(inter_frame_guard_len), 8192)))
        self.evm_average_frames = int(max(1, min(int(evm_average_frames), 128)))
        self.training_amplitude = float(max(0.05, min(float(training_amplitude), 4.0)))

        # Legacy parameters kept only so old UI calls do not break.
        self.training_probe_guard_len = int(max(0, min(int(training_probe_guard_len), 8192)))
        self.max_full_htf_order = int(max(16, max_full_htf_order))
        # Requested and effective estimators are tracked separately.
        # self.channel_estimator is always the backend-effective source of truth.
        self.requested_channel_estimator = self._normalize_channel_estimator(channel_estimator or "full_htf")
        self.channel_estimator = self.requested_channel_estimator
        self.estimator_effective_reason = "as_requested"
        self._estimator_forced_reason = ""
        self.full_htf_update_interval_frames = int(max(1, min(int(full_htf_update_interval_frames), 10_000)))
        self.full_htf_once = bool(full_htf_once)
        # Hardware channels can drift while a probe cycle is running.  A
        # one-shot full-H estimate is still available as an explicit opt-in,
        # but the safe default refreshes CSI on each complete training frame.
        self.process_interval_sec = max(0.03, float(process_interval_ms) / 1000.0)
        self.usrp_buffer_frames = int(max(32, min(int(usrp_buffer_frames), 4096)))
        self.tx_min_waveform_duration_ms = float(max(0.0, min(float(tx_min_waveform_duration_ms), 5000.0)))
        self.tx_max_waveform_samples = int(max(8192, min(int(tx_max_waveform_samples), 4_194_304)))
        self.tx_prerender_tdl_before_rf = True
        self.enable_realtime_scheduling = bool(enable_realtime_scheduling)
        self.cfo_search_enable = bool(cfo_search_enable)
        self.cfo_search_max_hz = float(max(0.0, min(float(cfo_search_max_hz), max(self.sample_rate / 2.0, 1.0))))
        self.residual_cfo_max_hz = float(max(0.0, min(float(residual_cfo_max_hz), max(self.sample_rate / 4.0, 1.0))))
        self._last_cfo_alias_hz = float("nan")
        self._last_cfo_scan_score = float("nan")
        self._last_cfo_unambiguous_hz = float("nan")
        self.startup_settle_sec = float(max(0.0, min(float(startup_settle_ms) / 1000.0, 5.0)))
        self.startup_settle_windows = int(max(0, min(int(startup_settle_windows), 32)))
        self.cfo_scan_min_score = float(max(0.0, min(float(cfo_scan_min_score), 1.0)))
        self.preamble_refine_min_score = float(max(0.0, min(float(preamble_refine_min_score), 1.0)))
        self.cfo_scan_jump_guard_hz = float(max(0.0, min(float(cfo_scan_jump_guard_hz), max(self.sample_rate / 2.0, 1.0))))
        self._rx_settle_until_wall = 0.0
        self._rx_settle_windows_remaining = 0
        self._run_id = 0
        self._last_good_cfo_hz = float("nan")
        self._last_good_cfo_wall = 0.0
        self._last_good_cfo_mode_key = ""
        self.log_to_stdout = bool(log_to_stdout)
        self.log_file_path = str(log_file_path or "")
        self.debug_log_max_entries = int(max(500, min(int(debug_log_max_entries), 100000)))
        self.enable_fractional_timing = bool(enable_fractional_timing)
        self.fractional_timing_min_abs = float(max(0.0, min(float(fractional_timing_min_abs), 0.5)))
        self.fractional_timing_half_taps = int(max(2, min(int(fractional_timing_half_taps), 64)))
        bandwidth = float(analog_bandwidth_hz) if analog_bandwidth_hz is not None else 0.0
        if not math.isfinite(bandwidth) or bandwidth < 0.0:
            raise ValueError("analog_bandwidth_hz must be a non-negative finite value")
        self.analog_bandwidth_hz = bandwidth if bandwidth > 0.0 else None
        self._frac_delay_samples = float("nan")
        self._frac_delay_magnitude = float("nan")
        self._frac_delay_applied = False
        self._frac_delay_corrections = 0
        # Incremented on every live TX waveform swap.  A window that was read
        # before the swap but decoded after it still mixes two waveforms, so
        # the monitor excludes it from CSI and from adaptive A/B evidence.
        self._tx_swap_generation = 0
        self._tx_pilot_reference = np.zeros(0, dtype=np.complex128)
        self._channel_mode_note = ""
        self.coding_scheme = self._normalize_coding_scheme(coding_scheme)
        self.coding_interleaver = bool(coding_interleaver)
        self._tx_base_cycle_len = 0
        self._tx_uhd_repeats = 1
        self._tx_tdl_prerendered = False
        self._tx_peak_limited = False
        self._tx_rms_target = 0.35
        self._tx_peak_limit = 0.9
        self._tx_power_metrics = TxPowerMetrics(target_rms=self._tx_rms_target)
        self._tx_power_contract: Optional[TxPowerContract] = None
        self._tx_coded_frame_bits = np.zeros(0, dtype=np.int8)
        self._tx_coded_bits_len = 0
        self._tx_uncoded_bits_len = 0
        self._last_fec_bit_ber = float("nan")
        self._last_raw_bit_ber = float("nan")
        self._last_measured_ser = float("nan")
        self._last_known_symbol_metrics = KnownSymbolMetrics()
        self._last_pilot_fit_metrics = PilotFitMetrics()
        self._ser_errors_total = 0
        self._ser_symbols_total = 0

        # Channel path. Every supported mode now traverses the real USRP RF path.
        # Baseband-only TDL loopback was removed because it does not exercise
        # the actual hardware/channel used by this bench.
        self.channel_mode = self._normalize_channel_mode(software_channel_model or channel_mode)
        self.tdl_rms_delay_spread_ns = float(max(0.0, float(tdl_rms_delay_spread_ns)))
        self.tdl_doppler_hz = float(tdl_doppler_hz)
        self.tdl_doppler_spread_hz = float(max(0.0, float(tdl_doppler_spread_hz)))
        self.tdl_snr_db = float(tdl_snr_db)
        self.tdl_seed = int(tdl_seed) & 0xFFFFFFFF
        self.tdl_normalize_power = bool(tdl_normalize_power)
        self.auto_tdl_param_for_software = bool(auto_tdl_param_for_software)
        self.tdl_param_num_sinusoids = int(max(4, min(int(tdl_param_num_sinusoids), 64)))
        self.tdl_param_max_paths = int(max(1, min(int(tdl_param_max_paths), 512)))
        self.tdl_param_ridge = float(max(0.0, float(tdl_param_ridge)))
        self.tdl_param_prune_db = float(min(0.0, float(tdl_param_prune_db)))

        # Channel-adaptive alpha/beta optimizer configuration.  The search
        # resolution follows Section VI-B of the paper; coarse-to-fine search
        # keeps the real-time hardware path responsive while retaining a fine
        # step below 0.1 by default.
        self.adaptive_alpha_beta_enable = bool(adaptive_alpha_beta_enable)
        self.adaptive_alpha_beta_coarse_step = float(max(0.05, min(float(adaptive_alpha_beta_coarse_step), 1.0)))
        self.adaptive_alpha_beta_fine_step = float(max(0.01, min(float(adaptive_alpha_beta_fine_step), self.adaptive_alpha_beta_coarse_step)))
        self.adaptive_alpha_beta_interval_frames = int(max(1, min(int(adaptive_alpha_beta_interval_frames), 1024)))
        self.adaptive_alpha_beta_min_improvement_db = float(max(0.0, min(float(adaptive_alpha_beta_min_improvement_db), 30.0)))
        self.adaptive_alpha_beta_stability_evals = int(max(1, min(int(adaptive_alpha_beta_stability_evals), 16)))
        self.adaptive_alpha_beta_cooldown_frames = int(max(0, min(int(adaptive_alpha_beta_cooldown_frames), 4096)))
        self.adaptive_alpha_beta_max_order = int(max(16, min(int(adaptive_alpha_beta_max_order), 4096)))
        self.adaptive_alpha_beta_min_sync_metric = float(max(0.0, min(float(adaptive_alpha_beta_min_sync_metric), 1.0)))
        self.adaptive_alpha_beta_require_good_frame = bool(adaptive_alpha_beta_require_good_frame)
        self.adaptive_alpha_beta_rcond = float(max(1e-12, min(float(adaptive_alpha_beta_rcond), 1e-1)))
        self._adaptive_active_step = float(self.adaptive_alpha_beta_coarse_step)

        self.gmi_adaptive_enable = bool(gmi_adaptive_enable)
        self.gmi_receiver_mode = str(gmi_receiver_mode).strip().lower()
        if self.gmi_receiver_mode not in {"diagonal", "full_matched"}:
            raise ValueError("gmi_receiver_mode must be 'diagonal' or 'full_matched'")
        self.gmi_catalogue_cap = int(gmi_catalogue_cap)
        if self.gmi_catalogue_cap not in {1, 4, 16, 25, 36, 49, 64}:
            raise ValueError("gmi_catalogue_cap must be one of 1, 4, 16, 25, 36, 49, 64")
        self.gmi_robustness_profile = str(gmi_robustness_profile).strip().lower()
        RobustnessProfile.named(self.gmi_robustness_profile)

        self._estimator_auto_note = ""
        self._resolve_effective_channel_estimator()

        # Keep the requested preamble geometry available before frame timing is
        # computed.  Hardware uses the long default; deterministic fixtures may
        # pin a legacy value explicitly.
        self.sync_half_len_requested = sync_half_len

        # Hardware/sync frame structure.
        # Frame = [pre_guard][sync_preamble][pilot_frame][data_frame][post_guard]
        self._recompute_strict_frame_timing()
        self.strict_chain_name = "FDIDM_HW_ONLY_v35_CHANNEL_ADAPTIVE_AB"

        # Tunables.
        self.sync_metric_threshold = 0.30
        self.update_period = 0.10
        self._rng_seed = 20260522

        # Cached transforms.
        self._gamma_cache: Dict[Tuple[int, float], np.ndarray] = {}
        self._tdl_param_basis_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._last_tdl_param_gains = np.zeros(0, dtype=np.complex128)
        self._last_tdl_param_paths: List[Dict[str, Any]] = []
        self._last_tdl_param_fit_nmse = float("nan")
        self.last_tdl_param_path_count = 0
        self.last_tdl_param_rank = 0
        self.last_tdl_param_cond = float("nan")

        # Cached random pilot grid X_pilot and its X_TF_pilot (deterministic via PILOT_SEED).
        self._pilot_X_cross: np.ndarray = np.zeros((self.M, self.N), dtype=np.complex128)
        self._pilot_X_tf: np.ndarray = np.zeros((self.M, self.N), dtype=np.complex128)
        self._rebuild_pilot_matrices()

        # Runtime buffers/state.
        # A live validation waveform swap holds the RX state lock while it
        # resets stale RX buffers.  That reset re-enters this lock on the same
        # worker thread, so a non-reentrant Lock deadlocks the B210 flowgraph.
        self._lock = threading.RLock()
        self._status = "idle"
        self._last_error = ""
        self._last_info = ""
        self._running = False
        self._tb = None
        self._monitor_thread = None
        self._monitor_stop = threading.Event()
        self._usrp_args = self._build_device_args()
        # Keep graph handles present even when GNU Radio is unavailable.  This
        # lets offline ``configure()`` and diagnostic APIs follow the same
        # code paths without attribute errors; live construction fills these
        # handles in ``_build_top_block``.
        self._vector_source = None
        self._usrp_source = None
        self._usrp_sink = None
        self._tx_sink_vec = None
        self._rx_sink_vec = None
        self._gr = None
        self._blocks = None
        self._uhd = None
        self._runtime_available = False
        self._runtime_import_error = ""
        self._import_runtime()
        # ``_recompute_strict_frame_timing`` runs before optional GNU Radio
        # imports so offline fixtures stay lightweight.  Once UHD is present,
        # re-select the hardware-safe long repeated-half preamble before any
        # buffers or TX vectors are allocated.  An explicit sync_half_len is
        # preserved for deterministic replay/tests.
        if self.sync_half_len_requested is None and self._gr is not None:
            self._recompute_strict_frame_timing()

        self._buffer_keep = max(262144, 8 * self.frame_len)
        self._tx_buffer = _SampleRing(self._buffer_keep)
        # RX is captured through a GNU Radio C++ probe/vector chain in v20.
        # The Python ring remains only as a fallback for old GNU Radio builds.
        self._rx_buffer = _SampleRing(self._buffer_keep)
        self._rx_probe = None
        self._rx_stream_to_vector = None
        self._tdl_channel_block = None
        self._throttle_block = None
        self._tx_gain_block = None
        self._rx_probe_len = 0
        self._rx_probe_mode = "unconfigured"
        self._rx_probe_last_fp = None
        self._rx_probe_total_est = 0
        self._rx_probe_start_t = 0.0
        self._rx_probe_reanchor_pending = True
        self._rx_probe_continuity = "unknown"
        self._rx_probe_continuity_reason = "probe metadata unavailable"
        # A probe_signal_vc exposes only the newest stream_to_vector block, not
        # a cumulative UHD sample counter.  Continuity therefore describes the
        # samples *inside that block*; wall-clock time between two polls cannot
        # prove that UHD dropped samples and is tracked only for de-duplication.
        self._rx_probe_last_update_wall = 0.0
        self._rx_probe_last_abs_est = 0
        self._rx_probe_last_delta = 0
        self._rx_probe_last_vector_size = 0
        self._rx_probe_continuity = "unknown"
        self._rx_probe_generation = 0
        self._rx_acquisition_epoch = 0
        self._rx_probe_stale_count = 0
        # Full-H_TF cache: first accepted CSI is reused until cleared or reconfigured.
        self._cached_htf_full: Optional[np.ndarray] = None
        self._cached_htf_leakage = float("nan")
        self._cached_htf_frame_counter = -10**18
        self._cached_H_cross: Optional[np.ndarray] = None
        self._cached_Hh_cross: Optional[np.ndarray] = None
        self._cached_HhH_cross: Optional[np.ndarray] = None
        self._cached_Phi: Optional[np.ndarray] = None
        self._cached_H_cond_proxy = float("nan")
        self._full_htf_estimates = 0
        self._diag_csi_smooth: Optional[np.ndarray] = None
        self._diag_csi_smooth_weight = 1.0
        self._cfo_smooth_hz = float("nan")
        self._rx_tracking_locked = False
        self._rx_tracking_failures = 0
        self._latest_adaptive_diag_csi = np.zeros((self.M, self.N), dtype=np.complex128)
        self._last_process_t = 0.0
        self._tx_preview_start_t = time.time()
        self._tx_cycle_frame_count = int(self.tx_frame_count)
        # Only good frames are allowed to update plots/cache. This prevents a
        # momentary bad sync or noisy full-H estimate from making the constellation
        # appear stable for a while and then suddenly scatter.
        self.constellation_soft_ber_threshold = 5e-3
        self.constellation_soft_evm_threshold = 35.0
        self._latest_tx_samples = np.zeros(4096, dtype=np.complex64)
        self._latest_rx_samples = np.zeros(4096, dtype=np.complex64)
        self._latest_rx_frame_samples = np.zeros(0, dtype=np.complex64)
        self._latest_rx_data_samples = np.zeros(0, dtype=np.complex64)
        self._latest_rx_pilot_samples = np.zeros(0, dtype=np.complex64)
        # RX spectrum is intentionally driven by raw IQ samples, not by decoder success.
        # These counters make stale-but-still-visible spectrum traces explicit in the UI/status.
        self._rx_last_new_samples = 0
        self._rx_stream_updates = 0
        self._rx_latest_window_len = 0
        self._rx_last_update_wall = 0.0
        self._rx_spectrum_stale = True
        self._rx_spectrum_stale_sec = float("inf")
        self._rx_input_rms = float("nan")
        self._rx_input_peak = float("nan")
        # Constellation buffers.  _latest_constellation is POST-equalizer soft symbols
        # after residual gain/phase correction; _latest_constellation_pre_eq is the
        # cross-domain observation BEFORE equalization (Phi*y_TF or FDIT(Y_TF)).
        # Publish these for every decodable frame candidate, even when CRC fails,
        # so the plot can be used as a diagnostic instead of disappearing silently.
        self._latest_constellation = np.zeros(0, dtype=np.complex64)
        self._latest_constellation_post_eq = np.zeros(0, dtype=np.complex64)
        self._latest_constellation_post_eq_raw = np.zeros(0, dtype=np.complex64)
        self._latest_constellation_pre_eq = np.zeros(0, dtype=np.complex64)
        self._latest_constellation_tf = np.zeros(0, dtype=np.complex64)
        self._last_good_constellation = np.zeros(0, dtype=np.complex64)
        self._last_constellation_is_good = False
        self._last_constellation_source = "none"
        self.last_constellation_source = "none"
        self.last_constellation_points = 0
        self.last_constellation_quality = "no_frame_yet"
        self.constellation_display_mode = "post_equalized"

        self._tx_text = ""
        self._tx_payload = b""
        self._tx_frame = b""
        self._tx_frame_bits = np.zeros(0, dtype=np.int8)
        self._tx_bits_frame = np.zeros(0, dtype=np.int8)
        self._tx_bits_frames: List[np.ndarray] = []
        self._tx_x_cross = np.zeros((self.M, self.N), dtype=np.complex128)
        self._tx_x_tf = np.zeros((self.M, self.N), dtype=np.complex128)
        self._tx_waveform = np.zeros(1, dtype=np.complex64)
        self._rx_text = ""
        self._decode_ok = False
        self._match_bytes = 0
        self._last_good_rx_payload = b""
        self._last_raw_bytes = b""
        self._ber_estimate = float("nan")

        self.last_sync_index = 0
        self.last_payload_start = 0
        self.last_cfo_est_hz = 0.0
        self.last_cfo_preamble_hz = 0.0
        self.last_cfo_source = "preamble"
        self.last_sync_metric = 0.0
        self.last_preamble_reliable = False
        self._preamble_reject_count = 0
        self.last_frame_ok = False
        self.last_crc_ok = False
        self.last_symbol_quality = "none"
        self.last_effectively_ok = False
        self.last_bad_reason = "init"
        self.last_htf_nmse = 0.0
        self.last_cond_h_cross = float("nan")
        self.last_equalizer_warning = ""
        self.last_residual_cfo_hz = 0.0
        self.last_residual_cfo_confidence = 0.0
        self.last_residual_cfo_pair_count = 0
        self.last_residual_cfo_phase_std_rad = float("nan")
        self.last_residual_cfo_accepted = False
        self.last_residual_cfo_reject_reason = "not_estimated"
        self.last_frac_delay_samples = float("nan")
        self.last_frac_delay_fractional = float("nan")
        self.last_frac_delay_magnitude = float("nan")
        self.last_frac_delay_applied = False
        self.last_evm_instant_percent = float("nan")
        self.last_evm_average_percent = float("nan")
        self.last_residual_gain_abs = float("nan")
        self.last_residual_phase_deg = float("nan")
        self.last_noise_var = float("nan")
        self._evm_history: deque = deque(maxlen=self.evm_average_frames)
        self._rx_samples_seen = 0
        self._rx_overflow_count = 0
        self._rx_last_overflow_samples = 0
        self._rx_overflow_reason = ""
        self._rx_overflow_threshold = 0
        self._rx_processing_gap_count = 0
        self._rx_last_processing_gap_samples = 0
        self._rx_processing_gap_reason = ""
        self._last_processed_abs_start = -10 ** 18
        self._t0 = time.time()
        self._ber_hist_t: deque = deque(maxlen=200)
        self._ber_hist_v: deque = deque(maxlen=200)

        # Alpha/Beta performance surface data consumed by the UI.  It records
        # only metrics measured by the actual RX pipeline after each processed
        # frame; no synthetic sweep values are injected.  The context key below
        # excludes alpha/beta but includes modulation, channel, gain, coding,
        # estimator, and TDL settings so the surface is cleared automatically
        # when points would no longer be comparable.
        self._ab_surface_quant_digits = 3
        self._ab_surface_max_cells = 2048
        self._ab_surface_samples_per_cell = int(max(1, min(int(self.evm_average_frames), 128)))
        self._ab_metric_history: Dict[Tuple[float, float], Dict[str, Any]] = {}
        self._ab_surface_context_key = self._alpha_beta_surface_context_key()

        # Runtime diagnostics consumed by the UI and optional Python logging handlers.
        self._debug_log: deque = deque(maxlen=int(self.debug_log_max_entries))
        self._py_logger = self._create_python_logger()
        self._debug_seq = 0
        self._frames_processed = 0  # successful frame attempts (any sync, even bad ber)
        self._frames_decode_ok = 0  # CRC-passing frames
        self._monitor_cycles = 0  # alive counter for the worker thread
        self._monitor_last_log_t = 0.0
        self._needs_top_block_rebuild = False

        # Alpha/beta optimization is deliberately isolated from the GNU Radio
        # monitor thread.  The monitor only snapshots H_TF; a daemon worker
        # computes the paper SER search, and the UI later applies a stable
        # recommendation.
        self._adaptive_ab_lock = threading.RLock()
        self._adaptive_ab_event = threading.Event()
        self._adaptive_ab_stop = threading.Event()
        self._adaptive_ab_thread = None
        self._adaptive_ab_snapshot = None
        self._adaptive_ab_last_snapshot = None
        self._adaptive_ab_snapshot_seq = 0
        self._adaptive_ab_eval_seq = 0
        self._adaptive_ab_last_queued_frame = -10**18
        self._adaptive_ab_last_applied_frame = -10**18
        self._adaptive_ab_failed_until_frame = -10**18
        self._adaptive_ab_rejected_context = None
        self._adaptive_ab_rejected_pairs: Dict[tuple[float, float], int] = {}
        self._adaptive_ab_last_htf_identity = None
        self._adaptive_ab_force_next = False
        self._adaptive_ab_state = "idle" if self.adaptive_alpha_beta_enable else "disabled"
        self._adaptive_ab_last_error = ""
        self._adaptive_ab_stable_key = None
        self._adaptive_ab_stable_count = 0
        self._adaptive_ab_recommendation: Dict[str, Any] = {}
        self._adaptive_ab_last_skip_reason = ""
        self._adaptive_ab_last_skip_log_wall = 0.0
        self._adaptive_ab_validation = {
            "state": "idle", "old_alpha": float(self.alpha), "old_beta": float(self.beta),
            "candidate_alpha": float(self.alpha), "candidate_beta": float(self.beta),
            "predicted_improvement_db": float("nan"), "recommendation_seq": 0,
            "start_frame": 0, "settle_frames": 3, "settle_remaining": 0,
            "min_frames": 24, "max_frames": 64,
            "result_reason": "", "outcome": "",
        }
        self._gmi_controller: Optional[GMIAdaptiveController] = None
        self._gmi_last_publish_wall = -1.0e30
        self._gmi_publish_interval_sec = 2.0
        self._rebuild_gmi_controller()

        self._set_tx_text_internal(tx_text)
        # GNU Radio/UHD is optional for offline construction and deterministic
        # decoder/configuration tests.  Do not build a flowgraph until the
        # runtime is available; ``start()`` reports the actionable dependency
        # error if a caller tries to use the live RF path.
        if self._runtime_available:
            self._build_top_block()
        else:
            self._needs_top_block_rebuild = True
            self._status = "offline"
            self._last_error = self._runtime_unavailable_message()
            self._debug("WARN", self._last_error)
        self._debug("INFO",
                    f"FDIDM hardware backend ready: chain={self.strict_chain_name}, "
                    f"estimator={self.channel_estimator} (requested={getattr(self, 'requested_channel_estimator', self.channel_estimator)}), use_full_htf={self.use_full_htf}, "
                    f"H_once={self.full_htf_once}, H_update_legacy={self.full_htf_update_interval_frames} frame(s), "
                    f"channel_mode={self.channel_mode}, "
                    f"RF={self.carrier_freq / 1e6:.3f}MHz, TX/RX gain={self.tx_gain:.1f}/{self.rx_gain:.1f}dB, "
                    f"ant={self.tx_antenna}->{self.rx_antenna}, device={self._usrp_args}, "
                    f"TDL_DS={self.tdl_rms_delay_spread_ns:.1f} ns, fd={self.tdl_doppler_hz:.1f} Hz, "
                    f"spread={self.tdl_doppler_spread_hz:.1f} Hz, TDL_injected_SNR={self.tdl_snr_db:.1f} dB, "
                    f"process_interval={self.process_interval_sec*1000:.0f} ms, "
                    f"M={self.M} N={self.N} CP={self.cp_len} alpha={self.alpha:.3f} beta={self.beta:.3f} "
                    f"mod={self.mod_order} eq={self.equalizer} coding={self._coding_summary()} "
                    f"Fs={self.sample_rate:.0f} Hz frame_len={self.frame_len} "
                    f"({self.frame_len / max(self.sample_rate, 1) * 1000.0:.2f} ms), "
                    f"tx_vector={self._tx_waveform.size} samp, base_cycle={self._tx_base_cycle_len}, "
                    f"repeats={self._tx_uhd_repeats}, prerender_tdl={self._tx_tdl_prerendered}")
        if getattr(self, "_estimator_auto_note", ""):
            self._debug("WARN", self._estimator_auto_note)
        if getattr(self, "_channel_mode_note", ""):
            self._debug("WARN", self._channel_mode_note)
        self._debug("INFO", self._format_link_limit_summary())
        if self.adaptive_alpha_beta_enable:
            self._ensure_alpha_beta_adaptation_worker()
            self._debug("INFO",
                        "channel-adaptive alpha/beta enabled: paper SER objective, "
                        f"coarse={self.adaptive_alpha_beta_coarse_step:.2f}, "
                        f"fine={self.adaptive_alpha_beta_fine_step:.2f}, "
                        f"interval={self.adaptive_alpha_beta_interval_frames} frame(s)")
        if self.gmi_adaptive_enable and self._gmi_controller is not None:
            self._gmi_controller.start()


    # =========================================================
    # Frame timing
    # =========================================================
    def _recompute_strict_frame_timing(self):
        self.pre_guard_len = max(16, self.M)
        # A short repeated half gives a very wide CFO alias period but poor
        # phase precision.  Keep a bounded, hardware-oriented minimum so the
        # B210 has enough samples to average oscillator noise while avoiding
        # unbounded preamble growth for large M.
        requested_sync = getattr(self, "sync_half_len_requested", None)
        if requested_sync is not None:
            self.sync_half_len = max(32, int(requested_sync))
        elif getattr(self, "_gr", None) is not None:
            self.sync_half_len = max(128, 8 * self.M)
        else:
            # Keep no-UHD deterministic fixtures backward compatible.  This
            # branch is never used by the live B210 path.
            self.sync_half_len = max(32, self.M)
        self.sync_len = 2 * self.sync_half_len
        self.block_len = self.M + self.cp_len
        self.data_frame_len = self.N * self.block_len

        # Receiver training modes:
        #   full_htf  : MN one-hot TF probes, directly estimates H_TF columns.
        #   tdl_param : one dense TF pilot, estimate P TDL path gains and synthesize H_TF.
        #   diag_tf   : one dense TF pilot, diagonal TF sanity-check.
        self.full_htf_order = int(self.M * self.N)
        self.use_tdl_param_htf = (self.channel_estimator == "tdl_param")
        self.use_full_htf = (self.channel_estimator == "full_htf" and
                             self.full_htf_order <= int(self.max_full_htf_order))
        if self.channel_estimator == "full_htf" and not self.use_full_htf:
            # Keep building so the UI can show a clear warning, but use the
            # fast one-frame diagonal estimator to avoid allocating a huge matrix.
            self.htf_training_blocks = 1
        elif self.use_full_htf:
            self.htf_training_blocks = self.full_htf_order
        else:
            # tdl_param and diag_tf both need one pilot frame only.
            self.htf_training_blocks = 1

        self.pilot_frame_len = self.htf_training_blocks * self.data_frame_len
        self.post_guard_len = max(self.cp_len + 32, self.M)

        self._off_sync = self.pre_guard_len
        self._off_pilot = self._off_sync + self.sync_len
        self._off_data = self._off_pilot + self.pilot_frame_len
        self._off_end = self._off_data + self.data_frame_len
        self.frame_len = self._off_end + self.post_guard_len

        # Build sync preamble once (deterministic Zadoff-Chu-like chirp, two halves).
        self.sync_preamble = self._build_sync_preamble(self.sync_half_len)
        self._sync_energy = float(np.vdot(self.sync_preamble, self.sync_preamble).real) + 1e-12

    def _rebuild_pilot_matrices(self):
        # v18: CONSTANT-MODULUS pilot defined DIRECTLY in the TF domain.
        # Rationale: the v17 pilot was a fixed QPSK grid in the CROSS domain;
        # after IFDIT it became non-constant-modulus in TF, so for OTFS /
        # fractional indices some TF cells had |X_TF| ~ 0.03. Per-cell channel
        # estimation Y_TF/X_TF then amplified noise on those weak cells, making
        # OTFS/fractional decode *worse* than OFDM on an otherwise flat link
        # (exactly the close-antenna OTA case here). Defining the pilot in TF
        # with unit modulus gives every cell the same estimation SNR,
        # independent of alpha/beta.
        rng = np.random.default_rng(self.PILOT_SEED ^ (self.M * 131 + self.N))
        # Random QPSK phases -> unit modulus in every TF cell.
        quad = rng.integers(0, 4, size=(self.M, self.N))
        phase = (np.pi / 4.0) + (np.pi / 2.0) * quad.astype(np.float64)
        x_tf = np.exp(1j * phase).astype(np.complex128)
        self._pilot_X_tf = (self.training_amplitude * x_tf).astype(np.complex128)
        # Cross-domain equivalent kept only for diagnostics / back-compat
        # (FDIT is the exact inverse of the IFDIT used on the data path).
        self._pilot_X_cross = self._fdit(self._pilot_X_tf)

    # =========================================================
    # Estimator selection helpers
    # =========================================================
    @staticmethod
    def _normalize_channel_estimator(estimator: str) -> str:
        e = str(estimator or "full_htf").strip().lower().replace("-", "_").replace(" ", "_")
        if e in ("tdl", "tdl_param", "tdl_path", "tdl_paths", "tdl_parametric", "tdl_param_est", "tdl_parameter", "tdl_parameters"):
            return "tdl_param"
        if e in ("full_h", "full_h_tf", "fullhtf", "full_htf", "paper", "paper_strict"):
            return "full_htf"
        if e in ("diag", "diag_tf", "diagonal", "diagonal_tf", "fast"):
            return "diag_tf"
        raise ValueError("channel_estimator must be 'full_htf', 'diag_tf', or 'tdl_param'")

    def _resolve_effective_channel_estimator(self) -> bool:
        """Resolve requested estimator into the executable backend mode.

        Grounding:
        - full_htf implements the paper Eq.(20)/(29) matrix receiver already
          present in this codebase;
        - tdl_param is a compact receiver for the known software-TDL basis and
          is not the paper's general H_TF measurement;
        - diag_tf is retained as the existing fast diagnostic fallback when a
          requested full H_TF order exceeds max_full_htf_order.
        """
        requested = self._normalize_channel_estimator(
            getattr(self, "requested_channel_estimator", getattr(self, "channel_estimator", "full_htf"))
        )
        old_effective = str(getattr(self, "channel_estimator", requested))
        effective = requested
        reason = "as_requested"
        K = int(max(1, int(getattr(self, "M", 1)) * int(getattr(self, "N", 1))))
        max_k = int(max(16, int(getattr(self, "max_full_htf_order", 4096))))
        rf_path = bool(self._rf_path_enabled()) if hasattr(self, "_rf_path_enabled") else False
        software_tdl = bool(self._software_channel_enabled()) if hasattr(self, "_software_channel_enabled") else False

        if requested == "full_htf" and K > max_k:
            effective = "diag_tf"
            reason = f"requested full_htf but M*N={K} exceeds max_full_htf_order={max_k}; effective estimator is diag_tf"
        elif requested == "tdl_param" and rf_path:
            # Every supported v33/v34 mode traverses real RF. A pure software-TDL
            # basis is incomplete for that composite channel; use the paper H_TF
            # measurement if the configured order allows it.
            if K <= max_k:
                effective = "full_htf"
                reason = (f"requested tdl_param on a path containing real RF; tdl_param models only the known software TDL basis "
                          f"(software_tdl={software_tdl}), while the paper Eq.(20)/(29) receiver is full_htf")
            else:
                effective = "diag_tf"
                reason = (f"requested tdl_param on real RF path but full H_TF order M*N={K} exceeds max_full_htf_order={max_k}; "
                          "effective estimator is diag_tf")
        elif requested == "tdl_param":
            reason = "tdl_param uses the configured software TDL basis; full_htf is the paper Eq.(20)/(29) matrix receiver"

        self.requested_channel_estimator = requested
        self.channel_estimator = effective
        self.estimator_effective_reason = reason
        self._estimator_forced_reason = "" if effective == requested else reason
        self._estimator_auto_note = "" if reason == "as_requested" else reason
        return old_effective != effective

    # =========================================================
    # Receiver-dependent GMI adaptation
    # =========================================================
    def _compute_gmi_resources(self) -> ExperimentResources:
        signal_dimension = int(self.M * self.N)
        data_guard = max(0, int(getattr(self, "data_frame_len", signal_dimension)) - signal_dimension)
        guard_samples = data_guard + int(getattr(self, "pre_guard_len", 0)) + int(getattr(self, "post_guard_len", 0))
        training_samples = int(getattr(self, "sync_len", 0)) + int(getattr(self, "pilot_frame_len", 0))
        return ExperimentResources(
            signal_dimension=signal_dimension,
            grid_rows=int(self.M),
            grid_cols=int(self.N),
            guard_samples=guard_samples,
            training_samples=training_samples,
            catalogue_cap=int(self.gmi_catalogue_cap),
            sample_rate_hz=float(self.sample_rate),
            bandwidth_hz=float(getattr(self, "_analog_bandwidth_actual", 0.0) or self.sample_rate),
            target_rms=float(getattr(self, "_tx_rms_target", 0.35)),
            peak_limit=float(getattr(self, "_tx_peak_limit", 0.9)),
            pilot_rule="shared_constant_modulus_tf_v18",
            receiver_rule="gmi_projection_v1",
        )

    def _gmi_resources(self) -> ExperimentResources:
        """Return the immutable resource contract of the active library.

        UHD may report its actual analogue bandwidth only after the controller
        has been built, and A/B validation temporarily locks a different TX
        RMS.  Neither runtime observation is permission to redefine the
        experiment while a candidate is being validated.
        """
        controller = getattr(self, "_gmi_controller", None)
        resources = getattr(controller, "resources", None)
        return resources if isinstance(resources, ExperimentResources) else self._compute_gmi_resources()

    def _rebuild_gmi_controller(self) -> None:
        previous = getattr(self, "_gmi_controller", None)
        if previous is not None:
            previous.stop(timeout=1.0)
        resources = self._compute_gmi_resources()
        receiver = ReceiverSpec(
            str(self.gmi_receiver_mode),
            None if str(self.gmi_receiver_mode) == "full_matched" else 0,
        )
        self._gmi_controller = GMIAdaptiveController(
            resources,
            receiver,
            current_alpha=float(self.alpha),
            current_beta=float(self.beta),
            robustness_profile=str(self.gmi_robustness_profile),
            channel_estimator=str(self.channel_estimator),
            equalizer=str(self.equalizer),
        )
        self._gmi_last_publish_wall = -1.0e30
        if bool(getattr(self, "gmi_adaptive_enable", False)):
            self._gmi_controller.start()

    def _gmi_context_id(self) -> str:
        payload = repr((self._alpha_beta_adaptation_context_key(), self._gmi_resources().resource_id)).encode("utf-8")
        return f"gmi-ctx-{hashlib.sha256(payload).hexdigest()[:16]}"

    def _publish_gmi_channel_state(
        self,
        *,
        h_tf_est: Any,
        htf_kind: str,
        noise_var: float,
        sync_metric: float,
        csi_trustworthy: bool,
        processing_gap: bool,
    ) -> bool:
        if not bool(getattr(self, "gmi_adaptive_enable", False)):
            return False
        controller = getattr(self, "_gmi_controller", None)
        if controller is None or h_tf_est is None:
            return False
        # Dense 16x16 library scoring is intentionally off the RX thread but
        # can still take longer than one decode interval.  Admit a new CSI
        # snapshot only when the worker has finished the prior one and at a
        # bounded cadence; otherwise a continuously refreshed latest-state
        # slot would invalidate every result before it becomes actionable.
        controller_state = str(controller.status().get("state", ""))
        now = time.monotonic()
        if controller_state in {"queued", "scoring"}:
            return False
        if now - float(getattr(self, "_gmi_last_publish_wall", -1.0e30)) < float(
            getattr(self, "_gmi_publish_interval_sec", 2.0)
        ):
            return False
        raw = np.asarray(h_tf_est, dtype=np.complex128)
        dimension = int(self.M * self.N)
        if str(htf_kind) == "diag" or raw.size == dimension:
            channel = np.diag(raw.reshape(-1, order="F")[:dimension])
        elif raw.size == dimension * dimension:
            channel = raw.reshape((dimension, dimension))
        else:
            return False
        if not np.all(np.isfinite(channel.real)) or not np.all(np.isfinite(channel.imag)):
            return False
        noise = float(noise_var)
        if not math.isfinite(noise) or noise <= 0.0:
            return False
        continuity = bool(
            csi_trustworthy
            and not processing_gap
            and str(getattr(self, "_rx_probe_continuity", "unknown")) == "contiguous"
        )
        pilot_nmse = float(getattr(self._last_pilot_fit_metrics, "fit_nmse", float("nan")))
        uncertainty = 0.0 if not math.isfinite(pilot_nmse) else min(0.05, max(0.0, pilot_nmse) * 0.01)
        state = ChannelState(
            context_id=self._gmi_context_id(),
            epoch=int(getattr(self, "_rx_probe_generation", 0)),
            timestamp=float(time.time()),
            h_tf=channel,
            noise_variance=noise,
            symbol_power=1.0,
            sync_metric=float(sync_metric),
            effective_cfo_hz=float(getattr(self, "last_cfo_est_hz", 0.0)),
            pilot_nmse=pilot_nmse if math.isfinite(pilot_nmse) else 0.0,
            pilot_power=max(float(getattr(self._last_pilot_fit_metrics, "fitted_power", 0.0)), 1e-15),
            continuity=continuity,
            # ``_rx_last_overflow_samples`` is a historical diagnostic and is
            # intentionally not a latch.  The overflowing window is discarded
            # before CSI publication; a later contiguous window must be able
            # to recover instead of remaining fail-closed forever.  A local
            # processing discontinuity is represented by ``continuity=False``
            # above, not misreported as a UHD overflow.
            overflow=False,
            state_uncertainty_nats=uncertainty,
        )
        controller.publish(state)
        self._gmi_last_publish_wall = now
        return True

    def request_gmi_evaluation(self) -> bool:
        controller = getattr(self, "_gmi_controller", None)
        return bool(controller is not None and self.gmi_adaptive_enable and controller.request_evaluation())

    def get_gmi_adaptation_status(self) -> Dict[str, Any]:
        controller = getattr(self, "_gmi_controller", None)
        if controller is None:
            return {"enabled": False, "state": "uninitialized", "reason": "controller_unavailable"}
        status = controller.status()
        status["enabled"] = bool(self.gmi_adaptive_enable)
        status["active_library_size"] = int(status.get("library_size", 0)) if self.gmi_adaptive_enable else 1
        if not self.gmi_adaptive_enable:
            status["state"] = "disabled"
            status["switch_allowed"] = False
        return status

    # =========================================================
    # Parameter limit / link budget helpers
    # =========================================================
    @staticmethod
    def _tdl_profile_rms_norm_and_ratio(model: str) -> Tuple[float, float]:
        raw = list(_NTNTDLChannel.TDL_PROFILES[_NTNTDLChannel.normalize_model(model)])
        delays = np.array([r[0] for r in raw], dtype=np.float64)
        powers = np.array([10.0 ** (float(r[1]) / 10.0) for r in raw], dtype=np.float64)
        powers = powers / max(float(np.sum(powers)), 1e-12)
        mean_tau = float(np.sum(powers * delays))
        rms_norm = float(np.sqrt(np.sum(powers * (delays - mean_tau) ** 2)))
        max_norm = float(np.max(delays)) if delays.size else 0.0
        ratio = max_norm / max(rms_norm, 1e-12) if max_norm > 0.0 else 0.0
        return rms_norm, ratio

    def compute_parameter_limits(self) -> Dict[str, Any]:
        """Compute analytic first-order limits for the current FDIDM settings.

        These are not guaranteed BER thresholds; they are engineering budgets
        derived from the actual frame timing and estimator assumptions:
          - common CFO/Doppler is limited by the repeated preamble alias period
            and by the configured v33 CFO scan window;
          - Doppler spread is limited by channel variation across the pilot/data
            observation time for diag-TF, and by the much longer MN-probe time
            for full-H_TF;
          - delay spread is limited by the CP relative to the selected TDL
            profile's maximum-delay/RMS-delay ratio.
        """
        Fs = float(max(self.sample_rate, 1.0))
        M = int(max(self.M, 1))
        N = int(max(self.N, 1))
        cp = int(max(self.cp_len, 0))
        block = int(max(self.block_len, M + cp))
        K = int(max(self.full_htf_order, M * N))
        t_block = float(block) / Fs
        t_data = float(self.data_frame_len) / Fs
        t_diag_obs = float(self.pilot_frame_len + self.data_frame_len) / Fs if not self.use_full_htf else 2.0 * t_data
        t_full_probe = float(K * self.data_frame_len + self.data_frame_len) / Fs
        cfo_unamb = self._preamble_cfo_unambiguous_hz()
        cfo_period = self._preamble_cfo_period_hz()
        cfo_scan = min(float(getattr(self, "cfo_search_max_hz", cfo_unamb)), 0.49 * Fs) if bool(getattr(self, "cfo_search_enable", True)) else cfo_unamb
        subcarrier_spacing = Fs / max(M, 1)
        # Strict/loose phase drift budgets across the relevant observation.
        theta_strict = 0.35  # rad, roughly <= -9 dB phase-error EVM contribution
        theta_loose = 0.75   # rad, FEC may still recover but EVM will be high
        diag_spread_strict = theta_strict / (2.0 * np.pi * max(t_diag_obs, 1e-12))
        diag_spread_loose = theta_loose / (2.0 * np.pi * max(t_diag_obs, 1e-12))
        full_spread_strict = theta_strict / (2.0 * np.pi * max(t_full_probe, 1e-12))
        full_spread_loose = theta_loose / (2.0 * np.pi * max(t_full_probe, 1e-12))
        t_cp = float(cp) / Fs
        ds_limits = {}
        for model in ("tdl_a", "tdl_c", "tdl_d"):
            _rms_norm, ratio = self._tdl_profile_rms_norm_and_ratio(model)
            if ratio <= 0.0:
                strict_ns = float("inf")
            else:
                strict_ns = (t_cp / ratio) * 1e9
            ds_limits[model] = {
                "max_rms_delay_spread_ns_cp": float(strict_ns),
                "recommended_rms_delay_spread_ns_80pct_cp": float(0.80 * strict_ns),
                "max_delay_over_rms_ratio": float(ratio),
            }
        return {
            "Fs": Fs,
            "M": M,
            "N": N,
            "CP": cp,
            "subcarrier_spacing_hz": float(subcarrier_spacing),
            "block_len_samples": int(block),
            "block_time_s": float(t_block),
            "data_time_s": float(t_data),
            "diag_observation_time_s": float(t_diag_obs),
            "full_htf_probe_time_s": float(t_full_probe),
            "sync_half_len": int(self.sync_half_len),
            "cfo_alias_period_hz": float(cfo_period),
            "cfo_unambiguous_hz": float(cfo_unamb),
            "cfo_scan_enabled": bool(getattr(self, "cfo_search_enable", True)),
            "cfo_scan_max_hz": float(cfo_scan),
            "common_doppler_practical_hz": float(0.80 * cfo_scan),
            "residual_cfo_target_hz": float(0.05 * subcarrier_spacing),
            "diag_doppler_spread_strict_hz": float(diag_spread_strict),
            "diag_doppler_spread_loose_hz": float(diag_spread_loose),
            "full_htf_doppler_spread_strict_hz": float(full_spread_strict),
            "full_htf_doppler_spread_loose_hz": float(full_spread_loose),
            "tdl_delay_spread_limits": ds_limits,
        }

    def _format_link_limit_summary(self) -> str:
        lim = self.compute_parameter_limits()
        ds = lim["tdl_delay_spread_limits"]
        return (
            "FDIDM link limits: "
            f"CFO common unamb=±{lim['cfo_unambiguous_hz']:.1f}Hz, "
            f"scan=±{lim['cfo_scan_max_hz']:.1f}Hz, practical≈±{lim['common_doppler_practical_hz']:.1f}Hz; "
            f"residual target<{lim['residual_cfo_target_hz']:.1f}Hz; "
            f"Doppler spread diag strict/loose≈{lim['diag_doppler_spread_strict_hz']:.1f}/{lim['diag_doppler_spread_loose_hz']:.1f}Hz, "
            f"full-H strict/loose≈{lim['full_htf_doppler_spread_strict_hz']:.2f}/{lim['full_htf_doppler_spread_loose_hz']:.2f}Hz; "
            f"RMS-DS max by CP A/C/D≈{ds['tdl_a']['max_rms_delay_spread_ns_cp']:.0f}/"
            f"{ds['tdl_c']['max_rms_delay_spread_ns_cp']:.0f}/"
            f"{ds['tdl_d']['max_rms_delay_spread_ns_cp']:.0f}ns"
        )

    def _build_full_htf_training_waveform(self) -> np.ndarray:
        """Build MN TF-basis probe frames to estimate the full H_TF matrix.

        The kth probe has a single nonzero X_TF cell in column-wise vec order:
        k = m + n*M.  After Wigner transform at the receiver, the observed
        vec(Y_TF) is the kth column of H_TF times the known probe amplitude.
        This is the direct measurement form of the paper's Eq. (20).
        """
        blocks = []
        # A one-bin TF probe with amplitude sqrt(M) has approximately unit
        # time-domain magnitude in its active OFDM symbol, which gives usable
        # training SNR without changing the estimated H because we divide by it.
        amp = self.training_amplitude * np.sqrt(max(self.M, 1))
        for k in range(self.full_htf_order):
            x_vec = np.zeros(self.full_htf_order, dtype=np.complex128)
            x_vec[k] = amp
            x_tf = x_vec.reshape((self.M, self.N), order="F")
            blocks.append(self._heisenberg(x_tf))
        return np.concatenate(blocks).astype(np.complex128) if blocks else np.zeros(0, dtype=np.complex128)


    # =========================================================
    # PHY coding / interleaving helpers
    # =========================================================
    @staticmethod
    def _normalize_coding_scheme(scheme: str) -> str:
        s = str(scheme or "none").strip().lower().replace("-", "_").replace(" ", "_")
        if s in ("none", "off", "uncoded", "no", "false", "0"):
            return "none"
        if s in ("conv12", "conv_12", "conv1_2", "conv_1_2", "viterbi", "cc12", "rate12"):
            return "conv12"
        raise ValueError("coding_scheme must be 'none' or 'conv12'")

    def _expand_waveform_for_uhd(self, cycle_wave: np.ndarray) -> Tuple[np.ndarray, int, int]:
        """Repeat one FDIDM super-cycle into a long vector_source payload.

        A very short repeat vector plus any Python block in the graph can make
        UHD's TX streamer see bursty scheduler service.  Feeding vector_source_c
        a few hundred milliseconds of already-normalized samples lowers wrap
        overhead and gives the B210 send buffers a steadier producer.
        """
        wave = np.asarray(cycle_wave, dtype=np.complex64).reshape(-1)
        if wave.size <= 0:
            return np.zeros(1, dtype=np.complex64), 1, 1
        min_by_time = int(np.ceil(max(self.sample_rate, 1.0) * max(self.tx_min_waveform_duration_ms, 0.0) / 1000.0))
        min_samples = max(65536, min_by_time)
        max_samples = int(max(wave.size, self.tx_max_waveform_samples))
        target = int(min(max_samples, max(min_samples, wave.size)))
        repeats = int(max(1, np.ceil(target / max(wave.size, 1))))
        # Do not exceed max_samples unless a single cycle is already longer.
        if wave.size * repeats > max_samples and wave.size < max_samples:
            repeats = max(1, max_samples // max(wave.size, 1))
        out = np.tile(wave, repeats).astype(np.complex64, copy=False)
        return out, int(wave.size), int(repeats)

    def _make_prerendered_tdl_tx(self, samples: np.ndarray) -> np.ndarray:
        """Apply the configured software TDL to TX samples offline.

        This is used for TDL->RF modes so the live GNU Radio TX chain remains
        vector_source -> multiply_const -> usrp_sink, i.e. no Python sync_block
        is allowed to starve the UHD sink.
        """
        model = self._tdl_model_for_current_mode()
        if model is None:
            return np.asarray(samples, dtype=np.complex64).reshape(-1)
        channel = _NTNTDLChannel(
            sample_rate=self.sample_rate,
            model=model,
            rms_delay_spread_ns=self.tdl_rms_delay_spread_ns,
            doppler_hz=self.tdl_doppler_hz,
            doppler_spread_hz=self.tdl_doppler_spread_hz,
            snr_db=self.tdl_snr_db,
            seed=self.tdl_seed,
            normalize_power=self.tdl_normalize_power,
            num_sinusoids=self.tdl_param_num_sinusoids,
        )
        # Process in chunks so a high max waveform length does not create a
        # single huge temporary inside the channel block.
        x = np.asarray(samples, dtype=np.complex64).reshape(-1)
        chunks = []
        step = 65536
        for start in range(0, x.size, step):
            chunks.append(channel.process(x[start:start + step]))
        y = np.concatenate(chunks).astype(np.complex64) if chunks else np.zeros(0, dtype=np.complex64)
        # Final RMS normalization and the RF peak guard are applied after this
        # deterministic pre-render, so TDL candidates obey the same contract as
        # RF-only candidates instead of being silently forced to peak=0.9.
        return y.astype(np.complex64)

    # =========================================================
    # Application framing
    # =========================================================
    def _build_app_frame(self, payload: bytes) -> bytes:
        payload = payload or b" "
        length_bytes = len(payload).to_bytes(4, "big")
        header = self.APP_MAGIC + length_bytes
        crc = zlib.crc32(header + payload) & 0xFFFFFFFF
        return header + payload + crc.to_bytes(4, "big")

    def _parse_app_frame_exact(self, frame_bytes: bytes) -> Tuple[bool, bytes]:
        if len(frame_bytes) < 12:
            return False, b""
        if frame_bytes[:4] != self.APP_MAGIC:
            return False, b""
        payload_len = int.from_bytes(frame_bytes[4:8], "big")
        if len(frame_bytes) != payload_len + 12:
            return False, b""
        body = frame_bytes[:-4]
        crc_rx = int.from_bytes(frame_bytes[-4:], "big")
        crc_calc = zlib.crc32(body) & 0xFFFFFFFF
        if crc_rx != crc_calc:
            return False, b""
        return True, frame_bytes[8:-4]

    def _make_data_bits_for_frame(self, coded_frame_bits: np.ndarray, frame_idx: int) -> np.ndarray:
        """Build one payload-bearing data grid with random filler.

        The coded application header/payload/CRC are identical in every
        transmitted physical frame, so Viterbi/CRC recovery remains
        deterministic.  The unused capacity after the coded frame is randomized
        per physical frame, which prevents the USRP from replaying a completely
        identical data block forever and gives the constellation/decoder a more
        realistic symbol stream.
        """
        max_bits = self._max_data_bits_capacity()
        out = np.zeros(max_bits, dtype=np.int8)
        fb = np.asarray(coded_frame_bits, dtype=np.int8).reshape(-1)
        out[:fb.size] = fb[:max_bits]
        if fb.size < max_bits:
            seed = (int(self._rng_seed) + 0x9E3779B9 * (int(frame_idx) + 1) +
                    131 * int(self.M) + 17 * int(self.N)) & 0xFFFFFFFF
            rng = np.random.default_rng(seed)
            out[fb.size:] = rng.integers(0, 2, size=max_bits - fb.size, dtype=np.int8)
        return out

    def _build_one_physical_frame(self, data_bits: np.ndarray, pilot_block: np.ndarray,
                                  alpha: Optional[float] = None,
                                  beta: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        qam = self._qam_modulate(data_bits, self.mod_order)
        x_cross = qam.reshape((self.M, self.N), order="F")
        if alpha is None and beta is None:
            x_tf = self._ifdit(x_cross)
        else:
            a = float(self.alpha if alpha is None else alpha)
            b = float(self.beta if beta is None else beta)
            x_tf = self._apply_gamma_axis(self._apply_gamma_axis(x_cross, a, axis=0), -b, axis=1)
        data_block = self._heisenberg(x_tf)
        one_frame = np.concatenate([
            np.zeros(self.pre_guard_len, dtype=np.complex128),
            self.sync_preamble.astype(np.complex128),
            pilot_block,
            data_block,
            np.zeros(self.post_guard_len, dtype=np.complex128),
        ]).astype(np.complex128)
        if one_frame.size != self.frame_len:
            raise RuntimeError(f"internal frame length mismatch: {one_frame.size} != {self.frame_len}")
        return one_frame, x_cross, x_tf

    def _build_waveform_result(self, text: str, *, alpha: float, beta: float,
                               target_rms: float, contract_id: str = "") -> WaveformBuildResult:
        """Build a complete waveform without changing backend runtime state."""
        if text is None or len(text) == 0:
            text = " "
        payload = text.encode("utf-8") or b" "
        frame = self._build_app_frame(payload)
        frame_bits = self._frame_to_bits(frame)
        coded_frame_bits = self._encode_phy_bits(frame_bits)
        max_bits = self._max_data_bits_capacity()
        if coded_frame_bits.size > max_bits:
            max_payload_bytes = self._max_payload_bytes_for_current_phy()
            raise ValueError(
                f"FDIDM strict frame capacity is too small after PHY coding: MxN={self.M}x{self.N}, "
                f"mod={self.mod_order}, coding={self._coding_summary()}, capacity={max_bits} coded bits, "
                f"needed={coded_frame_bits.size} coded bits, max payload about {max_payload_bytes} bytes, "
                f"current UTF-8 text is {len(payload)} bytes. Increase N/M, use higher-order QAM, or choose coding=none."
            )

        # The pilot/training part is shared by all repeated physical frames.
        # full_htf uses MN one-hot TF probes. diag_tf and tdl_param both use a
        # single dense constant-modulus TF pilot. In tdl_param mode this dense
        # pilot is used for LS estimation of the TDL path gains.
        if self.use_full_htf:
            pilot_block = self._build_full_htf_training_waveform()
        else:
            pilot_block = self._heisenberg(self._pilot_X_tf)

        guard = np.zeros(self.inter_frame_guard_len, dtype=np.complex128)
        frames = []
        data_blocks = []
        bits_frames: List[np.ndarray] = []
        first_x_cross = None
        first_x_tf = None
        # Do not let the USRP repeat a single identical frame. Even if the UI
        # requests 1-2 physical frames, build a short pseudo-random super-cycle
        # whose application payload is the same but whose filler bits differ.
        cycle_frame_count = int(max(self.tx_frame_count, 8))
        for frame_idx in range(cycle_frame_count):
            tx_bits_i = self._make_data_bits_for_frame(coded_frame_bits, frame_idx)
            one_frame, x_cross_i, x_tf_i = self._build_one_physical_frame(
                tx_bits_i, pilot_block, alpha=alpha, beta=beta
            )
            frames.append(one_frame)
            data_blocks.append(one_frame[self._off_data:self._off_end].copy())
            bits_frames.append(tx_bits_i.astype(np.int8, copy=True))
            if first_x_cross is None:
                first_x_cross = x_cross_i.copy()
                first_x_tf = x_tf_i.copy()
            if self.inter_frame_guard_len > 0:
                frames.append(guard.copy())
        tx_cycle = np.concatenate(frames) if frames else np.zeros(1, dtype=np.complex128)
        data_samples = np.concatenate(data_blocks) if data_blocks else np.zeros(0, dtype=np.complex128)
        tx_wave, base_cycle_len, uhd_repeats = self._expand_waveform_for_uhd(tx_cycle.astype(np.complex64))
        tdl_prerendered = False
        if self._tdl_before_rf_enabled():
            tx_wave = self._make_prerendered_tdl_tx(tx_wave)
            tdl_prerendered = True
        scaled_wave, power_metrics = scale_waveform_to_rms(
            tx_wave,
            data_samples,
            target_rms=float(target_rms),
            peak_limit=float(self._tx_peak_limit),
            contract_id=contract_id,
        )
        bps = max(int(self.bits_per_symbol), 1)
        usable = (int(coded_frame_bits.size) // bps) * bps
        known_reference = (
            self._qam_modulate(coded_frame_bits[:usable], self.mod_order).astype(np.complex128)
            if usable > 0 else np.zeros(0, dtype=np.complex128)
        )
        return WaveformBuildResult(
            text=text,
            payload=payload,
            frame=frame,
            frame_bits=frame_bits.astype(np.int8),
            coded_frame_bits=coded_frame_bits.astype(np.int8),
            bits_frames=bits_frames,
            first_x_cross=(first_x_cross if first_x_cross is not None
                           else np.zeros((self.M, self.N), dtype=np.complex128)),
            first_x_tf=(first_x_tf if first_x_tf is not None
                        else np.zeros((self.M, self.N), dtype=np.complex128)),
            tx_waveform=scaled_wave.astype(np.complex64),
            base_cycle_len=int(base_cycle_len),
            uhd_repeats=int(uhd_repeats),
            tdl_prerendered=bool(tdl_prerendered),
            power_metrics=power_metrics,
            known_reference_symbols=known_reference,
        )

    def _preview_waveform_build(self, alpha: float, beta: float) -> WaveformBuildResult:
        """Preview one alpha/beta waveform without mutating live state."""
        text = str(getattr(self, "_tx_text", "") or " ")
        gamma_cache = dict(getattr(self, "_gamma_cache", {}))
        try:
            return self._build_waveform_result(
                text,
                alpha=float(alpha),
                beta=float(beta),
                target_rms=float(self._tx_rms_target),
            )
        finally:
            self._gamma_cache = gamma_cache

    def _prepare_power_contract(self, alpha: float, beta: float) -> TxPowerContract:
        baseline = self._preview_waveform_build(self.alpha, self.beta)
        candidate = self._preview_waveform_build(alpha, beta)
        contract = create_power_contract(
            baseline.power_metrics,
            candidate.power_metrics,
            baseline_alpha=float(self.alpha),
            baseline_beta=float(self.beta),
            candidate_alpha=float(alpha),
            candidate_beta=float(beta),
            requested_rms=float(self._tx_rms_target),
            peak_limit=float(self._tx_peak_limit),
        )
        self._tx_power_contract = contract
        return contract

    def _commit_waveform_build(self, alpha: float, beta: float,
                               forced_rms: Optional[float] = None,
                               contract_id: str = "",
                               text: Optional[str] = None) -> WaveformBuildResult:
        """Build and atomically publish a waveform to the backend state."""
        target_rms = float(self._tx_rms_target if forced_rms is None else forced_rms)
        result = self._build_waveform_result(
            str(getattr(self, "_tx_text", "") if text is None else text),
            alpha=float(alpha),
            beta=float(beta),
            target_rms=target_rms,
            contract_id=contract_id,
        )
        self.alpha = float(alpha)
        self.beta = float(beta)
        self._pilot_X_cross = self._fdit(self._pilot_X_tf)

        self._tx_text = result.text
        self._tx_payload = result.payload
        self._tx_frame = result.frame
        self._tx_frame_bits = result.frame_bits.copy()
        self._tx_coded_frame_bits = result.coded_frame_bits.copy()
        self._tx_coded_bits_len = int(result.coded_frame_bits.size)
        self._tx_uncoded_bits_len = int(result.frame_bits.size)
        self._tx_cycle_frame_count = int(max(self.tx_frame_count, 8))
        self._tx_base_cycle_len = int(result.base_cycle_len)
        self._tx_uhd_repeats = int(result.uhd_repeats)
        self._tx_tdl_prerendered = bool(result.tdl_prerendered)
        self._tx_bits_frame = (result.bits_frames[0].astype(np.int8, copy=True)
                               if result.bits_frames else np.zeros(self._max_data_bits_capacity(), dtype=np.int8))
        self._tx_bits_frames = [bits.astype(np.int8, copy=True) for bits in result.bits_frames]
        self._tx_x_cross = result.first_x_cross.copy()
        self._tx_x_tf = result.first_x_tf.copy()
        self._tx_waveform = result.tx_waveform.copy()
        self._refresh_tx_pilot_reference()
        self._tx_power_metrics = result.power_metrics
        self._tx_peak_limited = bool(result.power_metrics.peak_limited)
        if not contract_id:
            self._tx_power_contract = None
        self._tx_known_reference_symbols = result.known_reference_symbols.copy()
        if hasattr(self, "_debug_log"):
            self._debug(
                "INFO",
                f"TX waveform rebuilt: payload={len(result.payload)}B, uncoded={result.frame_bits.size}b, "
                f"coded={result.coded_frame_bits.size}b/{self._max_data_bits_capacity()}b, coding={self._coding_summary()}, "
                f"cycle={result.base_cycle_len} samp, repeats={result.uhd_repeats}, txvec={self._tx_waveform.size} samp, "
                f"cycle_rms={result.power_metrics.cycle_rms:.6f}, data_rms={result.power_metrics.data_rms:.6f}, "
                f"peak={result.power_metrics.peak:.6f}, PAPR={result.power_metrics.papr_db:.3f}dB, "
                f"backoff={result.power_metrics.backoff_db:.3f}dB, peak_limited={result.power_metrics.peak_limited}, "
                f"contract={result.power_metrics.contract_id or 'none'}, "
                f"TDL_prerender={result.tdl_prerendered}, mode={self.channel_mode}"
            )
        self._rx_text = ""
        self._decode_ok = False
        self._match_bytes = 0
        self._last_good_rx_payload = b""
        self._last_raw_bytes = b""
        self._ber_estimate = float("nan")
        self._last_fec_bit_ber = float("nan")
        self._last_raw_bit_ber = float("nan")
        self._latest_rx_frame_samples = np.zeros(0, dtype=np.complex64)
        self._latest_rx_data_samples = np.zeros(0, dtype=np.complex64)
        self._latest_rx_pilot_samples = np.zeros(0, dtype=np.complex64)
        self._latest_constellation = np.zeros(0, dtype=np.complex64)
        self._latest_constellation_post_eq = np.zeros(0, dtype=np.complex64)
        self._latest_constellation_pre_eq = np.zeros(0, dtype=np.complex64)
        self._latest_constellation_tf = np.zeros(0, dtype=np.complex64)
        self._last_good_constellation = np.zeros(0, dtype=np.complex64)
        self._last_constellation_is_good = False
        self._last_constellation_source = "none"
        self.last_constellation_source = "none"
        self.last_constellation_points = 0
        self.last_constellation_quality = "reset"
        self._evm_history.clear()
        self.last_evm_instant_percent = float("nan")
        self.last_evm_average_percent = float("nan")
        return result

    def _set_tx_text_internal(self, text: str):
        self._commit_waveform_build(self.alpha, self.beta, text=text)

    def _frame_structure_evidence(self) -> Dict[str, Any]:
        return frame_structure_metrics(
            data_samples=int(self.data_frame_len),
            pilot_samples=int(self.pilot_frame_len),
            sync_samples=int(self.sync_len),
            guard_samples=int(self.pre_guard_len + self.post_guard_len + self.inter_frame_guard_len),
        )

    # =========================================================
    # FSIT / FDIT (unchanged math; identical to paper Eqs. 1, 2, 6, 13)
    # =========================================================
    @staticmethod
    def _wrap_index(value: float) -> float:
        v = ((float(value) + 2.0) % 4.0) - 2.0
        if v <= -2.0 + 1e-12:
            v = 2.0
        return v

    @staticmethod
    def _ap_weight(p: int, eps: float) -> complex:
        d = float(eps) - float(p)
        return (np.cos(d * np.pi / 4.0)
                * np.cos(2.0 * d * np.pi / 4.0)
                * np.exp(1j * 3.0 * d * np.pi / 4.0))

    @staticmethod
    def _unitary_dft_matrix(order: int) -> np.ndarray:
        n = int(order)
        k = np.arange(n, dtype=np.float64)
        return np.exp(-1j * 2.0 * np.pi * np.outer(k, k) / max(n, 1)) / np.sqrt(max(n, 1))

    def _gamma(self, order: int, eps: float) -> np.ndarray:
        n = int(order)
        e = self._wrap_index(float(eps))
        key = (n, round(e, 12))
        if key in self._gamma_cache:
            return self._gamma_cache[key]
        F = self._unitary_dft_matrix(n)
        I = np.eye(n, dtype=np.complex128)
        powers = [I, F, F @ F, F.conj().T]
        G = np.zeros((n, n), dtype=np.complex128)
        for p in range(4):
            G += powers[p] * self._ap_weight(p, e)
        # Defensive: the DFT matrix this codebase uses is symmetric (F[k,l] = F[l,k]),
        # so all gamma powers are symmetric. The vec/kron simplification later relies
        # on this. Assert it now so a future basis change cannot break things silently.
        assert np.max(np.abs(G - G.T)) < 1e-9, "gamma must stay symmetric for kron simplification"
        self._gamma_cache[key] = G
        return G

    @staticmethod
    def _dft_power_apply_axis(arr: np.ndarray, power: int, axis: int) -> np.ndarray:
        """Apply the unitary DFT matrix power F^p along one matrix axis.

        This is the FFT-form counterpart of the dense matrix powers used in
        _gamma(). It follows the same unitary DFT convention as
        _unitary_dft_matrix(): F is fft/sqrt(n), F^2 is the DFT permutation,
        and F^3 is ifft*sqrt(n).
        """
        x = np.asarray(arr, dtype=np.complex128)
        axis = int(axis) % x.ndim
        n = int(x.shape[axis])
        p = int(power) % 4
        if p == 0 or n <= 1:
            return x.astype(np.complex128, copy=True)
        if p == 1:
            return (np.fft.fft(x, axis=axis) / np.sqrt(float(n))).astype(np.complex128)
        if p == 3:
            return (np.fft.ifft(x, axis=axis) * np.sqrt(float(n))).astype(np.complex128)
        idx = np.concatenate(([0], np.arange(n - 1, 0, -1))).astype(np.int64)
        return np.take(x, idx, axis=axis).astype(np.complex128)

    def _apply_gamma_axis(self, arr: np.ndarray, eps: float, axis: int) -> np.ndarray:
        """Apply Gamma^(eps) along one axis using the paper's 4-DFT sum.

        The paper's complexity comparison decomposes FDIT into groups of DFTs
        instead of dense Gamma matrix multiplication. This helper implements
        that decomposition for modulation/demodulation while _gamma() remains
        available for the paper Eq.(29) matrix receiver.
        """
        x = np.asarray(arr, dtype=np.complex128)
        e = self._wrap_index(float(eps))
        out = np.zeros_like(x, dtype=np.complex128)
        for p in range(4):
            w = self._ap_weight(p, e)
            if abs(w) > 1e-14:
                out += w * self._dft_power_apply_axis(x, p, axis=axis)
        return out.astype(np.complex128)

    def _ifdit(self, x_cross: np.ndarray) -> np.ndarray:
        # Paper Eq. 6: X_TF = Gamma_M(alpha) @ X @ Gamma_N(-beta).
        # Implemented through the paper's 4-DFT decomposition rather than
        # dense Gamma matrix multiplication.
        x = np.asarray(x_cross, dtype=np.complex128)
        return self._apply_gamma_axis(self._apply_gamma_axis(x, self.alpha, axis=0), -self.beta, axis=1)

    def _fdit(self, y_tf: np.ndarray) -> np.ndarray:
        # Paper Eq. 13: Y = Gamma_M(-alpha) @ Y_TF @ Gamma_N(beta).
        y = np.asarray(y_tf, dtype=np.complex128)
        return self._apply_gamma_axis(self._apply_gamma_axis(y, -self.alpha, axis=0), self.beta, axis=1)

    # =========================================================
    # Heisenberg / Wigner
    # =========================================================
    def _heisenberg(self, x_tf: np.ndarray) -> np.ndarray:
        x_tf = np.asarray(x_tf, dtype=np.complex128)
        parts = []
        for n in range(self.N):
            td = np.fft.ifft(x_tf[:, n]) * np.sqrt(self.M)
            cp = td[-self.cp_len:] if self.cp_len > 0 else np.zeros(0, dtype=np.complex128)
            parts.append(np.concatenate([cp, td]))
        return np.concatenate(parts).astype(np.complex128)

    def _wigner(self, samples: np.ndarray) -> np.ndarray:
        samples = np.asarray(samples, dtype=np.complex128).reshape(-1)
        expected = self.N * self.block_len
        if samples.size < expected:
            raise ValueError("not enough samples for Wigner transform")
        blocks = samples[:expected].reshape(self.N, self.block_len)
        y = np.zeros((self.M, self.N), dtype=np.complex128)
        for n in range(self.N):
            td = blocks[n, self.cp_len:self.cp_len + self.M]
            y[:, n] = np.fft.fft(td) / np.sqrt(self.M)
        return y

    # =========================================================
    # Sync / CFO
    # =========================================================
    def _build_sync_preamble(self, half_len: int) -> np.ndarray:
        idx = np.arange(half_len, dtype=np.float64)
        half = np.exp(1j * 2.0 * np.pi * idx * (idx + 1.0) / max(2.0 * half_len, 1.0))
        half = half / np.sqrt(np.mean(np.abs(half) ** 2) + 1e-12)
        return np.concatenate([half, half]).astype(np.complex128)

    def _sync_metric(self, rx: np.ndarray) -> np.ndarray:
        """CFO-tolerant Schmidl-Cox-like sync metric.

        v31 used a sharp known-preamble cross-correlation gated by the repeated
        half autocorrelation.  That is excellent at small CFO, but at high
        common Doppler the cross-correlation can collapse before CFO is known.
        v33 therefore keeps the same sharp metric when it is available and
        falls back to the normalized repeated-half autocorrelation as a coarse,
        CFO-insensitive detector.  Timing is refined later with a CFO-scanned
        cross-correlation, so the broader autocorrelation plateau is safe.
        """
        rx = np.asarray(rx, dtype=np.complex128).reshape(-1)
        Ls = int(self.sync_len)
        L = int(self.sync_half_len)
        sync = np.asarray(getattr(self, "sync_preamble", np.zeros(0, dtype=np.complex128)), dtype=np.complex128).reshape(-1)
        sync_energy = float(getattr(self, "_sync_energy", float("nan")))
        if (rx.size < Ls + 1 or L <= 0 or Ls <= 0 or sync.size != Ls
                or not np.isfinite(sync_energy) or sync_energy <= 1e-12):
            return np.zeros(1, dtype=np.float64)
        # Non-finite IQ must never create a synchronization peak. Replacing
        # invalid samples with zero keeps the vector shape and makes all
        # subsequent metrics finite while reducing the affected energy.
        if not np.all(np.isfinite(rx)):
            rx = np.nan_to_num(rx, nan=0.0, posinf=0.0, neginf=0.0)
        rx_abs2 = np.abs(rx) ** 2
        cum = np.concatenate([[0.0], np.cumsum(rx_abs2)])

        # Known-preamble cross-correlation: sharp, but sensitive to large CFO.
        cross_corr = np.correlate(rx, sync, mode="valid")
        seg_energy = cum[Ls:] - cum[: rx.size - Ls + 1]
        m_cross = (np.abs(cross_corr) ** 2) / (self._sync_energy * (seg_energy + 1e-12))

        # Repeated-half autocorrelation: CFO-insensitive, but produces a plateau.
        prod = np.conj(rx[:-L]) * rx[L:]
        prod_cum = np.concatenate([[0.0 + 0.0j], np.cumsum(prod)])
        P = prod_cum[L:] - prod_cum[: prod.size - L + 1]
        R_a = cum[L: rx.size - L + 1] - cum[: rx.size - 2 * L + 1]
        R_b = cum[2 * L: rx.size + 1] - cum[L: rx.size - L + 1]
        m_auto = (np.abs(P) ** 2) / (R_a * R_b + 1e-12)

        n = min(m_cross.size, m_auto.size)
        m_cross = m_cross[:n]
        m_auto = m_auto[:n]
        gate = (m_auto > 0.18).astype(np.float64)
        # The 0.85 factor prevents pure autocorr plateaus from out-ranking a
        # valid sharp cross-corr peak at low CFO, while still letting high-CFO
        # frames pass the 0.30 detector threshold.
        metric = np.maximum(m_cross * gate, 0.85 * m_auto)
        return np.nan_to_num(metric, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)

    def _preamble_cfo_period_hz(self) -> float:
        return float(self.sample_rate) / max(float(self.sync_half_len), 1.0)

    def _preamble_cfo_unambiguous_hz(self) -> float:
        return 0.5 * self._preamble_cfo_period_hz()

    def _bounded_preamble_cfo_alias_hz(self, alias_hz: float) -> float:
        """Normalize a repeated-preamble alias to a finite scan range."""
        try:
            fs = float(getattr(self, "sample_rate", 0.0))
        except (TypeError, ValueError, OverflowError):
            fs = 0.0
        if not np.isfinite(fs) or fs <= 0.0:
            fs = 1.0
        try:
            half_len = float(getattr(self, "sync_half_len", 0.0))
        except (TypeError, ValueError, OverflowError):
            half_len = 0.0
        if not np.isfinite(half_len) or half_len <= 0.0:
            half_len = 1.0
        period = fs / half_len
        if not np.isfinite(period) or period <= 0.0:
            period = fs
        try:
            alias = float(alias_hz)
        except (TypeError, ValueError, OverflowError):
            alias = 0.0
        if not np.isfinite(alias):
            alias = 0.0
        alias = ((alias + 0.5 * period) % period) - 0.5 * period
        try:
            configured_max = float(getattr(self, "cfo_search_max_hz", 0.0))
        except (TypeError, ValueError, OverflowError):
            configured_max = 0.0
        max_hz = min(configured_max, 0.49 * fs) if np.isfinite(configured_max) and configured_max > 0.0 else 0.0
        if not np.isfinite(max_hz) or max_hz <= 0.0:
            return 0.0
        return float(np.clip(alias, -max_hz, max_hz))

    def _cfo_hint_hz(self) -> Optional[float]:
        """Return a soft CFO prior for alias resolution, never a hard override."""
        key = self._current_cfo_mode_key() if hasattr(self, "_current_cfo_mode_key") else ""
        last = float(getattr(self, "_last_good_cfo_hz", float("nan")))
        if (np.isfinite(last) and str(getattr(self, "_last_good_cfo_mode_key", "")) == key):
            return float(last)
        # In software-TDL-involved tests the configured common Doppler is a useful
        # first-run prior.  Real RF oscillator offset is still measured by the
        # preamble, so this is only used to break low-score alias ties.
        if self._software_channel_enabled():
            fd = float(getattr(self, "tdl_doppler_hz", 0.0))
            if abs(fd) > 1e-9:
                return fd
        return None

    def _choose_cfo_from_scored_candidates(self, alias_hz: float, scored: List[Tuple[float, float]]) -> Tuple[float, float, str]:
        """Choose a CFO candidate without letting low-score scan aliases run away.

        The repeated-half phase gives an alias in ±Fs/(2L).  Wide scanning is
        only trusted when the compensated known-preamble score is strong or when
        a candidate agrees with a recent good CFO / configured Doppler hint.
        This directly suppresses the observed fd=0 false locks around ±47 kHz.
        """
        safe_alias = self._bounded_preamble_cfo_alias_hz(alias_hz)
        if not scored:
            return safe_alias, 0.0, "empty"
        try:
            fs = float(getattr(self, "sample_rate", 0.0))
        except (TypeError, ValueError, OverflowError):
            fs = 0.0
        try:
            configured_max = float(getattr(self, "cfo_search_max_hz", 0.0))
        except (TypeError, ValueError, OverflowError):
            configured_max = 0.0
        scan_max = min(configured_max, 0.49 * fs) if np.isfinite(fs) and fs > 0.0 and np.isfinite(configured_max) and configured_max > 0.0 else 0.0
        scored = [
            (float(c), float(np.clip(v, 0.0, 1.0)))
            for c, v in scored
            if np.isfinite(c) and np.isfinite(v) and abs(float(c)) <= scan_max + 1e-9
        ]
        if not scored:
            return safe_alias, 0.0, "empty_nonfinite"
        alias = safe_alias
        unamb = float(self._preamble_cfo_unambiguous_hz())
        min_score = float(getattr(self, "cfo_scan_min_score", 0.55))
        jump_guard = float(getattr(self, "cfo_scan_jump_guard_hz", 12000.0))
        best_cfo, best_score = max(scored, key=lambda x: x[1])
        alias_cfo, alias_score = min(scored, key=lambda x: abs(x[0] - alias))
        hint = self._cfo_hint_hz()

        # Prefer the last-good/configured-Doppler neighborhood when it is nearly
        # as good as the absolute max.  This avoids jumping between equivalent
        # aliases on noisy transition windows.
        if hint is not None and np.isfinite(hint):
            hint_cfo, hint_score = min(scored, key=lambda x: abs(x[0] - float(hint)))
            if abs(best_cfo - float(hint)) > jump_guard and best_score < 0.75:
                if hint_score >= max(0.35, 0.78 * best_score):
                    return float(hint_cfo), float(hint_score), "hint_guard"
            if hint_score >= max(min_score, 0.90 * best_score):
                return float(hint_cfo), float(hint_score), "hint"

        # No reliable prior: do not trust a far alias unless the known-preamble
        # correlation after compensation is objectively strong.
        if abs(best_cfo - alias) > 0.5:
            if best_score < min_score:
                return float(alias_cfo), float(alias_score), "alias_low_scan_score"
            if abs(best_cfo) > max(unamb * 1.25, abs(alias) + unamb) and best_score < max(min_score, alias_score + 0.18):
                return float(alias_cfo), float(alias_score), "alias_jump_guard"

        return float(best_cfo), float(best_score), "scan_best" if abs(best_cfo - alias) > 0.5 else "alias_best"

    def _preamble_cfo_candidates(self, alias_hz: float) -> List[float]:
        """Return CFO candidates that share the same repeated-half phase.

        The repeated preamble estimates CFO modulo Fs/L.  Candidate values are
        alias_hz + k*Fs/L within ±cfo_search_max_hz, then the known preamble
        chooses the best one by compensated cross-correlation.
        """
        alias = self._bounded_preamble_cfo_alias_hz(alias_hz)
        period = float(self._preamble_cfo_period_hz())
        if not np.isfinite(period) or period <= 0.0:
            period = max(float(getattr(self, "sample_rate", 1.0)), 1.0)
        if not bool(getattr(self, "cfo_search_enable", True)):
            return [alias]
        try:
            configured_max = float(getattr(self, "cfo_search_max_hz", 0.0))
        except (TypeError, ValueError, OverflowError):
            configured_max = 0.0
        fs = float(getattr(self, "sample_rate", 1.0))
        if not np.isfinite(fs) or fs <= 0.0:
            fs = 1.0
        max_hz = min(configured_max, 0.49 * fs) if np.isfinite(configured_max) and configured_max > 0.0 else 0.0
        if not np.isfinite(max_hz) or max_hz <= 0.0:
            return [alias]
        if max_hz <= self._preamble_cfo_unambiguous_hz() + 1e-9:
            return [alias]
        k_min = int(np.ceil((-max_hz - alias) / period))
        k_max = int(np.floor((max_hz - alias) / period))
        cands = []
        for k in range(k_min, k_max + 1):
            candidate = alias + k * period
            if np.isfinite(candidate) and abs(candidate) <= max_hz + 1e-9:
                cands.append(float(candidate))
        # Always include an in-range alias if numerical endpoint rounding
        # leaves the computed k interval empty.
        if not any(abs(c - alias) < 1e-9 for c in cands):
            cands.insert(0, alias)
        return cands or [alias]

    def _score_preamble_cfo(self, rx: np.ndarray, sync_start: int, cfo_hz: float) -> float:
        sync = self.sync_preamble.astype(np.complex128)
        Ls = int(sync.size)
        s = int(sync_start)
        if (s < 0 or s + Ls > rx.size or not np.isfinite(float(cfo_hz))
                or not np.isfinite(float(getattr(self, "_sync_energy", float("nan"))))):
            return 0.0
        seg = np.asarray(rx[s:s + Ls], dtype=np.complex128)
        if not np.all(np.isfinite(seg)):
            return 0.0
        n = np.arange(Ls, dtype=np.float64)
        seg = seg * np.exp(-1j * 2.0 * np.pi * float(cfo_hz) * n / max(float(self.sample_rate), 1e-12))
        denom = float(self._sync_energy) * (float(np.vdot(seg, seg).real) + 1e-12)
        if not np.isfinite(denom) or denom <= 1e-12:
            return 0.0
        value = float((np.abs(np.vdot(sync, seg)) ** 2) / denom)
        return float(np.clip(value, 0.0, 1.0)) if np.isfinite(value) else 0.0

    def _refine_sync_and_cfo(self, rx: np.ndarray, coarse: int, search_radius: int = 24) -> Tuple[int, float, float, float]:
        """Refine sync timing and resolve high-Doppler CFO ambiguity.

        Returns (sync_start, cfo_hz, normalized_score, alias_hz).  v33 first
        scores every alias candidate for each timing hypothesis, then applies a
        conservative alias guard so dirty startup/reconfigure windows cannot
        select a low-correlation ±50 kHz CFO when the physical link is near 0 Hz.
        """
        Ls = int(self.sync_len)
        lo = max(0, int(coarse) - int(search_radius))
        hi = min(rx.size - Ls, int(coarse) + int(search_radius))
        best_idx = int(coarse)
        best_cfo = 0.0
        best_alias = 0.0
        best_score = -1.0
        best_reason = "init"
        for s in range(lo, hi + 1):
            alias = self._estimate_cfo_from_preamble(rx, s)
            scored = []
            for cand in self._preamble_cfo_candidates(alias):
                scored.append((float(cand), self._score_preamble_cfo(rx, s, cand)))
            chosen_cfo, chosen_score, reason = self._choose_cfo_from_scored_candidates(alias, scored)
            # Mildly prefer the alias/hint-guarded solution if scores tie; this
            # keeps CFO continuous across successive frames.
            tie_bonus = 1e-4 if reason.startswith(("alias", "hint")) else 0.0
            if chosen_score + tie_bonus > best_score:
                best_score = float(chosen_score)
                best_idx = int(s)
                best_cfo = float(chosen_cfo)
                best_alias = float(alias)
                best_reason = str(reason)
        self._last_cfo_alias_hz = float(best_alias)
        self._last_cfo_scan_score = float(best_score)
        self._last_cfo_unambiguous_hz = float(self._preamble_cfo_unambiguous_hz())
        if abs(best_cfo - best_alias) > 0.5 and (best_score < float(getattr(self, "cfo_scan_min_score", 0.55))):
            self._debug("DEBUG",
                        f"CFO scan guarded: reason={best_reason}, alias={best_alias:.1f}Hz, "
                        f"chosen={best_cfo:.1f}Hz, score={best_score:.3f}")
        return best_idx, best_cfo, best_score, best_alias

    def _refined_preamble_is_reliable(self, score: float) -> bool:
        """Decide whether a candidate really matches the deterministic preamble.

        The coarse metric contains a repeated-half autocorrelation term so that
        timing remains usable under CFO. Noise can occasionally create a high
        value for that term. Channel estimation and EVM are therefore allowed
        only after the CFO-compensated full-preamble correlation passes this
        separate gate.
        """
        value = float(score)
        threshold = float(getattr(self, "preamble_refine_min_score", 0.20))
        return bool(np.isfinite(value) and value >= threshold)

    def _find_sync_peaks(self, metric: np.ndarray, max_candidates: Optional[int] = None) -> List[int]:
        if metric.size <= 3:
            return []
        if max_candidates is None:
            # A probe vector may contain several frames.  Scale the search
            # budget with the available span while keeping pathological noise
            # windows bounded.
            max_candidates = int(np.clip(metric.size // max(self.frame_len, 1) + 2, 3, 16))
        max_candidates = max(1, int(max_candidates))
        max_metric = float(np.max(metric))
        if max_metric < self.sync_metric_threshold:
            return []
        thr = max(self.sync_metric_threshold, 0.55 * max_metric)
        peaks: List[Tuple[float, int]] = []
        for i in range(1, metric.size - 1):
            if metric[i] >= thr and metric[i] >= metric[i - 1] and metric[i] >= metric[i + 1]:
                peaks.append((float(metric[i]), int(i)))
        if not peaks:
            idx = int(np.argmax(metric))
            return [idx]
        peaks.sort(key=lambda x: x[0], reverse=True)
        out: List[int] = []
        min_sep = max(1, self.frame_len // 2)
        for _, idx in peaks:
            if all(abs(idx - j) > min_sep for j in out):
                out.append(idx)
            if len(out) >= max_candidates:
                break
        return out

    def _refine_sync_start(self, rx: np.ndarray, coarse: int, search_radius: int = 24) -> int:
        sync = self.sync_preamble.astype(np.complex128)
        Ls = sync.size
        lo = max(0, int(coarse) - int(search_radius))
        hi = min(rx.size - Ls, int(coarse) + int(search_radius))
        best_idx = int(coarse)
        best_score = -1.0
        for s in range(lo, hi + 1):
            seg = rx[s:s + Ls]
            score = float((np.abs(np.vdot(sync, seg)) ** 2)
                          / (self._sync_energy * (np.vdot(seg, seg).real + 1e-12)))
            if score > best_score:
                best_score = score
                best_idx = int(s)
        return best_idx

    def _estimate_cfo_from_preamble(self, rx: np.ndarray, sync_start: int) -> float:
        L = int(self.sync_half_len)
        if sync_start + 2 * L > rx.size:
            return 0.0
        a = rx[sync_start:sync_start + L]
        b = rx[sync_start + L:sync_start + 2 * L]
        P = np.sum(np.conj(a) * b)
        if not (np.isfinite(P.real) and np.isfinite(P.imag)) or abs(P) <= 1e-15:
            return 0.0
        phase = float(np.angle(P))
        est = phase * float(self.sample_rate) / (2.0 * np.pi * max(L, 1))
        # The repeated-half estimator is unambiguous only within +/- Fs/(2L).
        # Clamp pathological numerical results before they enter alias search.
        limit = 0.5 * float(self._preamble_cfo_period_hz())
        return float(np.clip(est, -limit, limit)) if np.isfinite(est) else 0.0

    def _estimate_residual_cfo_from_pilot(self, pilot_samples: np.ndarray) -> float:
        """Refine residual CFO using all adjacent pilot OFDM symbols.

        The v31 implementation used only pilot symbols 0 and 1.  v33 keeps the averaged
        all adjacent pairs with magnitude weighting, which lowers estimator
        variance and makes the result less sensitive to one faded subcarrier.
        The output is sanity-limited because this estimator assumes a mostly
        diagonal, slowly varying TF channel; under strong TDL/Doppler it can be
        biased and should not override the preamble CFO by an implausible amount.
        """
        self.last_residual_cfo_hz = 0.0
        self.last_residual_cfo_confidence = 0.0
        self.last_residual_cfo_pair_count = 0
        self.last_residual_cfo_phase_std_rad = float("nan")
        self.last_residual_cfo_accepted = False
        self.last_residual_cfo_reject_reason = "insufficient_symbols"
        if self.N < 2:
            return 0.0
        try:
            y_tf = self._wigner(pilot_samples)
        except (ValueError, TypeError):
            self.last_residual_cfo_reject_reason = "pilot_transform_failed"
            return 0.0
        x_tf = self._pilot_X_tf
        safe_x = np.where(np.abs(x_tf) < 1e-10, 1e-10 + 0j, x_tf)
        h = y_tf / safe_x
        ratios = h[:, 1:] * np.conj(h[:, :-1])
        weights = np.abs(h[:, 1:]) * np.abs(h[:, :-1])
        good = np.isfinite(ratios) & np.isfinite(weights) & (weights > 1e-10)
        if not np.any(good):
            self.last_residual_cfo_reject_reason = "no_finite_pairs"
            return 0.0
        # Robustly drop the weakest 20% pair products when enough samples exist.
        ww = weights[good]
        rr = ratios[good]
        if ww.size >= 8:
            floor = float(np.percentile(ww, 20.0))
            keep = ww >= floor
            ww = ww[keep]
            rr = rr[keep]
        self.last_residual_cfo_pair_count = int(ww.size)
        min_pairs = max(4, int(self.N // 2))
        if ww.size < min_pairs:
            self.last_residual_cfo_reject_reason = "too_few_pairs"
            return 0.0
        unit = rr / np.maximum(np.abs(rr), 1e-12)
        phasor = np.sum(ww * unit)
        if not (np.isfinite(phasor.real) and np.isfinite(phasor.imag)) or abs(phasor) < 1e-12:
            self.last_residual_cfo_reject_reason = "incoherent_pairs"
            return 0.0
        concentration = float(abs(phasor) / max(float(np.sum(ww)), 1e-12))
        phase_resid = np.angle(unit * np.exp(-1j * np.angle(phasor)))
        phase_std = float(np.sqrt(np.sum(ww * phase_resid ** 2) / max(float(np.sum(ww)), 1e-12)))
        self.last_residual_cfo_confidence = concentration
        self.last_residual_cfo_phase_std_rad = phase_std
        if concentration < 0.35 or not np.isfinite(phase_std) or phase_std > 1.25:
            self.last_residual_cfo_reject_reason = "low_phase_coherence"
            return 0.0
        phase = float(np.angle(phasor))
        block_period = float(self.block_len) / max(self.sample_rate, 1e-12)
        est = float(phase / (2.0 * np.pi * max(block_period, 1e-12)))
        max_abs = min(float(getattr(self, "residual_cfo_max_hz", 5000.0)),
                      0.45 * float(self.sample_rate) / max(float(self.block_len), 1.0))
        if not np.isfinite(est):
            self.last_residual_cfo_reject_reason = "nonfinite_estimate"
            return 0.0
        if abs(est) > max_abs:
            self._debug("DEBUG", f"residual CFO rejected as out-of-range: {est:.1f} Hz > {max_abs:.1f} Hz")
            self.last_residual_cfo_reject_reason = "out_of_range"
            return 0.0
        # A sub-Hz correction is below the practical resolution of a short pilot;
        # accepting it only injects estimator noise into an otherwise locked frame.
        if abs(est) < 0.5:
            self.last_residual_cfo_reject_reason = "deadband"
            return 0.0
        self.last_residual_cfo_hz = float(est)
        self.last_residual_cfo_accepted = True
        self.last_residual_cfo_reject_reason = "accepted"
        return est

    def _fdidm_tx_matrix(self) -> np.ndarray:
        """A in vec(X_TF)=A vec(X), matching paper Eq. (25)."""
        return np.kron(self._gamma(self.N, -self.beta), self._gamma(self.M, self.alpha)).astype(np.complex128)

    def _fdidm_rx_matrix(self) -> np.ndarray:
        """Phi=A^H in y=Phi y_TF, matching paper Eqns. (27)-(29)."""
        return np.kron(self._gamma(self.N, self.beta), self._gamma(self.M, -self.alpha)).astype(np.complex128)

    def _clear_channel_cache(self):
        """Drop cached full-H_TF / TDL-param CSI and derived cross-domain matrices."""
        self._cached_htf_full = None
        self._cached_htf_leakage = float("nan")
        self._cached_htf_frame_counter = -10**18
        self._cached_H_cross = None
        self._cached_Hh_cross = None
        self._cached_HhH_cross = None
        self._cached_Phi = None
        self._cached_H_cond_proxy = float("nan")
        self._full_htf_estimates = 0
        if hasattr(self, "_tdl_param_basis_cache"):
            self._tdl_param_basis_cache.clear()
        self._last_tdl_param_gains = np.zeros(0, dtype=np.complex128)
        self._last_tdl_param_paths = []
        self._last_tdl_param_fit_nmse = float("nan")
        self.last_tdl_param_path_count = 0
        self.last_tdl_param_rank = 0
        self.last_tdl_param_cond = float("nan")

    def _snapshot_channel_cache(self) -> Dict[str, Any]:
        """Take a shallow/deep-enough snapshot so a bad full-H update can be rolled back."""
        return {
            "htf": None if self._cached_htf_full is None else self._cached_htf_full.copy(),
            "leakage": float(self._cached_htf_leakage),
            "frame_counter": int(self._cached_htf_frame_counter),
            "H": None if self._cached_H_cross is None else self._cached_H_cross.copy(),
            "Hh": None if self._cached_Hh_cross is None else self._cached_Hh_cross.copy(),
            "HhH": None if self._cached_HhH_cross is None else self._cached_HhH_cross.copy(),
            "Phi": None if self._cached_Phi is None else self._cached_Phi.copy(),
            "cond": float(self._cached_H_cond_proxy),
            "estimates": int(self._full_htf_estimates),
        }

    def _restore_channel_cache(self, snap: Optional[Dict[str, Any]]):
        if not snap:
            self._clear_channel_cache()
            return
        self._cached_htf_full = snap.get("htf")
        self._cached_htf_leakage = float(snap.get("leakage", float("nan")))
        self._cached_htf_frame_counter = int(snap.get("frame_counter", -10**18))
        self._cached_H_cross = snap.get("H")
        self._cached_Hh_cross = snap.get("Hh")
        self._cached_HhH_cross = snap.get("HhH")
        self._cached_Phi = snap.get("Phi")
        self._cached_H_cond_proxy = float(snap.get("cond", float("nan")))
        self._full_htf_estimates = int(snap.get("estimates", self._full_htf_estimates))

    def _should_refresh_full_htf(self) -> bool:
        if not self.use_full_htf:
            return False
        if self._cached_htf_full is None or self._cached_H_cross is None:
            return True
        # One-shot full-H_TF mode reuses cached CSI until explicitly cleared.
        # Once a good H_TF is cached, never re-estimate on later frames unless
        # reset_full_htf_cache() or a structural/channel reconfigure clears it.
        if bool(getattr(self, "full_htf_once", True)):
            return False
        # Backward-compatible periodic refresh can still be enabled explicitly
        # by setting full_htf_once=False.
        return (int(self._frames_decode_ok) - int(self._cached_htf_frame_counter)) >= int(self.full_htf_update_interval_frames)

    def _prepare_full_htf_cache(self, htf: np.ndarray, leakage: float) -> Dict[str, Any]:
        """Build full-H products without publishing a sync candidate as CSI."""
        K = int(self.full_htf_order)
        Htf = np.asarray(htf, dtype=np.complex128)
        if Htf.shape != (K, K):
            raise ValueError(f"H_TF shape mismatch for cache: {Htf.shape} != {(K, K)}")
        A = self._fdidm_tx_matrix()
        Phi = self._fdidm_rx_matrix()
        H = Phi @ Htf @ A
        Hh = H.conj().T
        try:
            singular_values = np.linalg.svd(H, compute_uv=False)
        except np.linalg.LinAlgError:
            singular_values = np.zeros(0, dtype=np.float64)
        finite_sv = singular_values[np.isfinite(singular_values) & (singular_values > 1e-12)]
        cond = (float(np.max(finite_sv) / np.min(finite_sv))
                if finite_sv.size else float("inf"))
        return {
            "htf": Htf.copy(), "leakage": float(leakage),
            "H": H, "Hh": Hh, "HhH": Hh @ H, "Phi": Phi,
            "cond": cond,
            "singular_values": singular_values,
        }

    def _commit_full_htf_cache(self, prepared: Dict[str, Any]):
        """Publish the selected, quality-accepted candidate for later frames."""
        self._cached_htf_full = prepared["htf"]
        self._cached_htf_leakage = float(prepared["leakage"])
        self._cached_htf_frame_counter = int(self._frames_decode_ok)
        self._cached_H_cross = prepared["H"]
        self._cached_Hh_cross = prepared["Hh"]
        self._cached_HhH_cross = prepared["HhH"]
        self._cached_Phi = prepared["Phi"]
        self._cached_H_cond_proxy = float(prepared["cond"])
        self._full_htf_estimates += 1

    def _cache_full_htf(self, htf: np.ndarray, leakage: float):
        """Cache H_TF and its cross-domain products for reuse."""
        self._commit_full_htf_cache(self._prepare_full_htf_cache(htf, leakage))

    # =========================================================
    # Channel estimation
    # =========================================================
    def _estimate_htf_full_from_pilot(self, pilot_samples: np.ndarray) -> Tuple[np.ndarray, float]:
        """Estimate the full H_TF matrix in paper Eq. (20).

        Returns H_TF with column-wise vec order.  The second return value is
        an off-diagonal energy ratio, useful as a diagnostic: it is close to 0
        only when the TF channel is nearly diagonal.
        """
        K = int(self.full_htf_order)
        expected = K * self.data_frame_len
        if pilot_samples.size < expected:
            raise ValueError(f"not enough full-H_TF pilot samples: {pilot_samples.size} < {expected}")
        Htf = np.zeros((K, K), dtype=np.complex128)
        amp = self.training_amplitude * np.sqrt(max(self.M, 1))
        amp = amp if abs(amp) > 1e-12 else 1.0
        for k in range(K):
            blk = pilot_samples[k * self.data_frame_len:(k + 1) * self.data_frame_len]
            Htf[:, k] = self._wigner(blk).reshape(-1, order="F") / amp
        total = float(np.linalg.norm(Htf, "fro") ** 2) + 1e-12
        diag = np.diag(np.diag(Htf))
        offdiag_ratio = float(np.linalg.norm(Htf - diag, "fro") ** 2 / total)
        return Htf, offdiag_ratio

    def _estimate_htf_diag_from_pilot(self, pilot_samples: np.ndarray, *,
                                      commit: bool = True, return_csi: bool = False):
        """Robust per-subcarrier TF channel estimate from one dense pilot frame.

        For a channel that is time-invariant over a frame and whose delay spread
        fits inside the CP (short-range RF/cable loopback, or a *static* software
        TDL), the TF channel is diagonal and constant across the N OFDM symbols:
        Y_TF[m,n] = H[m] * X_TF[m,n] + w.  The naive per-cell estimate Y/X is the
        v18 behaviour and is what scattered the constellation on real hardware,
        because every data cell was equalised by a single noisy gain.

        Two estimator improvements:

          1. LS averaging across the N pilot symbols.  With a constant-modulus
             pilot this is the noise-optimal (MRC) estimate for a static channel
             and gives an ~N-fold estimation-noise reduction (~9 dB for N=8).

          2. Impulse-response denoising.  ifft(H) is the cyclic channel impulse
             response; for a CP-fitting channel its energy lives in the first
             few taps while estimation noise is spread over all M taps.  Taps
             that are both outside the CP-protected span *and* below a robust
             tail-noise threshold are zeroed before transforming back.  Genuine
             channel taps are always kept, so this never deletes channel energy.

        Returns (h_tf (M,N), selectivity, noise_var_cell).  The receive
        candidate search sets ``commit=False`` and ``return_csi=True`` so a
        rejected candidate cannot change the cross-frame CSI cache.
        """
        y_tf = self._wigner(pilot_samples)                       # (M, N)
        x_tf = self._pilot_X_tf                                   # (M, N), |x|=const
        safe_x = np.where(np.abs(x_tf) < 1e-10, 1e-10 + 0j, x_tf)
        h_cell = (y_tf / safe_x).astype(np.complex128)           # raw per-cell

        # This is a model-fit diagnostic only.  It intentionally observes the
        # raw current-frame pilot grid and does not feed back into smoothing or
        # equalization, so existing receiver behaviour remains unchanged.
        raw_diagonal_fit = np.repeat(np.mean(h_cell, axis=1)[:, None], self.N, axis=1)
        self._last_pilot_fit_metrics = measure_pilot_fit(h_cell, raw_diagonal_fit)

        # Smooth the complete time-frequency pilot estimate once per frame.  The
        # equalizer below still consumes the time average, while the adaptive
        # worker receives this time-resolved copy so beta is not erased.
        # Each dense pilot already averages N symbols for the diagonal
        # equalizer.  Independent RF frames have arbitrary common LO phase;
        # mixing their complex CSI without phase registration corrupted live
        # EVM even though the current pilot had a clean fit.  Keep the current
        # frame as the production default.  An explicit weight below 1 is
        # retained only for controlled experiments with phase-coherent input.
        weight = float(np.clip(getattr(self, "_diag_csi_smooth_weight", 1.0), 0.02, 1.0))
        previous = getattr(self, "_diag_csi_smooth", None)
        if previous is not None and np.shape(previous) == np.shape(h_cell) and np.all(np.isfinite(previous)):
            h_cell_smooth = ((1.0 - weight) * np.asarray(previous, dtype=np.complex128) + weight * h_cell)
        else:
            h_cell_smooth = h_cell.copy()
        if commit:
            self._diag_csi_smooth = h_cell_smooth.copy()
            self._latest_adaptive_diag_csi = h_cell_smooth.copy()

        # (1) average across the N pilot OFDM symbols -> per-subcarrier response.
        h_freq = np.mean(h_cell_smooth, axis=1)                   # (M,)

        # MMSE needs the current-frame disturbance power.  Measuring the
        # residual after EWMA CSI smoothing suppresses independent noise by
        # roughly weight/(2-weight) (ninefold for the default weight=0.2),
        # causing severe under-loading on faded subcarriers.
        raw_resid = h_cell - np.mean(h_cell, axis=1)[:, None]
        # h_cell=Ypilot/Xpilot, so its residual is in channel-coefficient
        # units.  Convert back to data-grid noise power for the MMSE load.
        pilot_power = float(np.mean(np.abs(x_tf) ** 2))
        noise_var_cell = (float(np.mean(np.abs(raw_resid) ** 2)) * pilot_power
                          if raw_resid.size > h_freq.size else float("nan"))

        # (2) impulse-response denoising of the averaged response.
        M = int(h_freq.size)
        if M >= 4:
            ir = np.fft.ifft(h_freq)
            mag = np.abs(ir)
            keep_span = min(M, int(self.cp_len) + max(2, M // 8))
            tail = mag[keep_span:]
            tail_floor = (float(np.median(tail)) * 3.0) if tail.size else 0.0
            keep = np.zeros(M, dtype=bool)
            keep[:keep_span] = True
            keep |= mag > max(tail_floor, 1e-12)
            h_freq = np.fft.fft(np.where(keep, ir, 0.0 + 0.0j))

        h_tf = np.repeat(h_freq[:, None], self.N, axis=1).astype(np.complex128)
        h_abs = np.abs(h_freq)
        mean_abs = float(np.mean(h_abs)) + 1e-12
        selectivity = float(np.std(h_abs) / mean_abs)
        if return_csi:
            return h_tf, selectivity, noise_var_cell, h_cell_smooth.copy()
        return h_tf, selectivity, noise_var_cell


    # =========================================================
    # Parametric NTN-TDL channel estimation
    # =========================================================
    def _tdl_profile_components_for_estimator(self) -> List[Dict[str, Any]]:
        """Return the deterministic delay/Doppler basis used by tdl_param mode.

        The software TDL channel has known profile delays, RMS delay-spread scaling,
        common Doppler, and Doppler-spread construction.  The receiver estimates
        only the complex basis gains from the dense pilot; it does not sound all
        MN columns of H_TF.  When Doppler spread is enabled, each Rayleigh tap is
        expanded into a small number of sinusoidal Doppler subpaths matching the
        software-channel sum-of-sinusoids grid.
        """
        model = self._tdl_model_for_current_mode() or "tdl_a"
        tmp = _NTNTDLChannel(
            sample_rate=self.sample_rate,
            model=model,
            rms_delay_spread_ns=self.tdl_rms_delay_spread_ns,
            doppler_hz=self.tdl_doppler_hz,
            doppler_spread_hz=self.tdl_doppler_spread_hz,
            snr_db=300.0,
            seed=self.tdl_seed,
            normalize_power=self.tdl_normalize_power,
            num_sinusoids=self.tdl_param_num_sinusoids,
        )
        # The frame has already been CFO-corrected using the repeated preamble.
        # Therefore the common satellite Doppler is treated as removed here;
        # only Doppler spread remains in the compact basis.  This avoids double
        # counting a large common Doppler in the equalizer.
        common_hz = 0.0
        paths: List[Dict[str, Any]] = []
        for comp in list(getattr(tmp, "_components", [])):
            delay_samp = float(comp.get("delay_samp", 0.0))
            kind = str(comp.get("kind", "rayleigh")).lower()
            idx = int(comp.get("idx", len(paths)))
            base_name = f"tap{idx}:{kind}@{delay_samp:.3f}samp"
            if kind == "los":
                paths.append({
                    "name": base_name,
                    "delay_samp": delay_samp,
                    "doppler_hz": float(common_hz),
                    "kind": "los",
                })
            else:
                spread = float(self.tdl_doppler_spread_hz)
                if spread <= 1e-9:
                    paths.append({
                        "name": base_name,
                        "delay_samp": delay_samp,
                        "doppler_hz": float(common_hz),
                        "kind": "rayleigh",
                    })
                else:
                    angles = np.asarray(comp.get("angles"), dtype=np.float64).reshape(-1)
                    phases = np.asarray(comp.get("phases"), dtype=np.float64).reshape(-1)
                    if angles.size == 0:
                        angles = np.linspace(0.0, 2.0 * np.pi, self.tdl_param_num_sinusoids, endpoint=False)
                        phases = np.zeros_like(angles)
                    for q, ang in enumerate(angles[:int(self.tdl_param_num_sinusoids)]):
                        paths.append({
                            "name": f"{base_name}:sin{q}",
                            "delay_samp": delay_samp,
                            "doppler_hz": float(common_hz + spread * np.cos(float(ang))),
                            "kind": "rayleigh_sinusoid",
                            "phase0": float(phases[q]) if q < phases.size else 0.0,
                        })
        if len(paths) > int(self.tdl_param_max_paths):
            paths = paths[:int(self.tdl_param_max_paths)]
        return paths

    def _apply_parametric_path_time(self, samples: np.ndarray, delay_samp: float,
                                    doppler_hz: float, sample_offset: int = 0) -> np.ndarray:
        """Apply one unit-gain fractional-delay/Doppler path to a time block."""
        x = np.asarray(samples, dtype=np.complex128).reshape(-1)
        if x.size == 0:
            return np.zeros(0, dtype=np.complex128)
        hist_len = int(max(8, np.ceil(abs(float(delay_samp))) + 8))
        ext = np.concatenate((np.zeros(hist_len, dtype=np.complex128), x))
        n = np.arange(x.size, dtype=np.int64)
        delayed = _NTNTDLChannel._fractional_delay(ext, hist_len, n, float(delay_samp))
        t = (float(sample_offset) + n.astype(np.float64)) / max(float(self.sample_rate), 1.0)
        return delayed * np.exp(1j * 2.0 * np.pi * float(doppler_hz) * t)

    def _tdl_param_cache_key(self) -> Tuple[Any, ...]:
        return (
            "tdl_param_basis_v33", int(self.M), int(self.N), int(self.cp_len),
            round(float(self.sample_rate), 6), str(self.channel_mode), str(self._tdl_model_for_current_mode()),
            round(float(self.tdl_rms_delay_spread_ns), 6),
            round(float(self.tdl_doppler_hz), 6), round(float(self.tdl_doppler_spread_hz), 6),
            int(self.tdl_seed), bool(self.tdl_normalize_power),
            int(self.tdl_param_num_sinusoids), int(self.tdl_param_max_paths),
        )

    def _build_single_path_htf(self, delay_samp: float, doppler_hz: float,
                               sample_offset: int = 0) -> np.ndarray:
        """Build H_TF for one unit-gain parametric path.

        Column k is obtained by sending a unit TF basis vector at grid cell k,
        applying the fractional-delay/Doppler path in time, and Wigner-transforming
        the result. This is cached per grid / TDL setting.
        """
        K = int(self.full_htf_order)
        H = np.zeros((K, K), dtype=np.complex128)
        for k in range(K):
            x_vec = np.zeros(K, dtype=np.complex128)
            x_vec[k] = 1.0 + 0.0j
            x_tf = x_vec.reshape((self.M, self.N), order="F")
            tx = self._heisenberg(x_tf)
            rx = self._apply_parametric_path_time(tx, delay_samp, doppler_hz, sample_offset=sample_offset)
            H[:, k] = self._wigner(rx).reshape(-1, order="F")
        return H

    def _get_tdl_param_basis(self) -> Dict[str, Any]:
        """Return cached pilot/data basis matrices for the parametric TDL receiver."""
        key = self._tdl_param_cache_key()
        cached = self._tdl_param_basis_cache.get(key)
        if cached is not None:
            return cached
        if self.full_htf_order > int(self.max_full_htf_order):
            raise ValueError(
                f"tdl_param receiver refuses K={self.full_htf_order} > max_full_htf_order={self.max_full_htf_order}; "
                "increase max_full_htf_order or reduce M/N."
            )
        paths = self._tdl_profile_components_for_estimator()
        if not paths:
            raise ValueError("tdl_param receiver has no TDL paths; choose NTN-TDL-A/C/D software mode")
        K = int(self.full_htf_order)
        x_pilot_vec = np.asarray(self._pilot_X_tf, dtype=np.complex128).reshape(-1, order="F")[:K]
        B_pilot_cols = []
        B_data = []
        data_offset = int(self.pilot_frame_len)
        t0 = time.time()
        for path in paths:
            Hp = self._build_single_path_htf(float(path["delay_samp"]), float(path["doppler_hz"]), sample_offset=0)
            Hd = self._build_single_path_htf(float(path["delay_samp"]), float(path["doppler_hz"]), sample_offset=data_offset)
            B_pilot_cols.append(Hp @ x_pilot_vec)
            B_data.append(Hd)
        G = np.column_stack(B_pilot_cols).astype(np.complex128)
        col_norm = np.linalg.norm(G, axis=0)
        safe = np.where(col_norm < 1e-12, 1.0, col_norm)
        G_norm = G / safe[None, :]
        try:
            rank = int(np.linalg.matrix_rank(G_norm, tol=1e-9))
            svals = np.linalg.svd(G_norm, compute_uv=False)
            cond = float(svals[0] / max(svals[-1], 1e-12)) if svals.size else float("nan")
        except Exception:
            rank = 0
            cond = float("nan")
        out = {
            "paths": paths,
            "G": G,
            "G_norm": G_norm,
            "col_norm": safe.astype(np.float64),
            "B_data": B_data,
            "rank": rank,
            "cond": cond,
            "build_sec": float(time.time() - t0),
        }
        if len(self._tdl_param_basis_cache) > 4:
            self._tdl_param_basis_cache.clear()
        self._tdl_param_basis_cache[key] = out
        self._debug("INFO",
                    f"TDL-PARAM basis built: K={K}, paths={len(paths)}, rank={rank}, "
                    f"cond={cond:.2e}, build={out['build_sec']:.2f}s, mode={self.channel_mode}, "
                    f"DS={self.tdl_rms_delay_spread_ns:.1f}ns, fd={self.tdl_doppler_hz:.1f}Hz, "
                    f"spread={self.tdl_doppler_spread_hz:.1f}Hz")
        return out

    def _estimate_htf_tdl_param_from_pilot(self, pilot_samples: np.ndarray) -> Tuple[np.ndarray, float]:
        """Estimate path gains from one dense TF pilot and reconstruct H_TF.

        The pilot model is y_pilot = G g + noise. G is built from a small TDL
        delay/Doppler basis, and only the complex gains g are fitted. The data
        operator H_TF,data is reconstructed as sum_p g_p B_p,data.
        """
        y_tf = self._wigner(pilot_samples)
        y = y_tf.reshape(-1, order="F").astype(np.complex128)
        basis = self._get_tdl_param_basis()
        G_norm = np.asarray(basis["G_norm"], dtype=np.complex128)
        col_norm = np.asarray(basis["col_norm"], dtype=np.float64)
        if G_norm.shape[0] != y.size:
            raise ValueError(f"tdl_param G/y shape mismatch: {G_norm.shape} vs {y.shape}")
        # Tikhonov-loaded LS is noticeably more stable than bare lstsq when
        # the dense pilot basis columns are correlated (e.g. close delays or
        # many Doppler-spread sinusoids).  The load is relative to the average
        # diagonal of G^H G, so tdl_param_ridge is dimensionless.
        gram = G_norm.conj().T @ G_norm
        rhs = G_norm.conj().T @ y
        avg_diag = float(np.trace(gram).real) / max(int(gram.shape[0]), 1)
        load = float(self.tdl_param_ridge) * (avg_diag + 1e-12)
        try:
            g_scaled = np.linalg.solve(gram + load * np.eye(gram.shape[0], dtype=np.complex128), rhs)
            rank_lstsq = int(np.linalg.matrix_rank(G_norm, tol=1e-9))
        except np.linalg.LinAlgError:
            g_scaled, _residuals, rank_lstsq, _svals = np.linalg.lstsq(G_norm, y, rcond=None)
        g = g_scaled / np.where(col_norm < 1e-12, 1.0, col_norm)
        # Optional relative pruning.  This suppresses tiny noisy basis gains
        # without requiring knowledge of the true number of active paths.
        g_abs = np.abs(g)
        if g_abs.size and np.isfinite(g_abs.max()) and g_abs.max() > 0:
            floor = g_abs.max() * 10.0 ** (float(self.tdl_param_prune_db) / 20.0)
            g = np.where(g_abs >= floor, g, 0.0 + 0.0j)
        y_hat = np.asarray(basis["G"], dtype=np.complex128) @ g
        nmse = float(np.linalg.norm(y - y_hat) ** 2 / (np.linalg.norm(y) ** 2 + 1e-12))
        B_data = basis["B_data"]
        K = int(self.full_htf_order)
        Htf = np.zeros((K, K), dtype=np.complex128)
        for gp, Bp in zip(g, B_data):
            Htf += complex(gp) * np.asarray(Bp, dtype=np.complex128)
        total = float(np.linalg.norm(Htf, "fro") ** 2) + 1e-12
        diag = np.diag(np.diag(Htf))
        offdiag_ratio = float(np.linalg.norm(Htf - diag, "fro") ** 2 / total)
        self._last_tdl_param_gains = np.asarray(g, dtype=np.complex128).copy()
        self._last_tdl_param_paths = list(basis.get("paths", []))
        self._last_tdl_param_fit_nmse = float(nmse)
        self.last_tdl_param_path_count = int(len(B_data))
        self.last_tdl_param_rank = int(basis.get("rank", int(rank_lstsq)))
        self.last_tdl_param_cond = float(basis.get("cond", float("nan")))
        gain_abs = np.abs(g)
        self._debug("INFO",
                    f"TDL-PARAM estimate: paths={len(g)}, rank={self.last_tdl_param_rank}, "
                    f"Gcond={self.last_tdl_param_cond:.2e}, pilot_NMSE={nmse:.3e}, "
                    f"ridge={self.tdl_param_ridge:.1e}, prune={self.tdl_param_prune_db:.1f}dB, "
                    f"Hoffdiag={offdiag_ratio:.3e}, |g|mean={float(np.mean(gain_abs)):.3e}, "
                    f"|g|max={float(np.max(gain_abs)):.3e}")
        return Htf.astype(np.complex128), offdiag_ratio

    def _estimate_noise_var_from_guard(self, frame_samples: np.ndarray) -> float:
        """Estimate noise variance per time sample from the post-frame guard."""
        if frame_samples.size <= self._off_end:
            return float("nan")
        guard = frame_samples[self._off_end: self._off_end + self.post_guard_len]
        if guard.size == 0:
            return float("nan")
        return float(np.mean(np.abs(guard) ** 2))

    def _pre_equalized_cross_observation(
        self, y_tf_data: np.ndarray, phi: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Return the cross-domain received vector before channel equalization.

        For full-H_TF/TDL-param receivers this is y = Phi * vec(Y_TF), i.e.
        the left side of the paper cross-domain model y = Hx+n.  For diag-TF
        engineering mode it falls back to FDIT(Y_TF).  This diagnostic is not
        expected to form a tight constellation under multipath/Doppler; it is
        shown so users can see whether the equalizer actually improves the cloud.
        """
        y_tf = np.asarray(y_tf_data, dtype=np.complex128)
        if y_tf.size == 0:
            return np.zeros(0, dtype=np.complex128)
        try:
            if self.use_full_htf or self.use_tdl_param_htf:
                K = int(self.full_htf_order)
                y_tf_vec = y_tf.reshape(-1, order="F")[:K]
                Phi = phi if phi is not None else (
                    self._cached_Phi if (self._cached_Phi is not None and self.use_full_htf)
                    else self._fdidm_rx_matrix()
                )
                return (Phi @ y_tf_vec).reshape(-1, order="F")
            return self._fdit(y_tf).reshape(-1, order="F")
        except Exception:
            return y_tf.reshape(-1, order="F")

    # =========================================================
    # Cross-domain equalization
    # =========================================================
    def _equalize_data_diag(self, y_tf_data: np.ndarray, h_tf_diag: np.ndarray,
                            noise_var: float) -> Tuple[np.ndarray, float, str]:
        """Fast engineering mode: diagonal TF equalization.

        This is valid for near-flat cabled/short-range tests.  It is not the
        general paper Eq. (29) receiver under fractional delay/Doppler.
        """
        H = np.asarray(h_tf_diag, dtype=np.complex128)
        Y = np.asarray(y_tf_data, dtype=np.complex128)
        warning = "diag_tf_equalizer_not_general_paper_H;source=diag_tf"
        h_abs = np.abs(H)
        if self.equalizer == "ZF":
            # Relative magnitude floor: on a deep frequency-selective fade a tiny
            # |H| would otherwise produce a huge 1/H and blow up the constellation
            # (a source of the downstream overflow).  Floor |H| at a small fraction
            # of the median response while preserving its phase.
            med = float(np.median(h_abs[h_abs > 0.0])) if np.any(h_abs > 0.0) else 0.0
            floor = max(med * 1e-3, 1e-10)
            small = h_abs < floor
            safe_H = H.copy()
            if np.any(small):
                phase = np.exp(1j * np.angle(H[small]))
                phase = np.where(np.abs(H[small]) < 1e-15, 1.0 + 0j, phase)
                safe_H[small] = floor * phase
                warning += ";zf_floor_applied"
            Z = Y / safe_H
        else:  # MMSE
            # A zero/invalid guard estimate must not collapse MMSE into ZF.
            # Use a small relative floor tied to the measured channel power;
            # this remains scale invariant for attenuated RF captures.
            h_power = float(np.median(h_abs[h_abs > 1e-12]) ** 2) if np.any(h_abs > 1e-12) else 1.0
            nv_raw = float(noise_var) if np.isfinite(noise_var) and noise_var > 0.0 else 0.0
            nv_floor = max(1e-12, 1e-6 * h_power)
            nv = max(nv_raw, nv_floor)
            if nv_raw < nv_floor:
                warning += ";mmse_noise_floor"
            W = np.conj(H) / (np.abs(H) ** 2 + nv)
            Z = Y * W
        x_hat = self._fdit(Z)
        # Sanitize: a bad/garbage frame must never propagate nan/inf or absurd
        # magnitudes into the abs()/**2 EVM and metric math.  Good frames are
        # untouched (their magnitudes are O(1)).
        x_hat = np.nan_to_num(x_hat, nan=0.0, posinf=0.0, neginf=0.0)
        mag = np.abs(x_hat)
        too_big = mag > 1e3
        if np.any(too_big):
            x_hat[too_big] = (x_hat[too_big] / mag[too_big]) * 1e3
        nz = h_abs > 1e-10
        cond_val = float(h_abs[nz].max() / max(h_abs[nz].min(), 1e-12)) if nz.any() else float("inf")
        return x_hat, cond_val, warning

    def _equalize_data_full_htf(self, y_tf_data: np.ndarray, h_tf: np.ndarray,
                                noise_var: float, *,
                                candidate_cache: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, float, str]:
        """Paper-strict receiver using H = Phi H_TF Phi^H (Eq. 29).

        Data path:
            x_TF = A x, A = Gamma_N(-beta) kron Gamma_M(alpha)
            y     = Phi y_TF, Phi = A^H
            H     = Phi H_TF A
        Then apply the paper's ZF/MMSE linear decoder to y = Hx+n.

        The solve is implemented in the SVD domain.  This avoids normal-equation
        squaring of the condition number and makes a marginal RF estimate
        observable instead of allowing it to explode the constellation.
        """
        K = int(self.full_htf_order)
        y_tf_vec = np.asarray(y_tf_data, dtype=np.complex128).reshape(-1, order="F")[:K]
        Htf = np.asarray(h_tf, dtype=np.complex128)
        if Htf.shape != (K, K):
            raise ValueError(f"H_TF shape mismatch: {Htf.shape} != {(K, K)}")

        use_cached_cross = candidate_cache is not None or (
            self._cached_htf_full is not None and
            Htf is self._cached_htf_full and
            self._cached_H_cross is not None and
            self._cached_Hh_cross is not None and
            self._cached_HhH_cross is not None and
            self._cached_Phi is not None
        )
        if use_cached_cross:
            products = candidate_cache if candidate_cache is not None else {
                "H": self._cached_H_cross, "Hh": self._cached_Hh_cross,
                "HhH": self._cached_HhH_cross, "Phi": self._cached_Phi,
                "cond": self._cached_H_cond_proxy,
            }
            H = products["H"]
            Phi = products["Phi"]
            cond_val = products["cond"]
        else:
            A = self._fdidm_tx_matrix()
            Phi = self._fdidm_rx_matrix()
            H = Phi @ Htf @ A
            cond_val = float("nan")

        warning_parts = ["source=tdl_param" if self.use_tdl_param_htf else "source=full_htf"]
        H = np.asarray(H, dtype=np.complex128)
        y = np.asarray(Phi, dtype=np.complex128) @ y_tf_vec
        if H.shape != (K, K) or y.shape != (K,) or not np.all(np.isfinite(H)) or not np.all(np.isfinite(y)):
            warning_parts.append("nonfinite_input")
            x = np.zeros(K, dtype=np.complex128)
            cond_val = float("inf")
        else:
            try:
                U, s, Vh = np.linalg.svd(H, full_matrices=False)
            except np.linalg.LinAlgError:
                U = np.zeros((K, K), dtype=np.complex128)
                s = np.zeros(K, dtype=np.float64)
                Vh = np.zeros((K, K), dtype=np.complex128)
                warning_parts.append("svd_failed")
            if s.size:
                s = np.asarray(s, dtype=np.float64)
                s_max = float(np.max(s))
                s_positive = s[s > max(s_max * 1e-15, 1e-15)] if s_max > 0.0 else np.zeros(0)
                s_min = float(np.min(s_positive)) if s_positive.size else 0.0
                cond_val = float(s_max / s_min) if s_min > 0.0 else float("inf")
                rcond = float(np.clip(getattr(self, "adaptive_alpha_beta_rcond", 1e-6), 1e-8, 1e-2))
                sv_floor = max(s_max * rcond, s_max * 1e-12, 1e-12)
                active = s >= sv_floor
                if not np.all(active):
                    warning_parts.append("svd_truncated")
                nv = max(float(noise_var) if np.isfinite(noise_var) else 0.0, 1e-12)
                if self.equalizer == "ZF":
                    gain = np.where(active, 1.0 / np.maximum(s, sv_floor), 0.0)
                else:
                    # SVD-MMSE is equivalent to (H^H H + nv I)^-1 H^H,
                    # without forming a squared-condition normal equation.
                    load = nv
                    if not np.isfinite(load) or load <= 0.0:
                        load = max(s_max * s_max * 1e-8, 1e-12)
                        warning_parts.append("mmse_loaded")
                    gain = np.where(active, s / (s * s + load), 0.0)
                    if np.any(~active) or cond_val > 1.0 / rcond:
                        warning_parts.append("mmse_loaded")
                x = Vh.conj().T @ (gain * (U.conj().T @ y))
            else:
                x = np.zeros(K, dtype=np.complex128)
                warning_parts.append("svd_empty")
        warning = ";".join(dict.fromkeys(warning_parts))
        # An ill-conditioned full-H_TF solve can amplify noise into very large
        # values; keep them finite and bounded so the downstream EVM/abs/**2 math
        # cannot overflow.  Well-conditioned (good) frames stay O(1) and untouched.
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        xm = np.abs(x)
        big = xm > 1e3
        if np.any(big):
            x[big] = (x[big] / xm[big]) * 1e3
            warning = (warning + ";" if warning else "") + "x_clipped"
        return x.reshape((self.M, self.N), order="F"), float(cond_val), warning

    # =========================================================
    # Modem / payload recovery / EVM
    # =========================================================
    @staticmethod
    def _get_bits_per_symbol(mod_order: str) -> int:
        mod = str(mod_order).upper()
        if mod == "QPSK":  return 2
        if mod == "16QAM": return 4
        if mod == "64QAM": return 6
        raise ValueError(f"Unsupported modulation: {mod_order}")

    def _max_data_bits_capacity(self) -> int:
        return int(self.M * self.N * self.bits_per_symbol)

    def _frame_to_bits(self, frame: bytes) -> np.ndarray:
        arr = np.frombuffer(frame, dtype=np.uint8)
        bits = ((arr[:, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.int8)
        return bits.reshape(-1)

    def _bits_to_bytes(self, bits: np.ndarray) -> bytes:
        bits = np.asarray(bits, dtype=np.int8).reshape(-1)
        usable = (bits.size // 8) * 8
        if usable <= 0:
            return b""
        bits = bits[:usable].astype(np.uint8).reshape(-1, 8)
        vals = np.sum(bits << np.arange(8, dtype=np.uint8), axis=1).astype(np.uint8)
        return vals.tobytes()

    def _qam_modulate(self, bits: np.ndarray, mod_order: str) -> np.ndarray:
        mod = str(mod_order).upper()
        bits = np.asarray(bits, dtype=np.int8).reshape(-1)
        bps = self._get_bits_per_symbol(mod)
        if bits.size % bps != 0:
            bits = np.concatenate([bits, np.zeros(bps - bits.size % bps, dtype=np.int8)])
        if mod == "QPSK":
            b = bits.reshape(-1, 2)
            out = np.empty(b.shape[0], dtype=np.complex128)
            mask00 = (b[:, 0] == 0) & (b[:, 1] == 0)
            mask01 = (b[:, 0] == 0) & (b[:, 1] == 1)
            mask11 = (b[:, 0] == 1) & (b[:, 1] == 1)
            mask10 = (b[:, 0] == 1) & (b[:, 1] == 0)
            out[mask00] = 1 + 1j
            out[mask01] = -1 + 1j
            out[mask11] = -1 - 1j
            out[mask10] = 1 - 1j
            return out / np.sqrt(2.0)
        if mod == "16QAM":
            b = bits.reshape(-1, 4)
            lookup = np.array([3.0, 1.0, -3.0, -1.0], dtype=np.float64)
            i_idx = (b[:, 0].astype(np.int64) << 1) | b[:, 1].astype(np.int64)
            q_idx = (b[:, 2].astype(np.int64) << 1) | b[:, 3].astype(np.int64)
            return ((lookup[i_idx] + 1j * lookup[q_idx]) / np.sqrt(10.0)).astype(np.complex128)
        # 64QAM
        b = bits.reshape(-1, 6)
        table = {
            (0, 0, 0): 7, (0, 0, 1): 5, (0, 1, 1): 3, (0, 1, 0): 1,
            (1, 1, 0): -1, (1, 1, 1): -3, (1, 0, 1): -5, (1, 0, 0): -7,
        }
        i = np.array([table[tuple(row[:3].tolist())] for row in b], dtype=np.float64)
        q = np.array([table[tuple(row[3:].tolist())] for row in b], dtype=np.float64)
        return ((i + 1j * q) / np.sqrt(42.0)).astype(np.complex128)

    def _qam_demodulate(self, syms: np.ndarray, mod_order: str) -> np.ndarray:
        mod = str(mod_order).upper()
        syms = np.asarray(syms, dtype=np.complex128).reshape(-1)
        if mod == "QPSK":
            bits = np.zeros((len(syms), 2), dtype=np.int8)
            bits[:, 0] = (np.imag(syms) < 0).astype(np.int8)
            bits[:, 1] = (np.real(syms) < 0).astype(np.int8)
            return bits.reshape(-1)
        if mod == "16QAM":
            x = np.real(syms) * np.sqrt(10.0)
            y = np.imag(syms) * np.sqrt(10.0)
            bits = np.zeros((len(syms), 4), dtype=np.int8)
            bits[:, 0] = (x < 0).astype(np.int8)
            bits[:, 1] = (np.abs(x) < 2).astype(np.int8)
            bits[:, 2] = (y < 0).astype(np.int8)
            bits[:, 3] = (np.abs(y) < 2).astype(np.int8)
            return bits.reshape(-1)
        # 64QAM
        x = np.real(syms) * np.sqrt(42.0)
        y = np.imag(syms) * np.sqrt(42.0)

        def slicer(v: float):
            if v >= 6: return (0, 0, 0)
            if v >= 4: return (0, 0, 1)
            if v >= 2: return (0, 1, 1)
            if v >= 0: return (0, 1, 0)
            if v >= -2: return (1, 1, 0)
            if v >= -4: return (1, 1, 1)
            if v >= -6: return (1, 0, 1)
            return (1, 0, 0)

        out = np.zeros((len(syms), 6), dtype=np.int8)
        for k, (iv, qv) in enumerate(zip(x, y)):
            out[k, 0], out[k, 1], out[k, 2] = slicer(float(iv))
            out[k, 3], out[k, 4], out[k, 5] = slicer(float(qv))
        return out.reshape(-1)

    def _ideal_constellation_points(self) -> np.ndarray:
        mod = self.mod_order
        if mod == "QPSK":
            return np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=np.complex128) / np.sqrt(2.0)
        if mod == "16QAM":
            levels = np.array([-3, -1, 1, 3], dtype=np.float64)
            return np.array([i + 1j * q for i in levels for q in levels], dtype=np.complex128) / np.sqrt(10.0)
        levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float64)
        return np.array([i + 1j * q for i in levels for q in levels], dtype=np.complex128) / np.sqrt(42.0)

    def _estimate_evm_percent(self, syms: np.ndarray) -> float:
        syms = np.asarray(syms, dtype=np.complex128).reshape(-1)
        valid = np.isfinite(np.real(syms)) & np.isfinite(np.imag(syms))
        syms = syms[valid]
        if syms.size == 0:
            return float("nan")
        refs = self._ideal_constellation_points()
        idx = np.argmin(np.abs(syms[:, None] - refs[None, :]), axis=1)
        decisions = refs[idx]
        denom = np.vdot(decisions, decisions)
        if abs(denom) > 1e-12:
            gain = np.vdot(decisions, syms) / denom
            if np.isfinite(gain.real) and np.isfinite(gain.imag) and abs(gain) > 1e-8:
                syms = syms / gain
        idx = np.argmin(np.abs(syms[:, None] - refs[None, :]), axis=1)
        decisions = refs[idx]
        ref_power = float(np.mean(np.abs(decisions) ** 2)) + 1e-12
        return float(100.0 * np.sqrt(float(np.mean(np.abs(syms - decisions) ** 2)) / ref_power))

    def _update_evm_history(self, evm_inst: float):
        self.last_evm_instant_percent = float(evm_inst) if np.isfinite(evm_inst) else float("nan")
        if np.isfinite(evm_inst):
            self._evm_history.append(float(evm_inst))
            vals = np.asarray(self._evm_history, dtype=np.float64)
            self.last_evm_average_percent = float(np.sqrt(np.mean(vals ** 2))) if vals.size else float("nan")

    def _verification_ber(self, bits_all: np.ndarray) -> float:
        bits_all = np.asarray(bits_all, dtype=np.int8).reshape(-1)
        refs = getattr(self, "_tx_bits_frames", None) or [self._tx_bits_frame]
        vals = []
        for ref in refs:
            ref = np.asarray(ref, dtype=np.int8).reshape(-1)
            L = int(min(bits_all.size, ref.size))
            if L > 0:
                vals.append(float(np.mean(bits_all[:L] != ref[:L])))
        return min(vals) if vals else 1.0

    def _recover_payload_from_symbols(self, rx_syms: np.ndarray):
        """Demodulate, parse APP frame, compute diagnostics.

        Uses two stabilizers for real hardware tests:
        1) common gain/phase is estimated from the known application frame
           prefix rather than only the 4-byte magic, which reduces phase jitter;
        2) QPSK tries the four residual 90-degree rotations and chooses the
           candidate that passes CRC or has the lowest verification BER.
        """
        rx_syms = np.asarray(rx_syms, dtype=np.complex128).reshape(-1)
        need_syms = self.M * self.N
        if rx_syms.size < need_syms:
            return 1.0, b"", b"", "", 0, False, rx_syms.astype(np.complex64), float("nan")
        rx_syms = rx_syms[:need_syms]

        residual_gain = self._estimate_residual_data_gain(rx_syms)
        if not (np.isfinite(residual_gain.real) and np.isfinite(residual_gain.imag)) or abs(residual_gain) < 1e-8:
            residual_gain = 1.0 + 0.0j
        base_syms = rx_syms / residual_gain
        self.last_residual_gain_abs = float(abs(residual_gain))
        self.last_residual_phase_deg = float(np.angle(residual_gain) * 180.0 / np.pi)

        total_bits = self._max_data_bits_capacity()
        frame_bits_len = int(self._tx_frame_bits.size)
        coded_bits_len = int(getattr(self, "_tx_coded_bits_len", 0) or frame_bits_len)
        rotations = [1.0 + 0.0j]
        if self.mod_order == "QPSK":
            rotations = [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j]

        best = None
        for rot in rotations:
            syms = base_syms * rot
            bits_all = self._qam_demodulate(syms, self.mod_order)[:total_bits]
            raw_ber = self._verification_ber(bits_all)
            coded_rx = bits_all[:coded_bits_len]
            if coded_rx.size < coded_bits_len:
                coded_rx = np.concatenate([coded_rx, np.zeros(coded_bits_len - coded_rx.size, dtype=np.int8)])
            decoded_bits = self._decode_phy_bits(coded_rx, decoded_len=frame_bits_len)
            if frame_bits_len > 0:
                info_ber = float(np.mean(decoded_bits[:frame_bits_len] != self._tx_frame_bits[:frame_bits_len]))
            else:
                info_ber = float(raw_ber)
            frame_bytes = self._bits_to_bytes(decoded_bits[:frame_bits_len])
            ok, payload = self._parse_app_frame_exact(frame_bytes)
            text = payload.decode("utf-8", errors="replace") if ok else ""
            match = int(sum(int(a == b) for a, b in zip(payload, self._tx_payload))) if ok else 0
            evm = self._estimate_evm_percent(syms)
            score = (1200.0 * float(ok)
                     + 140.0 * (1.0 - min(info_ber, 1.0))
                     + 40.0 * (1.0 - min(raw_ber, 1.0))
                     - 0.2 * (evm if np.isfinite(evm) else 100.0))
            cand = (score, info_ber, raw_ber, frame_bytes, payload, text, match, bool(ok), syms.astype(np.complex64), evm)
            if best is None or cand[0] > best[0]:
                best = cand
            if ok:
                break
        _, ber, raw_ber, frame_bytes, payload, text, match, decode_ok, syms_best, evm = best
        self._last_fec_bit_ber = float(ber)
        self._last_raw_bit_ber = float(raw_ber)
        try:
            known = measure_known_symbols(
                syms_best, self._known_preamble_ref_syms(), self._ideal_constellation_points()
            )
            self._last_known_symbol_metrics = known
            self._last_measured_ser = float(known.ser)
        except Exception:
            self._last_known_symbol_metrics = KnownSymbolMetrics()
            self._last_measured_ser = float("nan")
        return float(ber), frame_bytes, payload, text, int(match), bool(decode_ok), syms_best, float(evm)

    def _known_preamble_ref_syms(self) -> np.ndarray:
        # Use all known application-frame bits before random filler.  This is a
        # hardware demonstration link where the transmitted text is known; using
        # the whole application frame makes the residual scalar estimate much
        # less noisy than using only the 4-byte magic.
        bps = max(self.bits_per_symbol, 1)
        # Use the coded physical bits actually mapped into the data grid.  In
        # The APP frame may be convolutionally encoded/interleaved before
        # modulation, so using the uncoded APP bits here would estimate a wrong
        # residual scalar and rotate/scatter the constellation.
        bits = np.asarray(getattr(self, "_tx_coded_frame_bits", self._tx_frame_bits), dtype=np.int8).reshape(-1)
        usable = (bits.size // bps) * bps
        if usable <= 0:
            return np.zeros(0, dtype=np.complex128)
        return self._qam_modulate(bits[:usable], self.mod_order).astype(np.complex128)

    def _estimate_residual_data_gain(self, rx_syms: np.ndarray) -> complex:
        rx = np.asarray(rx_syms, dtype=np.complex128).reshape(-1)
        ref = self._known_preamble_ref_syms()
        L = int(min(rx.size, ref.size))
        if L <= 0:
            return 1.0 + 0.0j
        denom = np.vdot(ref[:L], ref[:L])
        if abs(denom) < 1e-12:
            return 1.0 + 0.0j
        gain = np.vdot(ref[:L], rx[:L]) / denom
        if not (np.isfinite(gain.real) and np.isfinite(gain.imag)) or abs(gain) < 1e-8:
            return 1.0 + 0.0j
        return gain

    # =========================================================
    # Channel path configuration
    # =========================================================
    def _normalize_channel_mode(self, mode: str) -> str:
        """Normalize channel path mode.

        Supported hardware-facing values:
            rf          : USRP TX -> real RF/channel -> USRP RX
            rf_tdl_a/c/d: real RF first, then software NTN-TDL before decoding
            tdl_a/c/d_rf: software NTN-TDL pre-rendered into TX, then real RF

        Legacy baseband-only TDL names are mapped to RF->TDL so old saved UI settings
        still run through the USRP instead of silently using a baseband loopback.
        """
        raw = str(mode or "rf").strip().lower()
        m = (raw.replace("-", "_").replace(" ", "_")
                .replace("+", "_").replace("/", "_"))
        if m in ("rf", "usrp", "hardware", "hw", "off", "none", "no", "false", "0"):
            return "rf"
        legacy_baseband = {
            "tdl_a": "rf_tdl_a", "tdla": "rf_tdl_a", "ntn_tdl_a": "rf_tdl_a", "a": "rf_tdl_a",
            "tdl_c": "rf_tdl_c", "tdlc": "rf_tdl_c", "ntn_tdl_c": "rf_tdl_c", "c": "rf_tdl_c",
            "tdl_d": "rf_tdl_d", "tdld": "rf_tdl_d", "ntn_tdl_d": "rf_tdl_d", "d": "rf_tdl_d",
        }
        if m in legacy_baseband:
            mapped = legacy_baseband[m]
            self._channel_mode_note = (
                f"legacy baseband-only channel_mode={raw!r} mapped to {mapped!r}; "
                "baseband-only loopback is disabled; every run traverses the USRP RF path."
            )
            return mapped
        if m in ("rf_tdl_a", "rf_tdla", "hybrid_tdl_a", "hybrid_tdla", "usrp_tdl_a", "usrp_tdla"):
            return "rf_tdl_a"
        if m in ("rf_tdl_c", "rf_tdlc", "hybrid_tdl_c", "hybrid_tdlc", "usrp_tdl_c", "usrp_tdlc"):
            return "rf_tdl_c"
        if m in ("rf_tdl_d", "rf_tdld", "hybrid_tdl_d", "hybrid_tdld", "usrp_tdl_d", "usrp_tdld"):
            return "rf_tdl_d"
        if m in ("tdl_a_rf", "tdla_rf", "tdl_a_plus_rf", "tdl_a_and_rf"):
            return "tdl_a_rf"
        if m in ("tdl_c_rf", "tdlc_rf", "tdl_c_plus_rf", "tdl_c_and_rf"):
            return "tdl_c_rf"
        if m in ("tdl_d_rf", "tdld_rf", "tdl_d_plus_rf", "tdl_d_and_rf"):
            return "tdl_d_rf"
        raise ValueError("channel_mode must be one of: rf, rf_tdl_a/c/d, tdl_a/c/d_rf")

    def _tdl_model_for_current_mode(self) -> Optional[str]:
        mode = str(getattr(self, "channel_mode", "rf")).lower()
        if mode.startswith("rf_tdl_"):
            return mode[3:]
        if mode.endswith("_rf") and mode[:-3] in _NTNTDLChannel.TDL_PROFILES:
            return mode[:-3]
        return None

    def _rf_path_enabled(self) -> bool:
        mode = str(getattr(self, "channel_mode", "rf")).lower()
        return mode == "rf" or mode.startswith("rf_tdl_") or (mode.endswith("_rf") and mode[:-3] in _NTNTDLChannel.TDL_PROFILES)

    def _software_channel_enabled(self) -> bool:
        return self._tdl_model_for_current_mode() is not None

    def _tdl_before_rf_enabled(self) -> bool:
        mode = str(getattr(self, "channel_mode", "rf")).lower()
        return mode.endswith("_rf") and mode[:-3] in _NTNTDLChannel.TDL_PROFILES

    def _tdl_after_rf_enabled(self) -> bool:
        return str(getattr(self, "channel_mode", "rf")).lower().startswith("rf_tdl_")

    def _software_known_cfo_for_current_mode(self) -> Optional[float]:
        # Every supported v33 mode includes real RF hardware, so CFO must be
        # measured from the received preamble rather than assumed from a model.
        return None

    def _guard_estimator_for_software_tdl(self) -> bool:
        """Backward-compatible alias for estimator resolution."""
        return self._resolve_effective_channel_estimator()

    def _make_tdl_channel_block(self):
        """Create a GNU Radio Python sync_block wrapping _NTNTDLChannel."""
        from .gr_flow import make_tdl_channel_block

        channel = _NTNTDLChannel(
            sample_rate=self.sample_rate,
            model=self._tdl_model_for_current_mode(),
            rms_delay_spread_ns=self.tdl_rms_delay_spread_ns,
            doppler_hz=self.tdl_doppler_hz,
            doppler_spread_hz=self.tdl_doppler_spread_hz,
            snr_db=self.tdl_snr_db,
            seed=self.tdl_seed,
            normalize_power=self.tdl_normalize_power,
            num_sinusoids=self.tdl_param_num_sinusoids,
        )
        return make_tdl_channel_block(channel)

    def reset_full_htf_cache(self):
        """Public API used by the UI: clear CSI and cached parametric TDL bases."""
        self._clear_channel_cache()
        self._invalidate_alpha_beta_adaptation(reason="csi_cache_reset", cooldown=False)
        try:
            self._tdl_param_basis_cache.clear()
        except Exception:
            pass
        self._debug("INFO", "CSI cache cleared; full-H will re-identify, TDL-param will rebuild basis/estimate on next frame")

    # =========================================================
    # GNU Radio / UHD lifecycle
    # =========================================================
    def _build_device_args(self) -> str:
        if self.device_type == "USRP B210":
            base = "type=b200,master_clock_rate=52e6"
        elif self.device_type == "USRP N210":
            base = "type=n200"
        elif self.device_type == "USRP X310":
            base = "type=x300"
        else:
            raise ValueError(f"Unsupported device_type: {self.device_type}")
        if self.serial:
            return f"serial={self.serial},{base}"
        return base

    def _rx_stream_args(self) -> str:
        # Larger UHD host buffers reduce occasional B210 RX overflow on Windows.
        return f"recv_frame_size=8192,num_recv_frames={int(self.usrp_buffer_frames)}"

    def _tx_stream_args(self) -> str:
        return f"send_frame_size=8192,num_send_frames={int(self.usrp_buffer_frames)}"

    def _import_runtime(self):
        try:
            from gnuradio import blocks, gr, uhd
            self._blocks = blocks
            self._gr = gr
            self._uhd = uhd
            self._runtime_available = True
            self._runtime_import_error = ""
        except Exception as e:
            # Keep the algorithm/configuration backend usable on machines that
            # do not have GNU Radio/UHD (CI, documentation builds, and offline
            # waveform fixtures).  The live RF entry points still reject use
            # with the original import detail via ``_runtime_unavailable_message``.
            self._runtime_available = False
            self._runtime_import_error = f"{type(e).__name__}: {e}"
            self._blocks = None
            self._gr = None
            self._uhd = None

    def _runtime_unavailable_message(self) -> str:
        detail = str(getattr(self, "_runtime_import_error", "")).strip()
        message = "GNU Radio/UHD runtime is unavailable; FDIDM is in offline mode. " \
                  "Install gnuradio and gnuradio-uhd before starting the RF flowgraph."
        return f"{message} ({detail})" if detail else message

    def _make_rx_ring_sink(self):
        """Fallback bounded RX sink for old GNU Radio builds.

        This Python sync_block is only used if blocks.probe_signal_vc is not
        available.  The preferred v20 path below is entirely C++ in the live
        scheduler and therefore much less likely to overflow the B210 RX.
        """
        from .gr_flow import make_rx_ring_sink

        return make_rx_ring_sink(self._rx_buffer)

    def _select_rx_probe_len(self) -> int:
        """Choose a contiguous RX window large enough for frame processing.

        RX probe length is rounded to a power of two. GNU Radio
        vector items are sizeof(gr_complex) * vector_len bytes; non-aligned
        sizes such as 499680 bytes trigger Windows double-mapped buffer warnings.
        Power-of-two lengths are also FFT/UI friendly and avoid the warning.
        """
        base = max(3 * (int(self.frame_len) + int(self.inter_frame_guard_len)), 8192)
        base = max(int(self.frame_len) + int(self.inter_frame_guard_len), int(base))
        # Next power of two, clamped.  Minimum 8192 keeps item bytes aligned to
        # 65536-byte allocation granularity because complex64 is 8 bytes.
        n = 1 << int(np.ceil(np.log2(max(8192, base))))
        n = min(int(n), int(self._buffer_keep))
        n = min(int(n), 524288)
        n = max(8192, int(n))
        # Final safety: multiple of 8192 complex samples -> 65536 bytes.
        if n % 8192 != 0:
            n = int(np.ceil(n / 8192.0) * 8192)
        return int(n)

    def _build_rx_probe_chain(self):
        """Return (vectorizer, sink, probe, mode) for RX capture.

        Preferred mode:
            usrp_source -> stream_to_vector -> probe_signal_vc

        Both blocks are GNU Radio C++ blocks.  The USRP source is therefore
        drained by the scheduler without Python being called for every RX
        chunk.  The monitor thread only polls the latest vector at UI rate.
        """
        gr = self._gr
        blocks = self._blocks
        self._rx_probe_len = self._select_rx_probe_len()
        if hasattr(blocks, "probe_signal_vc") and hasattr(blocks, "stream_to_vector"):
            try:
                rx_s2v = blocks.stream_to_vector(gr.sizeof_gr_complex, self._rx_probe_len)
                rx_probe = blocks.probe_signal_vc(self._rx_probe_len)
                self._rx_probe_mode = "probe_signal_vc"
                return rx_s2v, rx_probe, rx_probe, self._rx_probe_mode
            except Exception as e:
                self._debug("WARN",
                            f"probe_signal_vc path unavailable; using Python ring fallback: {type(e).__name__}: {e}")
        rx_sink = self._make_rx_ring_sink()
        self._rx_probe_mode = "python_ring_fallback"
        return None, rx_sink, None, self._rx_probe_mode

    def _build_top_block(self):
        gr = self._gr
        blocks = self._blocks
        uhd = self._uhd

        if not bool(getattr(self, "_runtime_available", False)) or gr is None or blocks is None or uhd is None:
            self._needs_top_block_rebuild = True
            raise RuntimeError(self._runtime_unavailable_message())

        stopped_graphs = []
        for graph_attr, graph in (
            ("tx", getattr(self, "_tb_tx", None)),
            ("rx", getattr(self, "_tb_rx", None)),
            ("legacy", getattr(self, "_tb", None)),
        ):
            if graph is None or any(graph is stopped for stopped in stopped_graphs):
                continue
            stopped_graphs.append(graph)
            try:
                graph.stop()
                graph.wait()
                self._debug("INFO", f"old {graph_attr} top_block stopped during rebuild")
            except Exception as e:
                self._debug("WARN", f"old {graph_attr} top_block.stop during rebuild: {type(e).__name__}: {e}")
        for attr in ("_tb", "_tb_tx", "_tb_rx", "_vector_source", "_usrp_source", "_usrp_sink",
                     "_tx_sink_vec", "_rx_sink_vec", "_rx_probe", "_rx_stream_to_vector",
                     "_tdl_channel_block", "_throttle_block", "_tx_gain_block"):
            if hasattr(self, attr):
                try:
                    setattr(self, attr, None)
                except Exception:
                    pass
        import gc
        gc.collect()

        uses_rf = self._rf_path_enabled()
        uses_tdl = self._software_channel_enabled()
        tdl_model = self._tdl_model_for_current_mode()
        if not uses_rf:
            raise RuntimeError(f"channel_mode={self.channel_mode!r} does not traverse the USRP RF path; baseband-only loopback is disabled")
        time.sleep(0.25)

        if uses_tdl and self._tdl_before_rf_enabled():
            mode_text = f"software {tdl_model} pre-rendered -> USRP RF"
        elif uses_tdl:
            mode_text = f"USRP RF -> software {tdl_model}"
        else:
            mode_text = "USRP RF"
        self._debug("INFO",
                    f"building new top_block ({mode_text}): {self._waveform_fingerprint()}, "
                    f"alpha={self.alpha:.3f}, beta={self.beta:.3f}, mod={self.mod_order}, "
                    f"coding={self._coding_summary()}, UHDbuf={self.usrp_buffer_frames}")

        class _TopBlock(gr.top_block):
            pass

        tb = _TopBlock("FDIDM Hardware TX", catch_exceptions=True)
        # TX and RX live in separate schedules on purpose.  Replacing the TX
        # waveform used to stop the whole graph, which stopped the UHD RX
        # source as well; the streamer kept receiving and UHD reported
        # recurring "overflows occurred" for every alpha/beta swap.  With two
        # graphs a live TX swap never interrupts the receive drain.
        tb_rx = _TopBlock("FDIDM Hardware RX", catch_exceptions=True)
        vector_source = blocks.vector_source_c(self._tx_waveform.tolist(), True, 1, [])
        tx_gain_block = blocks.multiply_const_cc(1.0)
        tx_sink_vec = None
        rx_stream_to_vector, rx_sink_vec, rx_probe, rx_probe_mode = self._build_rx_probe_chain()

        usrp_source = None
        usrp_sink = None
        throttle_block = None
        live_tdl_needed = uses_tdl and not self._tdl_before_rf_enabled()
        tdl_channel_block = self._make_tdl_channel_block() if live_tdl_needed else None

        tx_min_buf = int(max(32768, min(max(self._tx_waveform.size // 4, 32768), 262144)))
        for blk in (vector_source, tx_gain_block):
            try:
                blk.set_min_output_buffer(tx_min_buf)
            except Exception:
                pass

        tb.connect((vector_source, 0), (tx_gain_block, 0))

        if uhd is None:
            raise RuntimeError("GNU Radio UHD module is unavailable but RF path requires USRP.")
        usrp_source = uhd.usrp_source(
            ",".join(("", self._usrp_args)),
            uhd.stream_args(cpu_format="fc32", args=self._rx_stream_args(), channels=list(range(0, 1))),
        )
        usrp_source.set_subdev_spec("A:A", 0)
        usrp_source.set_samp_rate(self.sample_rate)
        usrp_source.set_time_unknown_pps(uhd.time_spec(0))
        usrp_source.set_center_freq(self.carrier_freq, 0)
        usrp_source.set_antenna(self.rx_antenna, 0)
        usrp_source.set_gain(self.rx_gain, 0)
        try:
            usrp_source.set_min_output_buffer(max(32768, int(self._rx_probe_len)))
        except Exception:
            pass

        usrp_sink = uhd.usrp_sink(
            ",".join(("", self._usrp_args)),
            uhd.stream_args(cpu_format="fc32", args=self._tx_stream_args(), channels=list(range(0, 1))),
            "",
        )
        usrp_sink.set_subdev_spec("A:A", 0)
        usrp_sink.set_samp_rate(self.sample_rate)
        usrp_sink.set_time_unknown_pps(uhd.time_spec(0))
        usrp_sink.set_center_freq(self.carrier_freq, 0)
        usrp_sink.set_antenna(self.tx_antenna, 0)
        usrp_sink.set_gain(self.tx_gain, 0)

        if self.analog_bandwidth_hz:
            # An explicit analog bandwidth keeps the front-end filter, and
            # therefore its group delay, identical between runs.  Left to
            # UHD auto-selection the same 500 kS/s request produced a 56 MHz
            # analog bandwidth in one session and 1 MHz in the next.
            usrp_source.set_bandwidth(float(self.analog_bandwidth_hz), 0)
            usrp_sink.set_bandwidth(float(self.analog_bandwidth_hz), 0)
        try:
            self._analog_bandwidth_actual = float(usrp_source.get_bandwidth(0))
        except Exception:
            self._analog_bandwidth_actual = 0.0
        usrp_tx_bandwidth = 0.0
        try:
            usrp_tx_bandwidth = float(usrp_sink.get_bandwidth(0))
        except Exception:
            usrp_tx_bandwidth = 0.0

        tb.connect((tx_gain_block, 0), (usrp_sink, 0))
        rx_input = usrp_source
        log_label = "USRP RF only"
        if uses_tdl and self._tdl_before_rf_enabled():
            log_label = "software TDL pre-rendered into TX vector before USRP RF"
        elif uses_tdl:
            tb_rx.connect((usrp_source, 0), (tdl_channel_block, 0))
            rx_input = tdl_channel_block
            log_label = "USRP RF before software TDL"

        if uses_tdl:
            try:
                if tdl_channel_block is not None:
                    self._debug("INFO", f"hybrid configured ({log_label}): " + tdl_channel_block.channel_summary())
                else:
                    self._debug("INFO", f"hybrid configured ({log_label}); live GNU Radio TX path has no Python TDL block")
            except Exception as e:
                self._debug("WARN", f"TDL summary unavailable: {type(e).__name__}: {e}")

        if rx_stream_to_vector is not None:
            tb_rx.connect((rx_input, 0), (rx_stream_to_vector, 0))
            tb_rx.connect((rx_stream_to_vector, 0), (rx_sink_vec, 0))
        else:
            tb_rx.connect((rx_input, 0), (rx_sink_vec, 0))

        # ``_tb`` stays the receive graph so existing RX-side lookups keep
        # working; the transmit graph is addressed explicitly.
        self._tb = tb_rx
        self._tb_tx = tb
        self._tb_rx = tb_rx
        self._usrp_source = usrp_source
        self._usrp_sink = usrp_sink
        self._tx_sink_vec = tx_sink_vec
        self._rx_sink_vec = rx_sink_vec
        self._rx_stream_to_vector = rx_stream_to_vector
        self._rx_probe = rx_probe
        self._vector_source = vector_source
        self._tdl_channel_block = tdl_channel_block
        self._throttle_block = throttle_block
        self._tx_gain_block = tx_gain_block
        self._debug("INFO",
                    f"new top_block assembled, path={mode_text}, rx_mode={rx_probe_mode}, "
                    f"rx_probe_len={self._rx_probe_len}, "
                    f"analog_bw={self._analog_bandwidth_actual:.0f}Hz(rx)/{usrp_tx_bandwidth:.0f}Hz(tx), "
                    f"graphs=tx+rx")
        with self._lock:
            self._tx_buffer.clear()
            self._rx_buffer.clear()
            self._tx_buffer.write(self._tx_waveform.astype(np.complex64, copy=False))
            self._latest_tx_samples = self.get_tx_waveform_preview(4096)
            self._latest_rx_frame_samples = np.zeros(0, dtype=np.complex64)
            self._latest_rx_data_samples = np.zeros(0, dtype=np.complex64)
            self._latest_rx_pilot_samples = np.zeros(0, dtype=np.complex64)
            self._latest_constellation = np.zeros(0, dtype=np.complex64)
            self._latest_constellation_post_eq = np.zeros(0, dtype=np.complex64)
            self._latest_constellation_post_eq_raw = np.zeros(0, dtype=np.complex64)
            self._latest_constellation_pre_eq = np.zeros(0, dtype=np.complex64)
            self._latest_constellation_tf = np.zeros(0, dtype=np.complex64)
            self._last_good_constellation = np.zeros(0, dtype=np.complex64)
            self._last_constellation_is_good = False
            self._last_constellation_source = "none"
            self.last_constellation_source = "none"
            self.last_constellation_points = 0
            self.last_constellation_quality = "reset"
            self._rx_last_new_samples = 0
            self._rx_stream_updates = 0
            self._rx_latest_window_len = 0
            self._rx_last_update_wall = 0.0
            self._rx_spectrum_stale = True
            self._rx_spectrum_stale_sec = float("inf")
            self._rx_input_rms = float("nan")
            self._rx_input_peak = float("nan")
            self._rx_text = ""
            self._decode_ok = False
            self.last_frame_ok = False
            self.last_crc_ok = False
            self.last_symbol_quality = "none"
            self.last_effectively_ok = False
            self._match_bytes = 0
            self._ber_estimate = float("nan")
            self._last_error = ""
            self._last_info = ""
            self._status = "configured"
            self._rx_samples_seen = 0
            self._tx_preview_start_t = time.time()
            self._rx_probe_total_est = 0
            self._rx_probe_last_fp = None
            self._rx_probe_reanchor_pending = True
            self._rx_probe_continuity = "unknown"
            self._rx_probe_continuity_reason = "top_block rebuilt; probe metadata re-anchored"
            self._rx_probe_last_update_wall = 0.0
            self._rx_probe_last_abs_est = 0
            self._rx_probe_last_delta = 0
            self._rx_probe_last_vector_size = 0
            self._rx_probe_generation = 0
            self._rx_acquisition_epoch = 0
            self._rx_probe_stale_count = 0
            self._rx_last_overflow_samples = 0
            self._rx_overflow_reason = ""
            self._last_processed_abs_start = -10 ** 18
            self._diag_csi_smooth = None
            self._frac_delay_samples = float("nan")
            self._frac_delay_magnitude = float("nan")
            self._frac_delay_applied = False
            self._cfo_smooth_hz = float("nan")
            self._rx_tracking_locked = False
            self._rx_tracking_failures = 0
            self._latest_adaptive_diag_csi = np.zeros((self.M, self.N), dtype=np.complex128)
            if hasattr(self, "_adaptive_active_step"):
                self._adaptive_active_step = float(getattr(self, "adaptive_alpha_beta_coarse_step", 0.25))
        self._needs_top_block_rebuild = False

    def _refresh_tx_pilot_reference(self) -> None:
        """Cache the transmitted pilot block used for sub-sample timing.

        The FDIDM frame is deterministic, so the pilot region of the first TX
        cycle is exactly what the receiver expects to see apart from gain,
        phase and a small timing offset.
        """

        waveform = np.asarray(self._tx_waveform, dtype=np.complex128).reshape(-1)
        start = int(getattr(self, "_off_pilot", 0))
        stop = int(getattr(self, "_off_data", start))
        if stop <= start or waveform.size < stop:
            self._tx_pilot_reference = np.zeros(0, dtype=np.complex128)
            return
        self._tx_pilot_reference = waveform[start:stop].copy()

    def _tx_pilot_reference_samples(self) -> np.ndarray:
        reference = np.asarray(
            getattr(self, "_tx_pilot_reference", np.zeros(0)), dtype=np.complex128
        )
        if reference.size == 0:
            self._refresh_tx_pilot_reference()
            reference = np.asarray(
                getattr(self, "_tx_pilot_reference", np.zeros(0)), dtype=np.complex128
            )
        return reference

    def _current_cfo_mode_key(self) -> str:
        return (
            f"mode={getattr(self, 'channel_mode', 'rf')}|Fs={float(getattr(self, 'sample_rate', 0.0)):.3f}|"
            f"M={int(getattr(self, 'M', 0))}|N={int(getattr(self, 'N', 0))}|"
            f"fc={float(getattr(self, 'carrier_freq', 0.0)):.3f}|"
            f"tdl_fd={float(getattr(self, 'tdl_doppler_hz', 0.0)):.3f}"
        )

    def _reset_rx_runtime_state(self, reason: str = "reset", reset_counters: bool = False):
        """Clear RX/probe/decoder state after any graph or waveform transition.

        This prevents stale probe vectors or half-old/half-new frames from being
        interpreted as valid FDIDM frames after a parameter switch.  TX preview
        data is intentionally left intact.
        """
        with self._lock:
            try:
                self._rx_buffer.clear()
            except Exception:
                pass
            self._latest_rx_samples = np.zeros(4096, dtype=np.complex64)
            self._latest_rx_frame_samples = np.zeros(0, dtype=np.complex64)
            self._latest_rx_data_samples = np.zeros(0, dtype=np.complex64)
            self._latest_rx_pilot_samples = np.zeros(0, dtype=np.complex64)
            self._latest_constellation = np.zeros(0, dtype=np.complex64)
            self._latest_constellation_post_eq = np.zeros(0, dtype=np.complex64)
            self._latest_constellation_post_eq_raw = np.zeros(0, dtype=np.complex64)
            self._latest_constellation_pre_eq = np.zeros(0, dtype=np.complex64)
            self._latest_constellation_tf = np.zeros(0, dtype=np.complex64)
            self._last_constellation_is_good = False
            self._last_constellation_source = "none"
            self.last_constellation_source = "none"
            self.last_constellation_points = 0
            self.last_constellation_quality = "reset"
            self._rx_text = ""
            self._decode_ok = False
            self._match_bytes = 0
            self._ber_estimate = float("nan")
            self._last_fec_bit_ber = float("nan")
            self._last_raw_bit_ber = float("nan")
            self._last_measured_ser = float("nan")
            self._last_known_symbol_metrics = KnownSymbolMetrics()
            self._last_pilot_fit_metrics = PilotFitMetrics()
            self.last_frame_ok = False
            self.last_crc_ok = False
            self.last_symbol_quality = "none"
            self.last_effectively_ok = False
            self.last_bad_reason = reason
            self.last_sync_metric = 0.0
            self.last_preamble_reliable = False
            self.last_cfo_est_hz = 0.0
            self.last_cfo_preamble_hz = 0.0
            self.last_cfo_source = "reset"
            self._last_cfo_alias_hz = float("nan")
            self._last_cfo_scan_score = float("nan")
            self.last_residual_cfo_hz = 0.0
            self.last_residual_cfo_confidence = 0.0
            self.last_residual_cfo_pair_count = 0
            self.last_residual_cfo_phase_std_rad = float("nan")
            self.last_residual_cfo_accepted = False
            self.last_residual_cfo_reject_reason = "reset"
            self.last_evm_instant_percent = float("nan")
            self.last_evm_average_percent = float("nan")
            self._evm_history.clear()
            self._rx_last_new_samples = 0
            self._rx_stream_updates = 0
            self._rx_latest_window_len = 0
            self._rx_last_update_wall = 0.0
            self._rx_spectrum_stale = True
            self._rx_spectrum_stale_sec = float("inf")
            self._rx_samples_seen = 0
            if reset_counters:
                self._preamble_reject_count = 0
            self._rx_probe_total_est = 0
            self._rx_probe_last_fp = None
            # Re-anchor wall-clock estimation together with the sample count.
            # Keeping the old epoch while setting _rx_samples_seen to zero made
            # the first vector after every live waveform swap look like a
            # multi-million-sample overflow.
            self._rx_probe_start_t = time.time()
            self._rx_probe_reanchor_pending = True
            self._last_processed_abs_start = -10 ** 18
            self._last_process_t = 0.0
            # A graph restart or alpha/beta swap can change the RF common
            # phase.  Never seed the new candidate from the old CSI, even if
            # phase-coherent smoothing was explicitly enabled.
            self._diag_csi_smooth = None
            self._latest_adaptive_diag_csi = np.zeros((self.M, self.N), dtype=np.complex128)
            if reset_counters:
                self._frames_processed = 0
                self._frames_decode_ok = 0
                self._rx_overflow_count = 0
                self._rx_processing_gap_count = 0
                self._ser_errors_total = 0
                self._ser_symbols_total = 0
                self._ber_hist_t.clear()
                self._ber_hist_v.clear()
        self._debug("INFO", f"runtime RX state reset: reason={reason}, reset_counters={bool(reset_counters)}")

    def _arm_startup_settle(self):
        now = time.time()
        self._rx_settle_until_wall = now + float(getattr(self, "startup_settle_sec", 0.0))
        self._rx_settle_windows_remaining = int(max(0, getattr(self, "startup_settle_windows", 0)))
        self._debug("INFO",
                    f"startup settle armed: {self.startup_settle_sec*1000:.0f} ms + "
                    f"{self._rx_settle_windows_remaining} fresh RX vector(s)")

    def _arm_live_transition(self):
        """Discard only two receive windows after an in-place waveform swap."""
        self._rx_settle_until_wall = time.time()
        self._rx_settle_windows_remaining = 2
        self._debug("INFO", "live transition armed: 2 fresh RX vector(s), no startup delay")

    def _in_startup_settle(self, rx_new_samples: int) -> bool:
        now = time.time()
        settling_time = now < float(getattr(self, "_rx_settle_until_wall", 0.0))
        settling_windows = int(getattr(self, "_rx_settle_windows_remaining", 0)) > 0
        if int(rx_new_samples) > 0 and settling_windows:
            self._rx_settle_windows_remaining = max(0, int(self._rx_settle_windows_remaining) - 1)
        # This vector is still part of the settle budget even when it consumes
        # the last credit.  Compute before decrementing to avoid an off-by-one.
        return bool(settling_time or settling_windows)

    def _waveform_fingerprint(self) -> str:

        wf = np.asarray(self._tx_waveform, dtype=np.complex64)
        if wf.size == 0:
            return "len=0"
        # Total L2 energy is invariant under exact unitary FSIT only up to
        # normalization; in practice it shifts measurably with alpha/beta
        # because the peak-norm step rescales differently for each X_TF.
        energy = float(np.sum(np.abs(wf) ** 2))
        # Stable lightweight hash for human diagnostics. Avoid uint64 summation
        # because NumPy may warn about intentional wraparound on Windows/Python.
        sample_n = int(min(4096, wf.size))
        if sample_n > 0:
            sample_idx = np.linspace(0, wf.size - 1, sample_n, dtype=np.int64)
            fold = int(zlib.crc32(wf[sample_idx].tobytes()) & 0xFFFFFFFF)
        else:
            fold = 0
        # Sample from the middle of the data segment (after pre_guard + sync + pilot),
        # which is the alpha/beta-dependent piece.
        mid_idx = self.pre_guard_len + self.sync_len + self.pilot_frame_len + (self.data_frame_len // 2)
        mid_idx = max(0, min(mid_idx, wf.size - 1))
        mid = complex(wf[mid_idx])
        return (f"len={wf.size}, base_cycle={int(getattr(self, '_tx_base_cycle_len', 0))}, "
                f"repeats={int(getattr(self, '_tx_uhd_repeats', 1))}, "
                f"coding={self._coding_summary()}, tdl_prerender={bool(getattr(self, '_tx_tdl_prerendered', False))}, "
                f"energy={energy:.3f}, rms_target={float(getattr(self, '_tx_rms_target', 0.0)):.3f}, "
                f"peak_limited={bool(getattr(self, '_tx_peak_limited', False))}, hash=0x{fold:08x}, "
                f"data_mid_idx={mid_idx}, data_mid={mid:.4f}")

    def get_waveform_fingerprint(self) -> str:
        """Public API: read the current TX waveform fingerprint without
        triggering a configure(). Useful for the UI to add a quick
        "is the waveform actually different now?" check."""
        return self._waveform_fingerprint()

    def _sync_waveform_to_top_block(self):
        """Push the current TX vector into the GNU Radio source.

        When stopped, update vector_source_c in place.  While running, pause
        only the transmit graph before replacing the repeating vector, then
        restart it.  The receive graph keeps draining the USRP, so a live
        alpha/beta swap no longer makes UHD report RX overflows and no RX
        samples are lost across the swap.
        """

        tb_tx = getattr(self, "_tb_tx", None)
        if tb_tx is None or self._vector_source is None:
            self._debug("WARN", "_sync_waveform_to_top_block: no TX graph/vector_source yet; queued rebuild")
            self._needs_top_block_rebuild = True
            return

        fingerprint = self._waveform_fingerprint()
        data_list = self._tx_waveform.astype(np.complex64).tolist()
        live = bool(self._running)
        path = "paused live swap" if live else "offline set_data"
        self._debug("INFO", f"sync ({path} path): {fingerprint}")
        paused = False
        try:
            if live:
                # vector_source_c.set_data() is not safe to call while the
                # scheduler is consuming its repeating vector. On B210 this
                # blocked the first alpha/beta validation indefinitely. Keep
                # the UHD objects, but stop the TX streaming thread for the
                # short waveform replacement.  RX is not stopped.
                self._debug("INFO", "live waveform sync: pausing TX graph (RX keeps draining)")
                tb_tx.stop()
                paused = True
                tb_tx.wait()
                self._debug("INFO", "live waveform sync: TX graph paused")
            try:
                self._vector_source.set_data(data_list, [])
            except TypeError:
                self._vector_source.set_data(data_list)
            try:
                self._vector_source.rewind()
            except Exception:
                pass
            if getattr(self, "_tdl_channel_block", None) is not None:
                try:
                    self._tdl_channel_block.reset_channel()
                except Exception:
                    pass
            if live:
                tb_tx.start()
                paused = False
                self._debug("INFO", "live waveform sync: TX graph restarted")
                self._tx_swap_generation = int(getattr(self, "_tx_swap_generation", 0)) + 1
            self._needs_top_block_rebuild = False
            self._reset_rx_runtime_state(reason=f"waveform_sync_{path.replace(' ', '_')}", reset_counters=False)
            self._debug("INFO", f"{path}: set_data() + rewind ok")
        except Exception as e:
            if paused:
                try:
                    tb_tx.start()
                    self._debug("WARN", "live waveform sync failed; previous TX graph restarted")
                except Exception as restart_exc:
                    self._running = False
                    self._status = "stopped"
                    self._monitor_stop.set()
                    self._debug("ERROR", f"live waveform sync restart failed: {type(restart_exc).__name__}: {restart_exc}")
            self._debug("WARN",
                        f"{path}: set_data() failed ({type(e).__name__}: {e}); "
                        f"queued top_block rebuild for next start/configure")
            self._needs_top_block_rebuild = True
            if live:
                raise RuntimeError(f"live waveform sync failed: {type(e).__name__}: {e}") from e

    # Legacy alias kept for any external caller.
    def _push_new_waveform_to_source(self):
        self._sync_waveform_to_top_block()

    def configure(
            self,
            carrier_freq: Optional[float] = None,
            samp_rate: Optional[float] = None,
            tx_gain: Optional[float] = None,
            rx_gain: Optional[float] = None,
            tx_text: Optional[str] = None,
            mod_order: Optional[str] = None,
            equalizer: Optional[str] = None,
            alpha: Optional[float] = None,
            beta: Optional[float] = None,
            fdidm_m: Optional[int] = None,
            fdidm_n: Optional[int] = None,
            cp_len: Optional[int] = None,
            tx_frame_count: Optional[int] = None,
            inter_frame_guard_len: Optional[int] = None,
            evm_average_frames: Optional[int] = None,
            training_amplitude: Optional[float] = None,
            training_probe_guard_len: Optional[int] = None,  # legacy; ignored
            max_full_htf_order: Optional[int] = None,  # legacy
            device_type: Optional[str] = None,
            channel_estimator: Optional[str] = None,
            full_htf_update_interval_frames: Optional[int] = None,
            full_htf_once: Optional[bool] = None,
            process_interval_ms: Optional[float] = None,
            usrp_buffer_frames: Optional[int] = None,
            tx_min_waveform_duration_ms: Optional[float] = None,
            tx_max_waveform_samples: Optional[int] = None,
            tx_prerender_tdl_before_rf: Optional[bool] = None,
            enable_realtime_scheduling: Optional[bool] = None,
            cfo_search_enable: Optional[bool] = None,
            cfo_search_max_hz: Optional[float] = None,
            residual_cfo_max_hz: Optional[float] = None,
            startup_settle_ms: Optional[float] = None,
            startup_settle_windows: Optional[int] = None,
            cfo_scan_min_score: Optional[float] = None,
            preamble_refine_min_score: Optional[float] = None,
            cfo_scan_jump_guard_hz: Optional[float] = None,
            coding_scheme: Optional[str] = None,
            coding_interleaver: Optional[bool] = None,
            channel_mode: Optional[str] = None,
            software_channel_model: Optional[str] = None,
            tdl_rms_delay_spread_ns: Optional[float] = None,
            tdl_doppler_hz: Optional[float] = None,
            tdl_doppler_spread_hz: Optional[float] = None,
            tdl_snr_db: Optional[float] = None,
            tdl_seed: Optional[int] = None,
            tdl_normalize_power: Optional[bool] = None,
            tdl_param_num_sinusoids: Optional[int] = None,
            tdl_param_max_paths: Optional[int] = None,
            tdl_param_ridge: Optional[float] = None,
            tdl_param_prune_db: Optional[float] = None,
            auto_tdl_param_for_software: Optional[bool] = None,
            adaptive_alpha_beta_enable: Optional[bool] = None,
            adaptive_alpha_beta_coarse_step: Optional[float] = None,
            adaptive_alpha_beta_fine_step: Optional[float] = None,
            adaptive_alpha_beta_interval_frames: Optional[int] = None,
            adaptive_alpha_beta_min_improvement_db: Optional[float] = None,
            adaptive_alpha_beta_stability_evals: Optional[int] = None,
            adaptive_alpha_beta_cooldown_frames: Optional[int] = None,
            adaptive_alpha_beta_max_order: Optional[int] = None,
            adaptive_alpha_beta_min_sync_metric: Optional[float] = None,
            adaptive_alpha_beta_require_good_frame: Optional[bool] = None,
            adaptive_alpha_beta_rcond: Optional[float] = None,
            gmi_adaptive_enable: Optional[bool] = None,
            gmi_receiver_mode: Optional[str] = None,
            gmi_catalogue_cap: Optional[int] = None,
            gmi_robustness_profile: Optional[str] = None,
            **_ignored: Any,
    ):

        adaptive_context_before = self._alpha_beta_adaptation_context_key()

        if self._running:
            # Reject only *changed* parameters that alter the GNU Radio/UHD graph
            # shape or the monitor thread's frame/probe geometry.  The UI passes
            # the full parameter set on every Apply, so checking only for None
            # would incorrectly force a restart for every harmless SNR/alpha edit.
            must_stop = False
            if samp_rate is not None and float(samp_rate) != self.sample_rate:
                must_stop = True
            if device_type is not None and str(device_type) != self.device_type:
                must_stop = True
            if fdidm_m is not None and int(max(4, min(int(fdidm_m), 64))) != self.M:
                must_stop = True
            if fdidm_n is not None and int(max(1, min(int(fdidm_n), 64))) != self.N:
                must_stop = True
            if cp_len is not None and int(max(0, min(int(cp_len), max(self.M - 1, 0)))) != self.cp_len:
                must_stop = True
            if inter_frame_guard_len is not None and int(max(0, min(int(inter_frame_guard_len), 8192))) != self.inter_frame_guard_len:
                must_stop = True
            if max_full_htf_order is not None and int(max(16, max_full_htf_order)) != self.max_full_htf_order:
                must_stop = True
            if usrp_buffer_frames is not None and int(max(32, min(int(usrp_buffer_frames), 4096))) != self.usrp_buffer_frames:
                must_stop = True
            if channel_estimator is not None:
                try:
                    must_stop = must_stop or (self._normalize_channel_estimator(channel_estimator) != self.requested_channel_estimator)
                except Exception:
                    must_stop = True
            requested_mode = None
            if software_channel_model is not None:
                requested_mode = self._normalize_channel_mode(software_channel_model)
            elif channel_mode is not None:
                requested_mode = self._normalize_channel_mode(channel_mode)
            if requested_mode is not None and requested_mode != self.channel_mode:
                must_stop = True
            if must_stop:
                raise RuntimeError("Cannot reconfigure structural/channel parameters while running; stop first.")

        rebuild_waveform = False
        rebuild_top_block = False
        gain_step_live = False
        alpha_beta_changed = False
        adaptive_config_changed = False
        gmi_config_changed = False
        tdl_live_reconfigure = False
        tdl_metadata_only_changed = False

        def _mark_tdl_parameter_changed(clear_cache: bool = True):
            """Route TDL parameter updates to the cheapest safe path.

            - RF-only: record the value for future software-TDL runs; do not
              touch UHD or the TX vector because no software channel is active.
            - TDL->RF: regenerate the pre-rendered TX vector and push it to the
              existing vector_source_c; no UHD graph rebuild is needed.
            - RF->TDL: reconfigure the live software channel block in place.
            """
            nonlocal rebuild_waveform, tdl_live_reconfigure, tdl_metadata_only_changed
            if clear_cache:
                self._clear_channel_cache()
            if self._tdl_before_rf_enabled():
                rebuild_waveform = True
            elif self._tdl_after_rf_enabled():
                tdl_live_reconfigure = True
            else:
                tdl_metadata_only_changed = True

        if device_type is not None and str(device_type) != self.device_type:
            self.device_type = str(device_type);
            rebuild_top_block = True
        if carrier_freq is not None and float(carrier_freq) != self.carrier_freq:
            self.carrier_freq = float(carrier_freq)
            if getattr(self, "_usrp_source", None) is not None and getattr(self, "_usrp_sink", None) is not None:
                try:
                    self._usrp_source.set_center_freq(self.carrier_freq, 0)
                    self._usrp_sink.set_center_freq(self.carrier_freq, 0)
                except Exception:
                    rebuild_top_block = True
            else:
                rebuild_top_block = True
        if samp_rate is not None and float(samp_rate) != self.sample_rate:
            self.sample_rate = float(samp_rate);
            self.samp_rate = self.sample_rate
            self.subcarrier_spacing = self.sample_rate / max(self.M, 1)
            rebuild_waveform = True
            self._clear_channel_cache()
            if getattr(self, "_usrp_source", None) is not None and getattr(self, "_usrp_sink", None) is not None:
                try:
                    self._usrp_source.set_samp_rate(self.sample_rate)
                    self._usrp_sink.set_samp_rate(self.sample_rate)
                except Exception:
                    rebuild_top_block = True
            else:
                rebuild_top_block = True
        # Validate both sides before mutating either one.  A UI Apply sends
        # the complete parameter set; rejecting an invalid RX value must not
        # leave a valid TX edit half-applied.
        new_tx_gain = (
            validate_fdidm_gain(tx_gain, name="TX gain")
            if tx_gain is not None else self.tx_gain
        )
        new_rx_gain = (
            validate_fdidm_gain(rx_gain, name="RX gain")
            if rx_gain is not None else self.rx_gain
        )
        if tx_gain is not None and new_tx_gain != self.tx_gain:
            self.tx_gain = new_tx_gain
            if getattr(self, "_usrp_sink", None) is not None:
                try:
                    self._usrp_sink.set_gain(self.tx_gain, 0)
                except Exception:
                    pass
            gain_step_live = True
        if rx_gain is not None and new_rx_gain != self.rx_gain:
            self.rx_gain = new_rx_gain
            if getattr(self, "_usrp_source", None) is not None:
                try:
                    self._usrp_source.set_gain(self.rx_gain, 0)
                except Exception:
                    pass
            gain_step_live = True
        if mod_order is not None and str(mod_order).upper() != self.mod_order:
            self.mod_order = str(mod_order).upper()
            self.bits_per_symbol = self._get_bits_per_symbol(self.mod_order)
            rebuild_waveform = True
        if equalizer is not None and str(equalizer).upper() != self.equalizer:
            self.equalizer = str(equalizer).upper()
            if self.equalizer not in ("ZF", "MMSE"):
                raise ValueError("Unsupported equalizer")
        if alpha is not None and float(alpha) != self.alpha:
            self.alpha = float(alpha)
            rebuild_waveform = True
            alpha_beta_changed = True
        if beta is not None and float(beta) != self.beta:
            self.beta = float(beta)
            rebuild_waveform = True
            alpha_beta_changed = True
        if alpha_beta_changed:
            self._note_alpha_beta_changed_for_adaptation(reason="configure_alpha_beta_changed")
            if getattr(self, "_gmi_controller", None) is not None:
                self._gmi_controller.set_current_waveform(self.alpha, self.beta)
        if fdidm_m is not None:
            new_m = int(max(4, min(int(fdidm_m), 64)))
            if new_m != self.M:
                self.M = new_m
                rebuild_waveform = True
                rebuild_top_block = True
        if fdidm_n is not None:
            new_n = int(max(1, min(int(fdidm_n), 64)))
            if new_n != self.N:
                self.N = new_n
                rebuild_waveform = True
                rebuild_top_block = True
        if cp_len is not None:
            new_cp = int(max(0, min(int(cp_len), max(self.M - 1, 0))))
            if new_cp != self.cp_len:
                self.cp_len = new_cp
                rebuild_waveform = True
                rebuild_top_block = True
        if tx_frame_count is not None:
            new_fc = int(max(1, min(int(tx_frame_count), 32)))
            if new_fc != self.tx_frame_count:
                self.tx_frame_count = new_fc;
                rebuild_waveform = True
        if inter_frame_guard_len is not None:
            new_ig = int(max(0, min(int(inter_frame_guard_len), 8192)))
            if new_ig != self.inter_frame_guard_len:
                self.inter_frame_guard_len = new_ig
                rebuild_waveform = True
                rebuild_top_block = True
        if evm_average_frames is not None:
            new_ev = int(max(1, min(int(evm_average_frames), 128)))
            if new_ev != self.evm_average_frames:
                self.evm_average_frames = new_ev
                self._evm_history = deque(maxlen=self.evm_average_frames)
                self._ab_surface_samples_per_cell = int(max(1, min(int(self.evm_average_frames), 128)))
        if training_amplitude is not None:
            new_ta = float(max(0.05, min(float(training_amplitude), 4.0)))
            if new_ta != self.training_amplitude:
                self.training_amplitude = new_ta;
                rebuild_waveform = True
        if training_probe_guard_len is not None:
            # legacy: accepted but unused in v17
            self.training_probe_guard_len = int(max(0, min(int(training_probe_guard_len), 8192)))
        if max_full_htf_order is not None:
            new_max = int(max(16, max_full_htf_order))
            if new_max != self.max_full_htf_order:
                self.max_full_htf_order = new_max
                rebuild_waveform = True
                rebuild_top_block = True
        if channel_estimator is not None:
            new_ce = self._normalize_channel_estimator(channel_estimator)
            self.requested_channel_estimator = new_ce
            if new_ce != self.channel_estimator:
                self.channel_estimator = new_ce
                rebuild_waveform = True
                rebuild_top_block = True
        if full_htf_update_interval_frames is not None:
            self.full_htf_update_interval_frames = int(max(1, min(int(full_htf_update_interval_frames), 10_000)))
        if process_interval_ms is not None:
            self.process_interval_sec = max(0.03, float(process_interval_ms) / 1000.0)
        if usrp_buffer_frames is not None:
            v = int(max(32, min(int(usrp_buffer_frames), 4096)))
            if v != self.usrp_buffer_frames:
                self.usrp_buffer_frames = v
                rebuild_top_block = True
        if tx_min_waveform_duration_ms is not None:
            v = float(max(0.0, min(float(tx_min_waveform_duration_ms), 5000.0)))
            if v != self.tx_min_waveform_duration_ms:
                self.tx_min_waveform_duration_ms = v
                rebuild_waveform = True
        if tx_max_waveform_samples is not None:
            v = int(max(8192, min(int(tx_max_waveform_samples), 4_194_304)))
            if v != self.tx_max_waveform_samples:
                self.tx_max_waveform_samples = v
                rebuild_waveform = True
        if tx_prerender_tdl_before_rf is not None and not bool(tx_prerender_tdl_before_rf):
            self._debug("WARN", "TDL->RF live Python channel was requested but is disabled; TX-side TDL remains pre-rendered to protect UHD from underflow")
        self.tx_prerender_tdl_before_rf = True
        if enable_realtime_scheduling is not None:
            self.enable_realtime_scheduling = bool(enable_realtime_scheduling)
        if cfo_search_enable is not None:
            v = bool(cfo_search_enable)
            if v != self.cfo_search_enable:
                self.cfo_search_enable = v
        if cfo_search_max_hz is not None:
            v = float(max(0.0, min(float(cfo_search_max_hz), max(self.sample_rate / 2.0, 1.0))))
            if v != self.cfo_search_max_hz:
                self.cfo_search_max_hz = v
        if residual_cfo_max_hz is not None:
            v = float(max(0.0, min(float(residual_cfo_max_hz), max(self.sample_rate / 4.0, 1.0))))
            if v != self.residual_cfo_max_hz:
                self.residual_cfo_max_hz = v
        if startup_settle_ms is not None:
            self.startup_settle_sec = float(max(0.0, min(float(startup_settle_ms) / 1000.0, 5.0)))
        if startup_settle_windows is not None:
            self.startup_settle_windows = int(max(0, min(int(startup_settle_windows), 32)))
        if cfo_scan_min_score is not None:
            self.cfo_scan_min_score = float(max(0.0, min(float(cfo_scan_min_score), 1.0)))
        if preamble_refine_min_score is not None:
            self.preamble_refine_min_score = float(max(0.0, min(float(preamble_refine_min_score), 1.0)))
        if cfo_scan_jump_guard_hz is not None:
            self.cfo_scan_jump_guard_hz = float(max(0.0, min(float(cfo_scan_jump_guard_hz), max(self.sample_rate / 2.0, 1.0))))
        if coding_scheme is not None:
            v = self._normalize_coding_scheme(coding_scheme)
            if v != self.coding_scheme:
                self.coding_scheme = v
                rebuild_waveform = True
        if coding_interleaver is not None:
            v = bool(coding_interleaver)
            if v != self.coding_interleaver:
                self.coding_interleaver = v
                rebuild_waveform = True
        if full_htf_once is not None:
            self.full_htf_once = bool(full_htf_once)
        if auto_tdl_param_for_software is not None:
            self.auto_tdl_param_for_software = bool(auto_tdl_param_for_software)

        if adaptive_alpha_beta_enable is not None:
            v = bool(adaptive_alpha_beta_enable)
            if v != self.adaptive_alpha_beta_enable:
                self.adaptive_alpha_beta_enable = v
                adaptive_config_changed = True
        if adaptive_alpha_beta_coarse_step is not None:
            v = float(max(0.05, min(float(adaptive_alpha_beta_coarse_step), 1.0)))
            if v != self.adaptive_alpha_beta_coarse_step:
                self.adaptive_alpha_beta_coarse_step = v; adaptive_config_changed = True
        if adaptive_alpha_beta_fine_step is not None:
            v = float(max(0.01, min(float(adaptive_alpha_beta_fine_step), self.adaptive_alpha_beta_coarse_step)))
            if v != self.adaptive_alpha_beta_fine_step:
                self.adaptive_alpha_beta_fine_step = v; adaptive_config_changed = True
        # Coarse may have been reduced after the fine value was read.
        self.adaptive_alpha_beta_fine_step = min(self.adaptive_alpha_beta_fine_step, self.adaptive_alpha_beta_coarse_step)
        if adaptive_alpha_beta_interval_frames is not None:
            v = int(max(1, min(int(adaptive_alpha_beta_interval_frames), 1024)))
            if v != self.adaptive_alpha_beta_interval_frames:
                self.adaptive_alpha_beta_interval_frames = v; adaptive_config_changed = True
        if adaptive_alpha_beta_min_improvement_db is not None:
            v = float(max(0.0, min(float(adaptive_alpha_beta_min_improvement_db), 30.0)))
            if v != self.adaptive_alpha_beta_min_improvement_db:
                self.adaptive_alpha_beta_min_improvement_db = v; adaptive_config_changed = True
        if adaptive_alpha_beta_stability_evals is not None:
            v = int(max(1, min(int(adaptive_alpha_beta_stability_evals), 16)))
            if v != self.adaptive_alpha_beta_stability_evals:
                self.adaptive_alpha_beta_stability_evals = v; adaptive_config_changed = True
        if adaptive_alpha_beta_cooldown_frames is not None:
            v = int(max(0, min(int(adaptive_alpha_beta_cooldown_frames), 4096)))
            if v != self.adaptive_alpha_beta_cooldown_frames:
                self.adaptive_alpha_beta_cooldown_frames = v; adaptive_config_changed = True
        if adaptive_alpha_beta_max_order is not None:
            v = int(max(16, min(int(adaptive_alpha_beta_max_order), 4096)))
            if v != self.adaptive_alpha_beta_max_order:
                self.adaptive_alpha_beta_max_order = v; adaptive_config_changed = True
        if adaptive_alpha_beta_min_sync_metric is not None:
            v = float(max(0.0, min(float(adaptive_alpha_beta_min_sync_metric), 1.0)))
            if v != self.adaptive_alpha_beta_min_sync_metric:
                self.adaptive_alpha_beta_min_sync_metric = v; adaptive_config_changed = True
        if adaptive_alpha_beta_require_good_frame is not None:
            v = bool(adaptive_alpha_beta_require_good_frame)
            if v != self.adaptive_alpha_beta_require_good_frame:
                self.adaptive_alpha_beta_require_good_frame = v; adaptive_config_changed = True
        if adaptive_alpha_beta_rcond is not None:
            v = float(max(1e-12, min(float(adaptive_alpha_beta_rcond), 1e-1)))
            if v != self.adaptive_alpha_beta_rcond:
                self.adaptive_alpha_beta_rcond = v; adaptive_config_changed = True

        if adaptive_config_changed:
            self._invalidate_alpha_beta_adaptation(reason="adaptive_config_changed", cooldown=False)
            if self.adaptive_alpha_beta_enable:
                self._ensure_alpha_beta_adaptation_worker()
            else:
                with self._adaptive_ab_lock:
                    self._adaptive_ab_state = "disabled"

        if gmi_adaptive_enable is not None:
            value = bool(gmi_adaptive_enable)
            if value != self.gmi_adaptive_enable:
                self.gmi_adaptive_enable = value
                gmi_config_changed = True
        if gmi_receiver_mode is not None:
            value = str(gmi_receiver_mode).strip().lower()
            if value not in {"diagonal", "full_matched"}:
                raise ValueError("gmi_receiver_mode must be 'diagonal' or 'full_matched'")
            if value != self.gmi_receiver_mode:
                self.gmi_receiver_mode = value
                gmi_config_changed = True
        if gmi_catalogue_cap is not None:
            value = int(gmi_catalogue_cap)
            if value not in {1, 4, 16, 25, 36, 49, 64}:
                raise ValueError("gmi_catalogue_cap must be one of 1, 4, 16, 25, 36, 49, 64")
            if value != self.gmi_catalogue_cap:
                self.gmi_catalogue_cap = value
                gmi_config_changed = True
        if gmi_robustness_profile is not None:
            value = str(gmi_robustness_profile).strip().lower()
            RobustnessProfile.named(value)
            if value != self.gmi_robustness_profile:
                self.gmi_robustness_profile = value
                gmi_config_changed = True

        # Channel settings. Every mode traverses USRP RF; optional TDL stages either
        # run after RX or are pre-rendered before TX. Any change invalidates CSI.
        new_channel_mode = None
        if software_channel_model is not None or channel_mode is not None:
            self._channel_mode_note = ""
        if software_channel_model is not None:
            new_channel_mode = self._normalize_channel_mode(software_channel_model)
        elif channel_mode is not None:
            new_channel_mode = self._normalize_channel_mode(channel_mode)
        if getattr(self, "_channel_mode_note", ""):
            self._debug("WARN", self._channel_mode_note)
        if new_channel_mode is not None and new_channel_mode != self.channel_mode:
            old_channel_mode = str(self.channel_mode)
            self.channel_mode = new_channel_mode
            rebuild_top_block = True
            rebuild_waveform = True  # channel direction can change whether TX is TDL-pre-rendered
            self._clear_channel_cache()
            self._debug("INFO", f"channel_mode changed: {old_channel_mode} -> {self.channel_mode}; TX waveform/graph will be refreshed")

        if tdl_rms_delay_spread_ns is not None:
            v = float(max(0.0, float(tdl_rms_delay_spread_ns)))
            if v != self.tdl_rms_delay_spread_ns:
                self.tdl_rms_delay_spread_ns = v
                _mark_tdl_parameter_changed(clear_cache=True)
        if tdl_doppler_hz is not None:
            v = float(tdl_doppler_hz)
            if v != self.tdl_doppler_hz:
                self.tdl_doppler_hz = v
                _mark_tdl_parameter_changed(clear_cache=True)
        if tdl_doppler_spread_hz is not None:
            v = float(max(0.0, float(tdl_doppler_spread_hz)))
            if v != self.tdl_doppler_spread_hz:
                self.tdl_doppler_spread_hz = v
                _mark_tdl_parameter_changed(clear_cache=True)
        if tdl_snr_db is not None:
            v = float(tdl_snr_db)
            if v != self.tdl_snr_db:
                self.tdl_snr_db = v
                # SNR does not change deterministic CSI, but it does change the
                # active software channel if one is present.  In RF-only mode it
                # is only a stored value for the next software-TDL run.
                _mark_tdl_parameter_changed(clear_cache=False)
        if tdl_seed is not None:
            v = int(tdl_seed) & 0xFFFFFFFF
            if v != self.tdl_seed:
                self.tdl_seed = v
                _mark_tdl_parameter_changed(clear_cache=True)
        if tdl_normalize_power is not None:
            v = bool(tdl_normalize_power)
            if v != self.tdl_normalize_power:
                self.tdl_normalize_power = v
                _mark_tdl_parameter_changed(clear_cache=True)
        if tdl_param_num_sinusoids is not None:
            v = int(max(4, min(int(tdl_param_num_sinusoids), 64)))
            if v != self.tdl_param_num_sinusoids:
                self.tdl_param_num_sinusoids = v
                _mark_tdl_parameter_changed(clear_cache=True)
        if tdl_param_max_paths is not None:
            v = int(max(1, min(int(tdl_param_max_paths), 512)))
            if v != self.tdl_param_max_paths:
                self.tdl_param_max_paths = v
                self._clear_channel_cache()
        if tdl_param_ridge is not None:
            v = float(max(0.0, float(tdl_param_ridge)))
            if v != self.tdl_param_ridge:
                self.tdl_param_ridge = v
        if tdl_param_prune_db is not None:
            v = float(min(0.0, float(tdl_param_prune_db)))
            if v != self.tdl_param_prune_db:
                self.tdl_param_prune_db = v

        if rebuild_top_block and self._tdl_before_rf_enabled():
            # TDL->RF uses an RF-only live TX graph; TDL changes must regenerate
            # the pre-rendered TX vector as well as rebuild the RX graph.
            rebuild_waveform = True

        self._estimator_auto_note = ""
        if self._guard_estimator_for_software_tdl():
            rebuild_waveform = True
            rebuild_top_block = True
            self._clear_channel_cache()

        if tdl_live_reconfigure and not rebuild_waveform and not rebuild_top_block:
            block = getattr(self, "_tdl_channel_block", None)
            if block is not None and hasattr(block, "configure_channel"):
                block.configure_channel(
                    sample_rate=self.sample_rate,
                    model=self._tdl_model_for_current_mode(),
                    rms_delay_spread_ns=self.tdl_rms_delay_spread_ns,
                    doppler_hz=self.tdl_doppler_hz,
                    doppler_spread_hz=self.tdl_doppler_spread_hz,
                    snr_db=self.tdl_snr_db,
                    seed=self.tdl_seed,
                    normalize_power=self.tdl_normalize_power,
                    num_sinusoids=self.tdl_param_num_sinusoids,
                )
                self._clear_channel_cache()
                self._reset_rx_runtime_state(reason="tdl_live_reconfigure", reset_counters=False)
                if self._running:
                    self._arm_startup_settle()
                self._debug("INFO",
                            f"live software TDL channel updated without UHD rebuild: "
                            f"mode={self.channel_mode}, DS={self.tdl_rms_delay_spread_ns:.1f}ns, "
                            f"fd={self.tdl_doppler_hz:.1f}Hz, spread={self.tdl_doppler_spread_hz:.1f}Hz, "
                            f"TDL_injected_SNR={self.tdl_snr_db:.1f}dB")
            elif self._tdl_after_rf_enabled():
                if self._running:
                    raise RuntimeError("Cannot live-update RF->TDL block because the TDL block is unavailable; stop first.")
                rebuild_top_block = True

        if tdl_metadata_only_changed and not (rebuild_waveform or rebuild_top_block or tdl_live_reconfigure):
            self._debug("INFO",
                        f"TDL parameter recorded for future software-channel use only: "
                        f"channel_mode={self.channel_mode}, TDL_injected_SNR={self.tdl_snr_db:.1f}dB; "
                        "active RF-only graph/waveform left unchanged")

        adaptive_context_after = self._alpha_beta_adaptation_context_key()
        if adaptive_context_after != adaptive_context_before:
            self._invalidate_alpha_beta_adaptation(reason="objective_context_changed", cooldown=False)

        tx_text_changed = (tx_text is not None and str(tx_text) != self._tx_text)
        if rebuild_waveform or tx_text_changed:
            self._debug("INFO",
                        f"configure() applying changes: "
                        f"M={self.M} N={self.N} CP={self.cp_len} alpha={self.alpha:.3f} beta={self.beta:.3f} "
                        f"mod={self.mod_order} eq={self.equalizer} coding={self._coding_summary()} estimator={self.channel_estimator} "
                        f"H_once={self.full_htf_once}, H_update_legacy={self.full_htf_update_interval_frames}, "
                        f"channel_mode={self.channel_mode}, process_interval={self.process_interval_sec*1000:.0f}ms, tx_text_len="
                        f"{len(self._tx_text) if tx_text is None else len(str(tx_text))} bytes")
            self._gamma_cache.clear()
            self._recompute_strict_frame_timing()
            self._rebuild_pilot_matrices()
            self._clear_channel_cache()
            self._buffer_keep = max(262144, 8 * self.frame_len)
            with self._lock:
                self._tx_buffer = _SampleRing(self._buffer_keep)
                self._rx_buffer = _SampleRing(self._buffer_keep)
                self._rx_probe_last_fp = None
                self._rx_probe_total_est = 0
                self._rx_probe_reanchor_pending = True
                self._rx_probe_continuity = "unknown"
                self._rx_probe_continuity_reason = "top block rebuilt"
                self._rx_probe_last_update_wall = 0.0
                self._rx_probe_last_abs_est = 0
                self._rx_probe_last_delta = 0
                self._rx_probe_last_vector_size = 0
                self._rx_probe_generation = 0
                self._rx_acquisition_epoch = 0
                self._rx_probe_stale_count = 0
                self._tx_preview_start_t = time.time()
            if getattr(self, "_estimator_auto_note", ""):
                self._debug("WARN", self._estimator_auto_note)
            self._set_tx_text_internal(self._tx_text if tx_text is None else str(tx_text))
            self._tx_buffer.write(self._tx_waveform.astype(np.complex64, copy=False))
            # Always sync the new waveform to the GNU Radio vector source, even
            # while stopped, so the next start cannot replay stale samples.
            self._sync_waveform_to_top_block()
            if self._running:
                self._arm_live_transition()
            self._debug("INFO", self._format_link_limit_summary())

        if rebuild_top_block and not self._running:
            self._debug("INFO",
                        f"configure() rebuilding top_block for path={self.channel_mode}, device_type={self.device_type}, "
                        f"TDL_DS={self.tdl_rms_delay_spread_ns:.1f}ns, fd={self.tdl_doppler_hz:.1f}Hz, "
                        f"spread={self.tdl_doppler_spread_hz:.1f}Hz, TDL_injected_SNR={self.tdl_snr_db:.1f}dB")
            self._usrp_args = self._build_device_args()
            if self._runtime_available:
                self._build_top_block()
                self._debug("INFO", self._format_link_limit_summary())
            else:
                # Keep offline configuration deterministic.  The updated
                # waveform/configuration is retained and the flowgraph is
                # rebuilt automatically once a live runtime is installed.
                self._needs_top_block_rebuild = True
                self._last_error = self._runtime_unavailable_message()
                self._debug("WARN", f"configure(): top_block rebuild deferred; {self._last_error}")
        elif gain_step_live and bool(getattr(self, "_running", False)):
            # The live gain was already pushed to the USRP above, so the probe
            # ring still holds samples from the previous link level.  Drop the
            # next fresh vectors and the smoothed CSI instead of letting frames
            # that span the gain step reach CRC, the EVM average or A/B proof.
            self._arm_live_transition()
            with self._lock:
                self._diag_csi_smooth = None

        if gmi_config_changed or rebuild_waveform:
            self._rebuild_gmi_controller()

    # =========================================================
    # Runtime
    # =========================================================
    def start(self):
        tb_tx = getattr(self, "_tb_tx", None)
        tb_rx = getattr(self, "_tb_rx", None)
        if tb_tx is None or tb_rx is None:
            if not bool(getattr(self, "_runtime_available", False)):
                raise RuntimeError(self._runtime_unavailable_message())
            raise RuntimeError("top_block not built")
        if self._running:
            self._debug("WARN", "start() called but already running; ignored")
            return
        if self._status in {"stopping", "stop_failed"}:
            raise RuntimeError("上一次 FDIDM 停止尚未完成，请先重试停止")
        if self._monitor_thread is not None:
            if self._monitor_thread.is_alive():
                raise RuntimeError("上一次 FDIDM 监控线程尚未退出，不能重新启动")
            self._monitor_thread = None
        if self._needs_top_block_rebuild:
            self._debug("INFO", "start(): applying queued top_block rebuild before launch")
            try:
                self._build_top_block()
                self._needs_top_block_rebuild = False
            except Exception as e:
                self._debug("ERROR", f"start(): queued rebuild failed: {type(e).__name__}: {e}")
                raise
        self._run_id = int(getattr(self, "_run_id", 0)) + 1
        self._invalidate_alpha_beta_adaptation(reason=f"start_run_{self._run_id}", cooldown=False)
        if self.gmi_adaptive_enable and self._gmi_controller is not None:
            self._gmi_controller.start()
        self._reset_rx_runtime_state(reason=f"start_run_{self._run_id}", reset_counters=True)
        if bool(getattr(self, "enable_realtime_scheduling", True)):
            try:
                rt = self._gr.enable_realtime_scheduling()
                self._debug("INFO", f"start(): GNU Radio realtime scheduling request returned {rt}")
            except Exception as e:
                self._debug("WARN", f"start(): realtime scheduling unavailable: {type(e).__name__}: {e}")
        self._debug("INFO",
                    f"start(): launching top_block, TX waveform len={self._tx_waveform.size}, "
                    f"base_cycle={self._tx_base_cycle_len}, repeats={self._tx_uhd_repeats}, "
                    f"frame_len={self.frame_len}, alpha={self.alpha:.3f}, beta={self.beta:.3f}, "
                    f"mod={self.mod_order}, eq={self.equalizer}, Fs={self.sample_rate:.0f} Hz, "
                    f"coding={self._coding_summary()}, H_once={self.full_htf_once}, channel_mode={self.channel_mode}, "
                    f"RF={self.carrier_freq / 1e6:.3f}MHz, TX/RX gain={self.tx_gain:.1f}/{self.rx_gain:.1f}dB, "
                    f"ant={self.tx_antenna}->{self.rx_antenna}, "
                    f"tdl_prerender={self._tx_tdl_prerendered}, "
                    f"TDL_fd={self.tdl_doppler_hz:.1f} Hz")
        # Start the receive drain first so the loopback is captured from the
        # first transmitted sample, then start the transmitter.
        tb_rx.start()
        tb_tx.start()
        self._debug("INFO", "start(): TX and RX graphs running")
        self._tx_preview_start_t = time.time()
        self._rx_probe_start_t = time.time()
        self._rx_probe_reanchor_pending = True
        self._arm_startup_settle()
        self._last_process_t = 0.0
        self._rx_probe_total_est = 0
        self._rx_probe_last_fp = None
        self._rx_probe_continuity = "unknown"
        self._rx_probe_continuity_reason = "run started"
        self._rx_probe_last_update_wall = 0.0
        self._rx_probe_last_abs_est = 0
        self._rx_probe_last_delta = 0
        self._rx_probe_last_vector_size = 0
        self._rx_probe_generation = 0
        self._rx_acquisition_epoch = 0
        self._rx_probe_stale_count = 0
        self._running = True
        self._status = "running"
        self._monitor_stop.clear()
        self._monitor_cycles = 0
        self._monitor_last_log_t = time.time()
        self._monitor_thread = threading.Thread(target=self._monitor_worker, daemon=True)
        self._monitor_thread.start()
        self._debug("INFO", "start(): monitor thread launched")

    def stop(self):
        monitor_alive = self._monitor_thread is not None and self._monitor_thread.is_alive()
        if not self._running and not monitor_alive and self._status not in {"stopping", "stop_failed"}:
            self._debug("INFO", "stop() called but not running; ignored")
            return
        self._status = "stopping"
        self._debug("INFO",
                    f"stop(): tearing down, frames_processed={self._frames_processed}, "
                    f"frames_decode_ok={self._frames_decode_ok}, rx_samples_seen={self._rx_samples_seen}")
        self._invalidate_alpha_beta_adaptation(reason="hardware_stop", cooldown=False)
        if self._gmi_controller is not None:
            self._gmi_controller.stop(timeout=2.0)
        # Order is important: stop the monitor before tearing down the GR sinks,
        # otherwise the monitor can call .data() on a half-destructed vector sink.
        self._monitor_stop.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=3.0)
            if self._monitor_thread.is_alive():
                self._debug("WARN", "stop(): monitor thread did not exit within 3 s")
                # The monitor can still access the RX sink. Keep every handle
                # until it has exited, and let the UI block release/restart.
                raise TimeoutError("FDIDM 监控线程未在 3 秒内退出，请稍后重试停止")
            self._monitor_thread = None
        # Stop the transmitter first so nothing is radiated while the receive
        # graph is being torn down.
        stopped_graphs = []
        for graph_name, graph in (("TX", getattr(self, "_tb_tx", None)),
                                  ("RX", getattr(self, "_tb_rx", None)),
                                  ("legacy", getattr(self, "_tb", None))):
            if graph is None or any(graph is stopped for stopped in stopped_graphs):
                continue
            stopped_graphs.append(graph)
            try:
                graph.stop()
                graph.wait()
            except Exception as e:
                self._status = "stop_failed"
                self._debug("ERROR", f"{graph_name} top_block stop error: {type(e).__name__}: {e}")
                # In particular, never tear RX down while TX shutdown failed.
                # Keep graph references and the busy flag for an explicit retry.
                raise RuntimeError(f"FDIDM {graph_name} 停止失败，请重试停止：{e}") from e
        # Give UHD a moment to actually release the USB endpoint before any restart.
        time.sleep(0.25)
        self._running = False
        self._status = "stopped"
        self._debug("INFO", "stop(): backend stopped cleanly")

    def wait(self, timeout: Optional[float] = 2.0):
        monitor_thread = self._monitor_thread
        if monitor_thread is not None:
            if monitor_thread.is_alive():
                monitor_thread.join(timeout=timeout)
            if monitor_thread.is_alive():
                raise TimeoutError("FDIDM 监控线程仍未退出，请稍后重试停止")
            self._monitor_thread = None

    def _read_rx_probe_window(self, desired_len: int) -> tuple[np.ndarray, int, int, int]:
        """Read the latest contiguous RX window.

        Returns (rx_window, abs_seen_est, rx_buf_size, newly_seen_est).
        In probe_signal_vc mode, abs_seen is wall-clock based because the C++
        probe intentionally does not expose a cumulative sample counter.  This
        is enough for de-duplicating frame attempts and for rate display; the
        actual samples used for decoding come from the probe vector.
        """
        desired_len = int(max(1, desired_len))
        if self._rx_probe is not None and self._rx_probe_mode == "probe_signal_vc":
            try:
                vec = np.asarray(self._rx_probe.level(), dtype=np.complex64).reshape(-1)
            except Exception as e:
                self._debug("WARN", f"rx_probe.level() failed: {type(e).__name__}: {e}")
                return np.zeros(0, dtype=np.complex64), int(self._rx_samples_seen), 0, 0
            if vec.size <= 0:
                return np.zeros(0, dtype=np.complex64), int(self._rx_samples_seen), 0, 0
            if vec.size > desired_len:
                vec = vec[-desired_len:].copy()
            else:
                vec = vec.copy()
            # Avoid reprocessing the same C++ probe vector multiple times when
            # the UI/monitor polls faster than stream_to_vector produces a new
            # block.  The actual RF waveform is noisy, so a small sampled CRC
            # is enough to detect genuine updates without hashing megabytes.
            sample_count = int(min(32, vec.size))
            fp_idx = np.linspace(0, vec.size - 1, sample_count, dtype=np.int64)
            fp = (int(vec.size), int(zlib.crc32(vec[fp_idx].tobytes()) & 0xFFFFFFFF))
            if fp == self._rx_probe_last_fp:
                self._rx_probe_continuity = "stale"
                self._rx_probe_continuity_reason = "probe fingerprint unchanged"
                self._rx_probe_stale_count = int(getattr(self, "_rx_probe_stale_count", 0)) + 1
                return vec, int(self._rx_samples_seen), int(vec.size), 0
            self._rx_probe_last_fp = fp
            now = time.time()
            if bool(getattr(self, "_rx_probe_reanchor_pending", False)):
                self._rx_probe_start_t = now
                self._rx_probe_reanchor_pending = False
                self._rx_acquisition_epoch = int(getattr(self, "_rx_acquisition_epoch", 0)) + 1
                self._rx_probe_continuity = "unknown"
                self._rx_probe_continuity_reason = "probe vector has no monotonic sample metadata"
                self._rx_probe_last_update_wall = now
                self._rx_probe_last_vector_size = int(vec.size)
                self._rx_probe_last_delta = int(vec.size)
                self._rx_probe_generation = int(getattr(self, "_rx_probe_generation", 0)) + 1
                abs_est = max(1, int(vec.size))
                # A re-anchor starts a new wall-clock sample epoch, so an
                # absolute frame index recorded in the previous epoch is not
                # comparable any more.  Leaving it in place made every
                # candidate look "already processed" until the new estimate
                # climbed back to the stale value - several seconds of a deaf
                # receiver after each live waveform swap or gain change.
                self._last_processed_abs_start = -10 ** 18
                # Keep the first estimated endpoint explicit.  Without this
                # assignment a fresh vector reports a valid ``abs_seen`` to
                # the monitor but leaves the public continuity metadata at
                # zero until the next poll.
                self._rx_probe_last_abs_est = int(abs_est)
                return vec, abs_est, int(vec.size), int(vec.size)
            if self._rx_probe_start_t <= 0.0:
                self._rx_probe_start_t = now
            abs_est = int(max(0.0, (now - self._rx_probe_start_t) * max(self.sample_rate, 1.0)))
            if abs_est <= int(self._rx_samples_seen):
                abs_est = int(self._rx_samples_seen) + max(1, int(vec.size))
            newly = int(max(0, abs_est - int(self._rx_samples_seen)))
            previous_size = int(getattr(self, "_rx_probe_last_vector_size", 0))
            self._rx_probe_last_delta = int(newly)
            self._rx_probe_last_update_wall = now
            self._rx_probe_last_vector_size = int(vec.size)
            self._rx_probe_last_abs_est = int(abs_est)
            self._rx_probe_generation = int(getattr(self, "_rx_probe_generation", 0)) + 1
            if newly <= 0:
                self._rx_probe_continuity = "stale"
                self._rx_probe_continuity_reason = "non-advancing wall-clock sample estimate"
            else:
                self._rx_probe_continuity = "contiguous"
                self._rx_probe_continuity_reason = (
                    f"fresh contiguous probe block; estimated advance {newly}, prior vector {previous_size}"
                )
            return vec, abs_est, int(vec.size), newly

        vec, total, count = self._rx_buffer.read_latest(desired_len)
        newly = int(max(0, int(total) - int(self._rx_samples_seen)))
        now = time.time()
        self._rx_probe_last_delta = int(newly)
        self._rx_probe_last_vector_size = int(count)
        self._rx_probe_generation = int(getattr(self, "_rx_probe_generation", 0)) + (1 if newly > 0 else 0)
        if newly <= 0:
            self._rx_probe_continuity = "stale"
            self._rx_probe_continuity_reason = "fallback ring has no new samples"
            self._rx_probe_stale_count = int(getattr(self, "_rx_probe_stale_count", 0)) + 1
        elif int(getattr(self, "_rx_samples_seen", 0)) <= 0:
            # The fallback ring owns a monotonic cumulative sample counter.
            # Its first positive advancement is therefore a real contiguous
            # update even though the stream origin is not known.
            self._rx_probe_continuity = "contiguous"
            self._rx_probe_continuity_reason = "fallback ring cumulative count established"
        else:
            self._rx_probe_continuity = "contiguous"
            self._rx_probe_continuity_reason = f"fallback ring cumulative count advanced by {newly}"
        self._rx_probe_last_update_wall = now if newly > 0 else float(getattr(self, "_rx_probe_last_update_wall", 0.0))
        self._rx_probe_last_abs_est = int(total)
        return vec, int(total), int(count), newly

    def _monitor_worker(self):
        process_window_len = min(
            self._buffer_keep,
            max(3 * (self.frame_len + self.inter_frame_guard_len), 8192),
        )
        # A healthy probe update is close to the amount of data produced during
        # one monitor period.  Multi-hundred-thousand jumps indicate that UHD
        # dropped/queued data (or that the probe clock was re-anchored); those
        # windows must not enter synchronization/CSI estimation.
        self._rx_overflow_threshold = int(max(
            4 * process_window_len,
            max(self.sample_rate, 1.0) * max(self.update_period * 4.0, 0.20),
        ))
        self._debug("INFO",
                    f"monitor: started, process_window_len={process_window_len}, "
                    f"buffer_keep={self._buffer_keep}, update_period={self.update_period * 1000:.0f} ms")
        while not self._monitor_stop.is_set():
            try:
                self._monitor_cycles += 1
                swap_generation = int(getattr(self, "_tx_swap_generation", 0))
                rx_window, abs_seen, rx_buf_size, rx_data_size = self._read_rx_probe_window(process_window_len)
                tx_data = self.get_tx_waveform_preview(min(8192, max(1, self._tx_waveform.size)))
                now = time.time()
                rx_recent = rx_window[-8192:].astype(np.complex64, copy=True)
                if rx_recent.size:
                    rx_input_rms = float(np.sqrt(np.mean(np.abs(rx_recent.astype(np.complex128)) ** 2)))
                    rx_input_peak = float(np.max(np.abs(rx_recent)))
                else:
                    rx_input_rms = float("nan")
                    rx_input_peak = float("nan")
                with self._lock:
                    self._rx_samples_seen = int(abs_seen)
                    self._latest_rx_samples = rx_recent
                    self._rx_input_rms = rx_input_rms
                    self._rx_input_peak = rx_input_peak
                    self._latest_tx_samples = tx_data[-8192:].astype(np.complex64, copy=True)
                    self._rx_last_new_samples = int(rx_data_size)
                    self._rx_latest_window_len = int(rx_window.size)
                    if rx_data_size > 0:
                        self._rx_stream_updates = int(getattr(self, "_rx_stream_updates", 0)) + 1
                        self._rx_last_update_wall = now
                        self._rx_spectrum_stale = False
                        self._rx_spectrum_stale_sec = 0.0
                    else:
                        self._rx_spectrum_stale = True
                        if self._rx_last_update_wall > 0.0:
                            self._rx_spectrum_stale_sec = float(now - self._rx_last_update_wall)
                        else:
                            self._rx_spectrum_stale_sec = float("inf")
                    tx_buf_size = len(self._tx_buffer)
                    continuity = str(getattr(self, "_rx_probe_continuity", "unknown"))
                    continuity_reason = str(getattr(self, "_rx_probe_continuity_reason", ""))
                # A probe vector without proven continuity cannot seed timing or
                # CSI.  Gap vectors remain useful as explicitly non-comparable
                # diagnostics; stale/unknown vectors are not processed again.
                if self._rx_probe_mode == "probe_signal_vc":
                    if continuity == "stale":
                        self._last_process_t = now
                        if self._monitor_stop.wait(timeout=max(self.update_period, 0.03)):
                            break
                        continue
                    if continuity == "unknown":
                        self._debug("DEBUG", f"probe continuity unknown; dropping vector: {continuity_reason}")
                        self._last_process_t = now
                        if self._monitor_stop.wait(timeout=max(self.update_period, 0.03)):
                            break
                        continue
                discontinuity_window = bool(
                    (self._rx_probe_mode == "probe_signal_vc" and continuity == "gap")
                    or (
                        self._rx_probe_mode != "probe_signal_vc"
                        and rx_data_size > int(getattr(self, "_rx_overflow_threshold", 0))
                        and rx_data_size > max(4 * int(rx_window.size), 65536)
                    )
                )
                if discontinuity_window:
                    with self._lock:
                        if self._rx_probe_mode == "probe_signal_vc":
                            self._rx_processing_gap_count = int(getattr(self, "_rx_processing_gap_count", 0)) + 1
                            self._rx_last_processing_gap_samples = int(rx_data_size)
                            self._rx_processing_gap_reason = (
                                f"probe_delta={int(rx_data_size)} > threshold={int(self._rx_overflow_threshold)}"
                            )
                            discontinuity_kind = "RX processing/probe gap"
                            suppress_window = False
                        else:
                            self._rx_overflow_count = int(getattr(self, "_rx_overflow_count", 0)) + 1
                            self._rx_last_overflow_samples = int(rx_data_size)
                            self._rx_overflow_reason = (
                                f"rx_delta={int(rx_data_size)} > threshold={int(self._rx_overflow_threshold)}"
                            )
                            discontinuity_kind = "RX overflow/queue jump"
                            suppress_window = True
                    self._debug(
                        "WARN",
                        f"{discontinuity_kind}: new={int(rx_data_size)}, "
                        f"window={int(rx_window.size)}, threshold={int(self._rx_overflow_threshold)}; "
                        + ("discarding this window from decode/CSI" if suppress_window else
                           "latest probe vector is contiguous; decoding it but excluding the interval from evidence")
                        + " (the UHD console 'O' / 'overflows occurred' markers refer to this window)",
                    )
                    if suppress_window:
                        # The callback ring has already advanced. Continue
                        # draining and let the next contiguous window sync.
                        self._watchdog_alpha_beta_validation(
                            attempted=True,
                            reason="RX overflow/queue discontinuity",
                        )
                        self._last_process_t = now
                        if self._monitor_stop.wait(timeout=max(self.update_period, 0.03)):
                            break
                        continue
                # Heartbeat: log every ~2s so a static UI plot is easy to diagnose.
                if now - self._monitor_last_log_t > 2.0:
                    dt = now - self._monitor_last_log_t
                    rate = float(rx_data_size) / max(dt, 1e-6) if rx_data_size > 0 else 0.0
                    self._debug("INFO",
                                f"monitor heartbeat: cycle={self._monitor_cycles}, "
                                f"TX buf={tx_buf_size}, RX buf={rx_buf_size}, "
                                f"last_tx_chunk={tx_data.size}, last_rx_chunk={rx_data_size}, "
                                f"rx_seen_total={abs_seen}, last_rate~{rate / 1000:.1f} kS/s, "
                                f"RXrms={rx_input_rms:.3e}, RXpeak={rx_input_peak:.3e}, "
                                f"rx_mode={self._rx_probe_mode}, probe_len={self._rx_probe_len}, "
                                f"frames_processed={self._frames_processed}, "
                                f"frames_decode_ok={self._frames_decode_ok}")
                    self._monitor_last_log_t = now
                settling = self._in_startup_settle(rx_data_size)
                if settling and rx_data_size > 0:
                    self._last_process_t = now
                    if self._monitor_cycles <= 8 or now - self._monitor_last_log_t > 1.0:
                        self._debug("DEBUG",
                                    f"startup settle: dropping RX vector, new={rx_data_size}, "
                                    f"remaining_windows={int(getattr(self, '_rx_settle_windows_remaining', 0))}, "
                                    f"time_left={max(0.0, float(getattr(self, '_rx_settle_until_wall', 0.0)) - now):.3f}s")
                if (not settling) and rx_data_size > 0 and rx_window.size >= self.frame_len:
                    if now - self._last_process_t >= float(self.process_interval_sec):
                        self._last_process_t = now
                        rx_window = rx_window[-process_window_len:]
                        # The TX waveform can change between reading the probe
                        # and decoding the window.  Such a window holds two
                        # waveforms, so it is dropped instead of being decoded:
                        # publishing it would put a garbage EVM/SER spike on the
                        # page and could leak into the adaptive A/B evidence.
                        if int(getattr(self, "_tx_swap_generation", 0)) != swap_generation:
                            self._debug(
                                "DEBUG",
                                "TX waveform changed while this RX window was in flight; "
                                "dropping the straddling window",
                            )
                            if self._monitor_stop.wait(timeout=max(self.update_period, 0.03)):
                                break
                            continue
                        frames_before = int(self._frames_processed)
                        try:
                            self._try_process_rx_window(
                                rx_window.astype(np.complex128), abs_seen,
                                processing_gap=bool(discontinuity_window),
                            )
                        except Exception as e:
                            self._debug("WARN", f"frame processing exception: {type(e).__name__}: {e}")
                        if int(self._frames_processed) == frames_before:
                            self._watchdog_alpha_beta_validation(
                                attempted=True,
                                reason=str(getattr(self, "last_bad_reason", "frame processing produced no evidence")),
                            )
                # Enforce the wall-clock deadline even while the RX stream is
                # temporarily silent or the monitor is between decode attempts.
                self._watchdog_alpha_beta_validation(attempted=False)
                # Wake periodically; respond to stop quickly via Event.wait
                if self._monitor_stop.wait(timeout=max(self.update_period, 0.03)):
                    break
            except Exception as e:
                self._debug("ERROR", f"monitor cycle exception: {type(e).__name__}: {e}")
                if self._monitor_stop.wait(timeout=0.2):
                    break
        self._debug("INFO", f"monitor: exited after {self._monitor_cycles} cycles")

    def _try_process_rx_window(
        self, rx_window: np.ndarray, abs_seen: int, *, processing_gap: bool = False
    ):
        # DSP on real RF captures legitimately produces denormal underflow (tiny
        # values from FFT tails / phasor exponentials) and, on an ill-conditioned
        # channel, transient overflow before the equalizer output is sanitized.
        # These are numerically harmless here - correctness is enforced by the
        # explicit magnitude floors/clamps in the estimators and equalizers - so
        # silence the spurious NumPy warnings around the whole receive pipeline.
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            return self._try_process_rx_window_impl(
                rx_window, abs_seen, processing_gap=processing_gap
            )

    def _try_process_rx_window_impl(
        self, rx_window: np.ndarray, abs_seen: int, *, processing_gap: bool = False
    ):
        known_cfo = self._software_known_cfo_for_current_mode()
        sync_rx = np.asarray(rx_window, dtype=np.complex128)
        if known_cfo is not None and abs(float(known_cfo)) > 1e-12:
            n_sync = np.arange(sync_rx.size, dtype=np.float64)
            sync_rx = sync_rx * np.exp(-1j * 2.0 * np.pi * float(known_cfo) * n_sync / max(self.sample_rate, 1e-12))

        metric = self._sync_metric(sync_rx)
        if metric.size <= 1:
            self._debug("DEBUG", f"sync_metric too short: size={metric.size}, rx_window={rx_window.size}")
            return
        max_metric = float(np.max(metric))
        with self._lock:
            self.last_sync_metric = max_metric

        # Let the peak finder scale its bounded candidate budget with the
        # actual RX window.  A fixed three-candidate cap silently drops valid
        # frames when a probe vector spans several repeated cycles.
        peaks = self._find_sync_peaks(metric, max_candidates=None)
        if not peaks:
            with self._lock:
                # No candidate means there is no current decode result.  Clear
                # legacy aliases as well, otherwise the UI can display the
                # previous frame's CRC/match count beside ``symbol_quality=none``.
                self._decode_ok = False
                self._match_bytes = 0
                self.last_frame_ok = False
                self.last_crc_ok = False
                self.last_symbol_quality = "none"
                self.last_effectively_ok = False
                self.last_preamble_reliable = False
                self.last_evm_instant_percent = float("nan")
                self.last_bad_reason = f"sync_peak_not_found({max_metric:.3f})"
            self._rx_tracking_failures = int(getattr(self, "_rx_tracking_failures", 0)) + 1
            if self._rx_tracking_failures >= 2:
                self._rx_tracking_locked = False
                self._cfo_smooth_hz = float("nan")
            cfo_note = "" if known_cfo is None else f", knownCFO={float(known_cfo):.1f}Hz"
            self._debug("DEBUG",
                        f"no sync peak above threshold: max_metric={max_metric:.3f}, "
                        f"threshold={self.sync_metric_threshold:.3f}, rx_window={rx_window.size}{cfo_note}")
            return

        self._debug("DEBUG",
                    f"sync peaks found: count={len(peaks)}, max_metric={max_metric:.3f}, "
                    f"first_peak_idx={peaks[0]}, peaks={peaks}")

        best = None
        attempts = 0
        max_refined_score = float("nan")
        rejected_by_preamble = 0
        for coarse in peaks:
            attempts += 1
            sync_start, cfo_scan_hz, cfo_scan_score, cfo_alias_hz = self._refine_sync_and_cfo(
                sync_rx, coarse, search_radius=max(16, self.M // 2)
            )
            if not np.isfinite(max_refined_score) or float(cfo_scan_score) > max_refined_score:
                max_refined_score = float(cfo_scan_score)
            if not self._refined_preamble_is_reliable(cfo_scan_score):
                rejected_by_preamble += 1
                self._preamble_reject_count = int(getattr(self, "_preamble_reject_count", 0)) + 1
                self._debug(
                    "DEBUG",
                    f"peak rejected: known-preamble score={float(cfo_scan_score):.3f} "
                    f"below {self.preamble_refine_min_score:.3f} (coarse={coarse}, sync_start={sync_start})",
                )
                continue
            frame_start = sync_start - self.pre_guard_len
            frame_end = frame_start + self.frame_len
            if frame_start < 0 or frame_end > rx_window.size:
                self._debug("DEBUG",
                            f"peak rejected: sync_start={sync_start}, frame[{frame_start}:{frame_end}] "
                            f"out of rx_window[0:{rx_window.size}]")
                continue
            abs_frame_start = abs_seen - rx_window.size + frame_start
            if abs_frame_start <= self._last_processed_abs_start + self.frame_len // 2:
                self._debug("DEBUG",
                            f"peak rejected: already processed near abs_frame_start={abs_frame_start} "
                            f"(last_processed={self._last_processed_abs_start})")
                continue

            cfo_hz_preamble = float(cfo_scan_hz)
            cfo_known = self._software_known_cfo_for_current_mode()
            if cfo_known is not None:
                cfo_hz = float(cfo_known)
                cfo_source = "software_known_common_doppler"
            else:
                cfo_hz = float(cfo_hz_preamble)
                cfo_source = "preamble_scan" if abs(float(cfo_scan_hz) - float(cfo_alias_hz)) > 0.5 else "preamble"
            # Reject implausible oscillator jumps unless the preamble match is
            # exceptionally strong. This prevents a noisy alias from poisoning
            # tracking and equalizer phase on the next frame.
            last_good = float(getattr(self, "_last_good_cfo_hz", float("nan")))
            jump_guard = float(getattr(self, "cfo_scan_jump_guard_hz", 12000.0))
            if (cfo_source.startswith("preamble") and np.isfinite(last_good)
                    and abs(cfo_hz - last_good) > jump_guard
                    and float(cfo_scan_score) < 0.85):
                self._debug("DEBUG", f"candidate rejected: CFO jump {cfo_hz-last_good:.1f} Hz exceeds {jump_guard:.1f} Hz")
                continue
            frame_raw = rx_window[frame_start:frame_end].copy()
            t_idx = np.arange(frame_raw.size, dtype=np.float64)
            frame = frame_raw * np.exp(-1j * 2.0 * np.pi * cfo_hz * t_idx / max(self.sample_rate, 1e-12))

            pilot_samples = frame[self._off_pilot:self._off_data]
            data_samples = frame[self._off_data:self._off_end]
            if pilot_samples.size != self.pilot_frame_len or data_samples.size != self.data_frame_len:
                self._debug("WARN",
                            f"frame segment size mismatch: pilot={pilot_samples.size}/"
                            f"{self.pilot_frame_len}, data={data_samples.size}/{self.data_frame_len}")
                continue

            # Residual CFO refinement is meaningful for the one-frame diagonal pilot.
            # In full-H_TF mode, the MN probe frames are different basis vectors, so
            # a consecutive-symbol phase ratio would be invalid; rely on the sync CFO.
            res_cfo = 0.0
            if (not self.use_full_htf) and (not self.use_tdl_param_htf):
                # The single-pilot residual CFO estimator assumes a nearly diagonal
                # TF channel. It is useful for diag-TF hardware sanity checks, but
                # it can be biased under TDL multipath/Doppler.  In tdl_param mode
                # the repeated preamble CFO correction is used and the path model
                # handles the remaining TF coupling.
                res_cfo = self._estimate_residual_cfo_from_pilot(pilot_samples)
                if bool(getattr(self, "last_residual_cfo_accepted", False)) and abs(res_cfo) > 0.0:
                    t_idx2 = np.arange(frame.size, dtype=np.float64)
                    frame = frame * np.exp(-1j * 2.0 * np.pi * res_cfo * t_idx2 / max(self.sample_rate, 1e-12))
                    pilot_samples = frame[self._off_pilot:self._off_data]
                    data_samples = frame[self._off_data:self._off_end]
                cfo_hz = cfo_hz + res_cfo

            # Smooth against the last *accepted* frame only.  A candidate may
            # pass preamble correlation yet fail payload/quality checks; it
            # must not overwrite the tracking state before that decision.
            if np.isfinite(cfo_hz):
                cfo_frame_value = float(cfo_hz)
                cfo_weight = 0.2
                prev_cfo = float(getattr(self, "_cfo_smooth_hz", float("nan")))
                if np.isfinite(prev_cfo) and abs(float(cfo_hz) - prev_cfo) < max(1000.0, 0.1 * self.sample_rate):
                    cfo_hz = (1.0 - cfo_weight) * prev_cfo + cfo_weight * float(cfo_hz)
                if abs(float(cfo_hz) - cfo_frame_value) > 1e-9:
                    t_idx3 = np.arange(frame.size, dtype=np.float64)
                    frame = frame * np.exp(-1j * 2.0 * np.pi * (float(cfo_hz) - cfo_frame_value) * t_idx3 / max(self.sample_rate, 1e-12))
                    pilot_samples = frame[self._off_pilot:self._off_data]
                    data_samples = frame[self._off_data:self._off_end]

            htf_cache_refreshing = False
            # Sub-sample timing.  The integer frame position is chosen by
            # preamble correlation, but a bench RF link still leaves a
            # fraction of a sample that spreads energy across FDIDM cells.
            # The pilot is a known block, so its residual fraction is measured
            # directly and removed before channel estimation.
            frac_delay = FractionalDelayEstimate(float("nan"), 0, float("nan"), float("nan"), False)
            frac_delay_applied = False
            # The known pilot only matches the received pilot when the software
            # channel is absent or pre-rendered into the TX vector.  With a
            # post-RF TDL the reference is filtered by an unknown channel and
            # the measurement would follow multipath instead of timing.
            timing_reference_valid = not self._tdl_after_rf_enabled()
            if self.enable_fractional_timing and timing_reference_valid:
                try:
                    reference = self._tx_pilot_reference_samples()
                    if reference.size > 0 and reference.size == pilot_samples.size:
                        # The measurement only needs a short coherent window;
                        # capping it keeps the FFT cost independent of the
                        # pilot geometry.
                        window = int(min(reference.size, 8192))
                        measured = estimate_fractional_delay(
                            pilot_samples[:window], reference[:window],
                            half_taps=self.fractional_timing_half_taps,
                        )
                        if measured.reliable:
                            value = float(measured.fractional_samples)
                            previous = float(getattr(self, "_frac_delay_samples", float("nan")))
                            if np.isfinite(previous) and abs(value - previous) < 0.25:
                                value = 0.5 * previous + 0.5 * value
                            frac_delay = FractionalDelayEstimate(
                                delay_samples=value,
                                integer_lag=int(measured.integer_lag),
                                fractional_samples=value,
                                magnitude=float(measured.magnitude),
                                reliable=True,
                            )
                            self._frac_delay_samples = float(value)
                            self._frac_delay_magnitude = float(measured.magnitude)
                            correction = frac_delay.correction_samples(
                                self.fractional_timing_min_abs
                            )
                            if correction != 0.0:
                                frame = fractional_delay_correct(
                                    frame, correction, self.fractional_timing_half_taps
                                )
                                pilot_samples = frame[self._off_pilot:self._off_data]
                                data_samples = frame[self._off_data:self._off_end]
                                frac_delay_applied = True
                                self._frac_delay_applied = True
                                self._frac_delay_corrections += 1
                except Exception as exc:
                    self._debug(
                        "WARN",
                        f"fractional timing correction skipped: {type(exc).__name__}: {exc}",
                    )
            htf_candidate_cache = None
            candidate_pilot_fit = PilotFitMetrics()
            candidate_diag_csi = None
            try:
                if self.use_full_htf:
                    if self._should_refresh_full_htf():
                        h_tf_est, leakage = self._estimate_htf_full_from_pilot(pilot_samples)
                        # Each sync peak needs its own CSI. Prepare the expensive
                        # cross-domain products locally; do not make this estimate
                        # visible to later candidates until selection and quality
                        # checks have completed.
                        htf_candidate_cache = self._prepare_full_htf_cache(h_tf_est, leakage)
                        htf_cache_refreshing = True
                        h_tf_est = htf_candidate_cache["htf"]
                        h_abs = np.abs(h_tf_est)
                        nz_abs = h_abs[h_abs > 1e-12]
                        if nz_abs.size == 0:
                            nz_abs = np.array([0.0])
                        self._debug("INFO",
                                    f"FULL H_TF tentative update: order={self.full_htf_order}, "
                                    f"estimate_count={self._full_htf_estimates + 1}, reuse_interval={self.full_htf_update_interval_frames}, "
                                    f"|H|_mean={float(np.mean(nz_abs)):.4f}, |H|_min={float(nz_abs.min()):.4e}, "
                                    f"|H|_max={float(nz_abs.max()):.4e}, offdiag_energy={leakage:.3e}, "
                                    f"cond_proxy={htf_candidate_cache['cond']:.2e}")
                    else:
                        h_tf_est = self._cached_htf_full
                        leakage = float(self._cached_htf_leakage)
                elif self.use_tdl_param_htf:
                    # One dense pilot -> small TDL path-gain LS -> reconstructed H_TF.
                    # Re-estimated each frame to follow software TDL time variation.
                    h_tf_est, leakage = self._estimate_htf_tdl_param_from_pilot(pilot_samples)
                else:
                    h_tf_est, leakage, noise_var_cell, candidate_diag_csi = (
                        self._estimate_htf_diag_from_pilot(
                            pilot_samples, commit=False, return_csi=True
                        )
                    )
                    candidate_pilot_fit = self._last_pilot_fit_metrics
                    h_abs = np.abs(h_tf_est)
                    self._debug("DEBUG",
                                f"DIAG H_TF stats: |H|_mean={float(np.mean(h_abs)):.4f}, "
                                f"|H|_std={float(np.std(h_abs)):.4f}, "
                                f"|H|_min={float(h_abs.min()):.4f}, |H|_max={float(h_abs.max()):.4f}, "
                                f"dynamic_range={float(h_abs.max() / max(h_abs.min(), 1e-12)):.2e}, "
                                f"H_selectivity(std/mean|H|)={leakage:.3e}, alpha={self.alpha:.3f}, beta={self.beta:.3f}")
            except Exception as e:
                self._debug("WARN", f"pilot estimation failed: {type(e).__name__}: {e}")
                continue

            noise_var = self._estimate_noise_var_from_guard(frame)
            if not np.isfinite(noise_var):
                ref_power = float(np.mean(np.abs(h_tf_est) ** 2)) if np.size(h_tf_est) else 1.0
                noise_var = 0.01 * max(ref_power, 1e-12)
                self._debug("DEBUG", f"noise_var fallback: {noise_var:.3e} (guard sample missing)")
            # In diag mode the pilot residual gives a direct, reliable per-cell noise
            # variance for the MMSE load.  Prefer it over the guard-based estimate,
            # which can be unavailable or biased on short hardware captures.
            if (not self.use_full_htf) and (not self.use_tdl_param_htf):
                nvc = locals().get("noise_var_cell", float("nan"))
                if nvc is not None and np.isfinite(nvc):
                    noise_var = max(float(nvc), 1e-12)
                    self._debug("DEBUG", f"noise_var from pilot residual: {noise_var:.3e}")

            try:
                y_tf_data = self._wigner(data_samples)
            except Exception as e:
                self._debug("WARN", f"wigner failed: {type(e).__name__}: {e}")
                continue

            pre_eq_syms = self._pre_equalized_cross_observation(
                y_tf_data, phi=htf_candidate_cache["Phi"] if htf_candidate_cache is not None else None
            )
            tf_syms = np.asarray(y_tf_data, dtype=np.complex128).reshape(-1, order="F")
            if self.use_full_htf or self.use_tdl_param_htf:
                x_hat, cond_val, warning = self._equalize_data_full_htf(
                    y_tf_data, h_tf_est, noise_var, candidate_cache=htf_candidate_cache
                )
                if self.use_tdl_param_htf:
                    warning = (warning + ";" if warning else "") + f"tdl_param_fit_nmse={self._last_tdl_param_fit_nmse:.2e}"
            else:
                x_hat, cond_val, warning = self._equalize_data_diag(y_tf_data, h_tf_est, noise_var)
            rx_syms = x_hat.reshape(-1, order="F")
            ber, raw_bytes, rx_payload, rx_text, match_bytes, decode_ok, rx_syms_best, evm_inst = (
                self._recover_payload_from_symbols(rx_syms)
            )
            # Demodulation diagnostics are mutated by each trial; snapshot
            # them with this candidate so later, worse sync peaks cannot make
            # the selected frame's BER/phase evidence inconsistent.
            candidate_fec_ber = float(self._last_fec_bit_ber)
            candidate_raw_ber = float(self._last_raw_bit_ber)
            candidate_residual_gain = float(self.last_residual_gain_abs)
            candidate_residual_phase = float(self.last_residual_phase_deg)

            sync_here = float(metric[min(max(int(coarse), 0), len(metric) - 1)])
            self._debug("DEBUG",
                        f"candidate #{attempts}: sync={sync_here:.3f}, CFO={cfo_hz:.1f} Hz({cfo_source}), rawCFO={cfo_hz_preamble:.1f} Hz, "
                        f"alias={float(cfo_alias_hz):.1f}Hz, scanScore={float(cfo_scan_score):.3f}, "
                        f"res_CFO={res_cfo:.1f} Hz, cond={cond_val:.2e}, noise_var={noise_var:.3e}, "
                        f"BER={ber:.3e}, EVM={evm_inst:.2f}%, decode_ok={decode_ok}, "
                        f"match={match_bytes}/{len(self._tx_payload)}, frame_start={frame_start}")

            score = (2000.0 * float(decode_ok)
                     + 200.0 * (1.0 - min(ber, 1.0))
                     + 40.0 * sync_here
                     - 0.05 * min(cond_val, 1e6)
                     - 0.5 * (evm_inst if np.isfinite(evm_inst) else 100.0))
            cand = dict(
                score=score, frame_start=int(frame_start),
                abs_frame_start=int(abs_frame_start),
                sync_metric=sync_here, cfo_hz=float(cfo_hz), cfo_hz_preamble=float(cfo_hz_preamble), cfo_source=str(cfo_source),
                cfo_alias_hz=float(cfo_alias_hz), cfo_scan_score=float(cfo_scan_score),
                htf_leakage=float(leakage), cond_h=float(cond_val),
                noise_var=float(noise_var),
                warning=warning, ber=float(ber),
                raw_bytes=raw_bytes, rx_payload=rx_payload,
                rx_text=rx_text, match_bytes=int(match_bytes),
                decode_ok=bool(decode_ok),
                rx_syms=rx_syms_best,
                rx_syms_post_raw=rx_syms.astype(np.complex64),
                rx_syms_pre_eq=pre_eq_syms.astype(np.complex64),
                rx_syms_tf=tf_syms.astype(np.complex64),
                frame_samples=frame.astype(np.complex64),
                pilot_samples=pilot_samples.astype(np.complex64),
                data_samples=data_samples.astype(np.complex64),
                evm_inst=float(evm_inst),
                fec_bit_ber=candidate_fec_ber,
                raw_bit_ber=candidate_raw_ber,
                residual_gain_abs=candidate_residual_gain,
                residual_phase_deg=candidate_residual_phase,
                residual_cfo_hz=float(getattr(self, "last_residual_cfo_hz", 0.0)),
                residual_cfo_confidence=float(getattr(self, "last_residual_cfo_confidence", 0.0)),
                residual_cfo_pair_count=int(getattr(self, "last_residual_cfo_pair_count", 0)),
                residual_cfo_phase_std_rad=float(getattr(self, "last_residual_cfo_phase_std_rad", float("nan"))),
                residual_cfo_accepted=bool(getattr(self, "last_residual_cfo_accepted", False)),
                residual_cfo_reject_reason=str(getattr(self, "last_residual_cfo_reject_reason", "")),
                frac_delay_samples=float(frac_delay.delay_samples),
                frac_delay_fractional=float(frac_delay.fractional_samples),
                frac_delay_magnitude=float(frac_delay.magnitude),
                frac_delay_applied=bool(frac_delay_applied),
                adaptive_htf=(candidate_diag_csi
                              if not (self.use_full_htf or self.use_tdl_param_htf) else h_tf_est),
                adaptive_htf_kind=("full" if (self.use_full_htf or self.use_tdl_param_htf) else "diag"),
                adaptive_htf_source=("full_htf" if self.use_full_htf else ("tdl_param" if self.use_tdl_param_htf else "diag_tf")),
                pilot_fit_metrics=candidate_pilot_fit,
                htf_cache_refreshing=bool(htf_cache_refreshing),
                htf_candidate_cache=htf_candidate_cache,
            )
            if best is None or cand["score"] > best["score"]:
                best = cand
            if decode_ok:
                break

        if best is None:
            with self._lock:
                self._decode_ok = False
                self._match_bytes = 0
                self.last_frame_ok = False
                self.last_crc_ok = False
                self.last_symbol_quality = "none"
                self.last_effectively_ok = False
                self.last_preamble_reliable = False
                self.last_evm_instant_percent = float("nan")
                if np.isfinite(max_refined_score):
                    self._last_cfo_scan_score = float(max_refined_score)
                if rejected_by_preamble:
                    self.last_bad_reason = (
                        f"preamble_score_low({max_refined_score:.3f}<"
                        f"{self.preamble_refine_min_score:.3f})"
                    )
                else:
                    self.last_bad_reason = f"candidate_decode_fail({max_metric:.3f})"
            self._rx_tracking_failures = int(getattr(self, "_rx_tracking_failures", 0)) + 1
            if self._rx_tracking_failures >= 2:
                self._rx_tracking_locked = False
                self._cfo_smooth_hz = float("nan")
            self._debug("WARN",
                        f"all {attempts} sync candidate(s) failed: max_metric={max_metric:.3f}, "
                        f"max_known_preamble={max_refined_score:.3f}, rejected_by_preamble="
                        f"{rejected_by_preamble}, peaks={peaks}")
            return

        known_metrics = measure_known_symbols(
            best.get("rx_syms", np.zeros(0, dtype=np.complex64)),
            self._known_preamble_ref_syms(),
            self._ideal_constellation_points(),
        )

        self._frames_processed += 1
        if best["decode_ok"]:
            self._frames_decode_ok += 1

        good_quality = bool(
            best["decode_ok"] or (
                best["ber"] < float(self.constellation_soft_ber_threshold) and
                np.isfinite(best["evm_inst"]) and
                best["evm_inst"] < float(self.constellation_soft_evm_threshold)
            )
        )
        trusted_quality = bool(good_quality and not processing_gap)
        if trusted_quality and not (self.use_full_htf or self.use_tdl_param_htf):
            accepted_csi = best.get("adaptive_htf")
            if accepted_csi is not None:
                self._diag_csi_smooth = np.asarray(accepted_csi, dtype=np.complex128).copy()
                self._latest_adaptive_diag_csi = self._diag_csi_smooth.copy()
        # Candidate CSI has stayed local through the whole sync search. Only
        # the selected good frame may update the cross-frame cache.
        if self.use_full_htf and best.get("htf_cache_refreshing") and not trusted_quality:
            self._debug("WARN",
                        f"FULL H_TF tentative update rejected: BER={best['ber']:.3e}, "
                        f"EVM={best['evm_inst']:.2f}%, decode_ok={best['decode_ok']}; previous cache unchanged")
        elif self.use_full_htf and best.get("htf_cache_refreshing") and trusted_quality:
            # Mark refresh against the successful decode count after the frame has
            # been accepted, so the reuse interval is measured in good frames.
            self._commit_full_htf_cache(best["htf_candidate_cache"])

        if np.isfinite(best.get("evm_inst", float("nan"))):
            self.last_evm_instant_percent = float(best["evm_inst"])
        if trusted_quality:
            self._update_evm_history(best["evm_inst"])
        # Always publish the best candidate constellation as a diagnostic,
        # even if CRC/BER quality gates fail.  The status field
        # last_constellation_source tells the UI whether it is a good frame or a
        # failed-frame diagnostic cloud.
        post_points = self._prepare_constellation_points(best["rx_syms"], display_mode="raw")
        pre_points = self._prepare_constellation_points(best.get("rx_syms_pre_eq", np.zeros(0, dtype=np.complex64)), display_mode="raw")
        tf_points = self._prepare_constellation_points(best.get("rx_syms_tf", np.zeros(0, dtype=np.complex64)), display_mode="raw")
        const_source = "post_eq_good" if trusted_quality else ("post_eq_diagnostic_gap" if processing_gap else "post_eq_diagnostic_bad_frame")
        t_now = time.time() - self._t0
        with self._lock:
            self._last_known_symbol_metrics = known_metrics
            self._last_fec_bit_ber = float(best["fec_bit_ber"])
            self._last_raw_bit_ber = float(best["raw_bit_ber"])
            self.last_residual_gain_abs = float(best["residual_gain_abs"])
            self.last_residual_phase_deg = float(best["residual_phase_deg"])
            self.last_residual_cfo_hz = float(best.get("residual_cfo_hz", 0.0))
            self.last_residual_cfo_confidence = float(best.get("residual_cfo_confidence", 0.0))
            self.last_residual_cfo_pair_count = int(best.get("residual_cfo_pair_count", 0))
            self.last_residual_cfo_phase_std_rad = float(best.get("residual_cfo_phase_std_rad", float("nan")))
            self.last_residual_cfo_accepted = bool(best.get("residual_cfo_accepted", False))
            self.last_residual_cfo_reject_reason = str(best.get("residual_cfo_reject_reason", ""))
            self.last_frac_delay_samples = float(best.get("frac_delay_samples", float("nan")))
            self.last_frac_delay_fractional = float(best.get("frac_delay_fractional", float("nan")))
            self.last_frac_delay_magnitude = float(best.get("frac_delay_magnitude", float("nan")))
            self.last_frac_delay_applied = bool(best.get("frac_delay_applied", False))
            self._last_pilot_fit_metrics = best.get("pilot_fit_metrics", PilotFitMetrics())
            self._last_measured_ser = float(known_metrics.ser)
            self._ser_errors_total += int(known_metrics.ser_errors)
            self._ser_symbols_total += int(known_metrics.ser_symbols)
            self._last_processed_abs_start = best["abs_frame_start"]
            self.last_sync_index = int(best["frame_start"])
            self.last_payload_start = int(best["frame_start"] + self._off_data)
            self.last_sync_metric = float(best["sync_metric"])
            self.last_preamble_reliable = True
            self.last_cfo_est_hz = float(best["cfo_hz"])
            self.last_cfo_preamble_hz = float(best.get("cfo_hz_preamble", best["cfo_hz"]))
            self.last_cfo_source = str(best.get("cfo_source", "preamble"))
            self._last_cfo_alias_hz = float(best.get("cfo_alias_hz", float("nan")))
            self._last_cfo_scan_score = float(best.get("cfo_scan_score", float("nan")))
            self._last_cfo_unambiguous_hz = float(self._preamble_cfo_unambiguous_hz())
            if trusted_quality and np.isfinite(float(best["cfo_hz"])):
                self._cfo_smooth_hz = float(best["cfo_hz"])
                self._rx_tracking_locked = True
                self._rx_tracking_failures = 0
                self._last_good_cfo_hz = float(best["cfo_hz"])
                self._last_good_cfo_wall = time.time()
                self._last_good_cfo_mode_key = self._current_cfo_mode_key()
            elif not processing_gap and not good_quality:
                self._rx_tracking_failures = int(self._rx_tracking_failures) + 1
                if self._rx_tracking_failures >= 2:
                    self._rx_tracking_locked = False
                    self._cfo_smooth_hz = float("nan")
            self.last_htf_nmse = float(best["htf_leakage"])
            self.last_cond_h_cross = float(best["cond_h"])
            self.last_noise_var = float(best["noise_var"])
            self.last_equalizer_warning = str(best["warning"])
            # v18: meaningful "frame ok". decode_ok is CRC-authoritative; the soft
            # tier now means "link essentially working" (BER < 2%), not the v17
            # BER < 0.45 which is indistinguishable from random bits.
            self.last_crc_ok = bool(best["decode_ok"])
            self.last_symbol_quality = ("diagnostic_gap" if processing_gap else ("good" if good_quality else "bad"))
            self.last_effectively_ok = bool(trusted_quality and (best["decode_ok"] or best["ber"] < 0.02))
            self.last_frame_ok = bool(self.last_effectively_ok)
            self.last_bad_reason = "ok" if self.last_effectively_ok else ("processing_gap" if processing_gap else ("soft_ok" if best["ber"] < 0.02 else f"high_ber({best['ber']:.2f})"))
            self._latest_rx_frame_samples = np.asarray(best.get("frame_samples", []), dtype=np.complex64).copy()
            self._latest_rx_pilot_samples = np.asarray(best.get("pilot_samples", []), dtype=np.complex64).copy()
            self._latest_rx_data_samples = np.asarray(best.get("data_samples", []), dtype=np.complex64).copy()
            self._latest_constellation = post_points.astype(np.complex64)
            self._latest_constellation_post_eq = self._latest_constellation.copy()
            self._latest_constellation_post_eq_raw = np.asarray(best.get("rx_syms_post_raw", np.zeros(0, dtype=np.complex64)), dtype=np.complex64).copy()
            self._latest_constellation_pre_eq = pre_points.astype(np.complex64)
            self._latest_constellation_tf = tf_points.astype(np.complex64)
            self._last_constellation_is_good = bool(trusted_quality)
            self._last_constellation_source = const_source
            self.last_constellation_source = const_source
            self.last_constellation_points = int(self._latest_constellation.size)
            self.last_constellation_quality = ("good" if trusted_quality else ("diagnostic_gap" if processing_gap else "bad_candidate"))
            if trusted_quality:
                self._last_good_constellation = self._latest_constellation.copy()
            self._last_raw_bytes = best["raw_bytes"]
            self._ber_estimate = float(best["ber"])
            self._ber_hist_t.append(t_now)
            self._ber_hist_v.append(max(float(best["ber"]), 1e-6))
            # CRC is a per-candidate result, so do not leave a previous
            # successful frame visible after a failed diagnostic attempt.
            self._decode_ok = bool(best["decode_ok"])
            self._match_bytes = int(best["match_bytes"])
            if best["rx_payload"]:
                self._rx_text = best["rx_text"]
                self._last_good_rx_payload = best["rx_payload"]
            self._status = "running"
            expected_payload = max(1, len(self._tx_payload))
            if not processing_gap:
                self._record_alpha_beta_performance_sample_locked({
                "evm_instant_percent": float(best.get("evm_inst", float("nan"))),
                "evm_average_percent": float(self.last_evm_average_percent),
                "evm_average_count": int(len(self._evm_history)),
                "ber": float(best.get("ber", float("nan"))),
                "fec_bit_ber": float(getattr(self, "_last_fec_bit_ber", float("nan"))),
                "raw_bit_ber": float(getattr(self, "_last_raw_bit_ber", float("nan"))),
                "measured_ser": float(getattr(self, "_last_measured_ser", float("nan"))),
                "sync_metric": float(best.get("sync_metric", float("nan"))),
                "cond_h_cross": float(best.get("cond_h", float("nan"))),
                "noise_var": float(best.get("noise_var", float("nan"))),
                "htf_leakage": float(best.get("htf_leakage", float("nan"))),
                "tdl_param_fit_nmse": float(getattr(self, "_last_tdl_param_fit_nmse", float("nan"))),
                "cfo_abs_hz": abs(float(best.get("cfo_hz", 0.0))) if np.isfinite(float(best.get("cfo_hz", 0.0))) else float("nan"),
                "decode_ok": bool(best.get("decode_ok", False)),
                "match_ratio": float(best.get("match_bytes", 0)) / float(expected_payload),
                })
            self._record_alpha_beta_validation_sample_locked({
                "evm_average_percent": float(self.last_evm_average_percent),
                "data_aided_evm_percent": float(known_metrics.data_aided_evm_percent),
                "decision_directed_evm_percent": float(known_metrics.decision_directed_evm_percent),
                "measured_ser": float(getattr(self, "_last_measured_ser", float("nan"))),
                "ser_errors": int(known_metrics.ser_errors),
                "ser_symbols": int(known_metrics.ser_symbols),
                "fec_bit_ber": float(getattr(self, "_last_fec_bit_ber", float("nan"))),
                "raw_bit_ber": float(getattr(self, "_last_raw_bit_ber", float("nan"))),
                "crc_success_ratio": float(bool(best.get("decode_ok", False))),
                "decode_ok": bool(best.get("decode_ok", False)),
                "sync_valid": bool(self._refined_preamble_is_reliable(best.get("cfo_scan_score", float("nan")))),
                "sync_metric": float(best.get("sync_metric", float("nan"))),
                "effective_cfo_hz": float(best.get("cfo_hz", float("nan"))),
                "residual_cfo_hz": float(getattr(self, "last_residual_cfo_hz", float("nan"))),
                "pilot_fit_nmse": float(getattr(best.get("pilot_fit_metrics", PilotFitMetrics()), "fit_nmse", float("nan"))),
                "pilot_fitted_power": float(getattr(best.get("pilot_fit_metrics", PilotFitMetrics()), "fitted_power", float("nan"))),
                "rx_input_rms": float(getattr(self, "_rx_input_rms", float("nan"))),
                "rx_input_peak": float(getattr(self, "_rx_input_peak", float("nan"))),
                "probe_continuity": str(getattr(self, "_rx_probe_continuity", "unknown")) == "contiguous",
                # One epoch spans all fresh probe vectors between receiver
                # re-anchors.  Using the per-vector generation made the
                # stability gate mathematically impossible to satisfy.
                "acquisition_epoch": int(getattr(self, "_rx_acquisition_epoch", 0)),
                "context_id": self._gmi_context_id(),
                "resource_id": self._gmi_resources().resource_id,
                "gmi_nats_per_sample": next(
                    (
                        float(score.get("gmi_nats_per_sample", float("nan")))
                        for score in self.get_gmi_adaptation_status().get("scores", [])
                        if str(score.get("token_id", ""))
                        == str(self.get_gmi_adaptation_status().get("current_token_id", ""))
                    ),
                    float("nan"),
                ),
                # The newest probe vector itself may be contiguous, but a
                # processing gap makes this A/B observation non-comparable.
                "overflow": bool(processing_gap),
                "tx_power_contract_id": str(self._tx_power_metrics.contract_id),
                "tx_cycle_rms": float(self._tx_power_metrics.cycle_rms),
                "context_key": self._alpha_beta_adaptation_context_key(),
            })

        pilot_fit = best.get("pilot_fit_metrics", PilotFitMetrics())
        fit_nmse = float(getattr(pilot_fit, "fit_nmse", float("nan")))
        fit_sinr_db = float(getattr(pilot_fit, "residual_sinr_db", float("nan")))
        cond_value = float(best.get("cond_h", float("nan")))
        noise_value = float(best.get("noise_var", float("nan")))
        scan_score = float(best.get("cfo_scan_score", float("nan")))
        csi_reasons = []
        if processing_gap:
            csi_reasons.append("RX processing/probe gap")
        if not self._refined_preamble_is_reliable(scan_score):
            csi_reasons.append("unreliable preamble")
        if not bool(good_quality) and (not np.isfinite(scan_score) or scan_score < 0.35):
            csi_reasons.append(f"weak preamble score {scan_score:.3f}")
        if not np.isfinite(cond_value) or cond_value > 1e10:
            csi_reasons.append(f"ill-conditioned channel {cond_value:.2e}")
        if not np.isfinite(noise_value) or noise_value <= 0.0:
            csi_reasons.append("invalid noise estimate")
        if str(best.get("adaptive_htf_kind", "")) == "diag":
            if not np.isfinite(fit_nmse) or fit_nmse > 0.95:
                csi_reasons.append(f"pilot fit NMSE {fit_nmse:.3f}")
            # A perfect pilot fit is represented by +inf dB, which is valid.
            if np.isnan(fit_sinr_db) or fit_sinr_db < -10.0:
                csi_reasons.append(f"pilot residual SINR {fit_sinr_db:.1f} dB")
        elif str(best.get("adaptive_htf_source", "")) == "tdl_param":
            tdl_fit = float(getattr(self, "_last_tdl_param_fit_nmse", float("nan")))
            if not np.isfinite(tdl_fit) or tdl_fit > 0.95:
                csi_reasons.append(f"TDL fit NMSE {tdl_fit:.3f}")

        # A gap frame is still useful to the asynchronous optimizer as a
        # rejected observation.  Pass it through with ``csi_trustworthy=False``
        # so the worker can account for the event without adopting its CSI.
        adaptive_channel_valid = bool(processing_gap or not (
            self.use_full_htf and best.get("htf_cache_refreshing") and not good_quality
        ))
        if adaptive_channel_valid:
            self._maybe_queue_alpha_beta_adaptation(
                h_tf_est=best.get("adaptive_htf"),
                htf_kind=str(best.get("adaptive_htf_kind", "full")),
                htf_source=str(best.get("adaptive_htf_source", self.channel_estimator)),
                noise_var=float(best.get("noise_var", float("nan"))),
                sync_metric=float(best.get("sync_metric", 0.0)),
                good_quality=bool(good_quality),
                csi_trustworthy=not csi_reasons,
                csi_quality_reason="; ".join(csi_reasons),
            )
            self._publish_gmi_channel_state(
                h_tf_est=best.get("adaptive_htf"),
                htf_kind=str(best.get("adaptive_htf_kind", "full")),
                noise_var=float(best.get("noise_var", float("nan"))),
                sync_metric=float(best.get("sync_metric", 0.0)),
                csi_trustworthy=not csi_reasons,
                processing_gap=bool(processing_gap),
            )

        self._debug(
            "INFO",
            f"FDIDM frame: mode={self.channel_estimator}, full_cached={self._cached_htf_full is not None}, sync={best['sync_metric']:.3f}, CFO={best['cfo_hz']:.1f} Hz({best.get('cfo_source','preamble')}), rawCFO={best.get('cfo_hz_preamble', best['cfo_hz']):.1f} Hz, "
            f"alias={best.get('cfo_alias_hz', float('nan')):.1f}Hz, scanScore={best.get('cfo_scan_score', float('nan')):.3f}, "
            f"Hleak={best['htf_leakage']:.3f}, cond={best['cond_h']:.2e}, "
            f"BER={best['ber']:.3e}, rawBER={float(getattr(self, '_last_raw_bit_ber', float('nan'))):.3e}, "
            f"measured_SER={known_metrics.ser:.3e}({known_metrics.ser_errors}/{known_metrics.ser_symbols}), "
            f"FECBER={float(getattr(self, '_last_fec_bit_ber', float('nan'))):.3e}, "
            f"data_aided_EVM={known_metrics.data_aided_evm_percent:.2f}%, "
            f"decision_EVM={known_metrics.decision_directed_evm_percent:.2f}%, "
            f"pilot_residual_SINR={self._last_pilot_fit_metrics.residual_sinr_db:.2f}dB, "
            f"pilot_fit_NMSE={self._last_pilot_fit_metrics.fit_nmse:.3e}, "
            f"noise_var={best['noise_var']:.2e}, "
            f"TDLfit={float(getattr(self, '_last_tdl_param_fit_nmse', float('nan'))):.2e}/"
            f"{int(getattr(self, 'last_tdl_param_path_count', 0))}p, "
            f"decode_ok={best['decode_ok']}, match={best['match_bytes']}/{len(self._tx_payload)}"
            f", fracDelay={float(best.get('frac_delay_fractional', float('nan'))):+.3f}smpl"
            f"(corr={float(best.get('frac_delay_magnitude', float('nan'))):.3f},"
            f"applied={bool(best.get('frac_delay_applied', False))})"
        )


    def _prepare_constellation_points(self, arr: np.ndarray, display_mode: str = "raw") -> np.ndarray:
        arr = np.asarray(arr, dtype=np.complex64).reshape(-1)
        if arr.size == 0:
            return arr
        mag = np.abs(arr)
        med = float(np.median(mag))
        if med > 1e-6:
            keep = mag < 6.0 * med
            if np.any(keep):
                arr = arr[keep]
        return arr

    def _normalize_constellation_cloud_for_display(self, arr: np.ndarray) -> np.ndarray:
        """Scale diagnostic clouds to the visible constellation axes.

        Pre-equalized and raw TF clouds can have arbitrary gain; this display
        scaling does not affect BER/EVM/equalization, it only makes the cloud
        shape visible on the fixed [-2,2] plot.
        """
        arr = np.asarray(arr, dtype=np.complex64).reshape(-1)
        if arr.size == 0:
            return arr
        mag = np.abs(arr)
        finite = np.isfinite(mag)
        if not np.any(finite):
            return arr
        med = float(np.median(mag[finite]))
        if med <= 1e-8:
            return arr
        try:
            refs = self._ideal_constellation_points()
            target = float(np.median(np.abs(refs))) if refs.size else 1.0
        except Exception:
            target = 1.0
        return (arr * (target / med)).astype(np.complex64)

    def _apply_display_mode(self, arr: np.ndarray, mode: str) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.complex64).reshape(-1)
        if arr.size == 0:
            return arr
        mode = str(mode).lower()
        if mode in ("normalize", "normalized"):
            med = float(np.median(np.abs(arr)))
            if med > 1e-8 and np.isfinite(med):
                return (arr * ((1.0 / np.sqrt(2.0)) / med)).astype(np.complex64)
            return arr
        # Source-selection modes are handled in get_rx_constellation(); no extra shaping here.
        if mode in ("raw", "post_equalized", "last_good") or self.mod_order != "QPSK":
            return arr
        if mode not in ("dd_refined", "hard_decision"):
            return arr
        target_radius = 1.0 / np.sqrt(2.0)
        avg_mag = float(np.median(np.abs(arr)))
        if avg_mag > 1e-6:
            arr = arr * (target_radius / avg_mag)
        qpsk_points = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=np.complex64) * target_radius
        nearest = np.argmin(np.abs(arr[:, None] - qpsk_points[None, :]), axis=1)
        decisions = qpsk_points[nearest]
        if mode == "hard_decision":
            return decisions.copy()
        return (decisions + 0.25 * (arr - decisions)).astype(np.complex64)

    def set_constellation_display_mode(self, mode: str):
        mode = str(mode).lower()
        if mode not in ("raw", "post_equalized", "post_equalized_raw", "dd_refined", "hard_decision",
                        "pre_equalized", "tf_received", "last_good", "raw_iq"):
            raise ValueError("unsupported constellation display mode")
        with self._lock:
            self.constellation_display_mode = mode

    def set_tx_gain(self, value: float):
        gain = validate_fdidm_gain(value, name="TX gain")
        changed = gain != float(getattr(self, "tx_gain", gain))
        self.tx_gain = gain
        if changed:
            self._invalidate_alpha_beta_adaptation(reason="tx_gain_changed", cooldown=False)
        if getattr(self, "_usrp_sink", None) is not None:
            try:
                self._usrp_sink.set_gain(self.tx_gain, 0)
            except Exception:
                pass
        if changed and bool(getattr(self, "_running", False)):
            # A live gain step leaves the probe ring holding samples from the
            # previous gain, so the next frames mix two link levels.  Drop two
            # fresh vectors and the smoothed CSI instead of letting those
            # mixed frames reach CRC, the EVM average or the A/B validator.
            self._arm_live_transition()
            with self._lock:
                self._diag_csi_smooth = None

    def set_rx_gain(self, value: float):
        gain = validate_fdidm_gain(value, name="RX gain")
        changed = gain != float(getattr(self, "rx_gain", gain))
        self.rx_gain = gain
        if changed:
            self._invalidate_alpha_beta_adaptation(reason="rx_gain_changed", cooldown=False)
        if getattr(self, "_usrp_source", None) is not None:
            try:
                self._usrp_source.set_gain(self.rx_gain, 0)
            except Exception:
                pass
        if changed and bool(getattr(self, "_running", False)):
            self._arm_live_transition()
            with self._lock:
                self._diag_csi_smooth = None

    def set_mod_order(self, mod_order: str):
        was_running = bool(self._running)
        if was_running:
            self.stop()
        self.configure(mod_order=mod_order)
        if was_running:
            self.start()

    def set_alpha_beta(self, alpha: Optional[float] = None, beta: Optional[float] = None):
        # Alpha/beta changes preserve graph geometry and are therefore safe to
        # apply through the in-place vector-source swap. Structural parameters
        # continue to use configure()'s explicit "stop first" guard.
        self.configure(alpha=self.alpha if alpha is None else alpha,
                       beta=self.beta if beta is None else beta)

    def _create_python_logger(self) -> logging.Logger:
        """Create optional standard-logging handlers for backend diagnostics."""
        logger = logging.getLogger(f"fdidm.hardware.{id(self):x}")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        fmt = logging.Formatter("%(asctime)s %(levelname)-5s %(name)s: %(message)s")
        if bool(getattr(self, "log_to_stdout", False)):
            sh = logging.StreamHandler()
            sh.setLevel(logging.DEBUG)
            sh.setFormatter(fmt)
            logger.addHandler(sh)
        path = str(getattr(self, "log_file_path", "") or "").strip()
        if path:
            try:
                fh = logging.FileHandler(path, encoding="utf-8")
                fh.setLevel(logging.DEBUG)
                fh.setFormatter(fmt)
                logger.addHandler(fh)
            except Exception:
                # Keep the in-memory/UI log operational even if the file cannot be opened.
                pass
        return logger

    def export_debug_log(self, path: Optional[str] = None, max_entries: int = 2000, min_level: str = "DEBUG") -> str:
        """Write recent backend diagnostics to a text file and return the path."""
        log_dir = project_log_directory()
        log_dir.mkdir(parents=True, exist_ok=True)
        if path is None or str(path).strip() == "":
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = log_dir / f"fdidm_debug_{ts}.log"
        else:
            requested = Path(str(path)).expanduser()
            # Relative names and the historical repository-root default belong
            # in log/. Preserve an explicitly selected external directory.
            if not requested.is_absolute() or requested.parent.resolve() == log_dir.parent.resolve():
                path = log_dir / requested.name
            else:
                path = requested
        entries = self.get_debug_log(max_entries=max_entries, min_level=min_level)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(f"{e['seq']:06d} {e['t']:10.3f}s {e['level']:<5} {e['msg']}\n")
        return str(Path(path).resolve())

    def _debug(self, level: str, msg: str):

        try:
            text = str(msg)
        except Exception:
            text = repr(msg)
        if len(text) > 1024:
            text = text[:1024] + "...<truncated>"
        # Important: we deliberately do NOT acquire self._lock here so that
        # the worker can log freely while it holds the lock for buffer copies.
        # collections.deque.append is atomic in CPython.
        self._debug_seq += 1
        self._debug_log.append({
            "seq": int(self._debug_seq),
            "t": float(time.time() - self._t0),
            "level": str(level).upper(),
            "msg": text,
        })
        if level == "ERROR" or level == "WARN":
            self._last_error = text
        elif level == "INFO":
            self._last_info = text
        logger = getattr(self, "_py_logger", None)
        if logger is not None and getattr(logger, "handlers", None):
            py_level = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARN": logging.WARNING, "ERROR": logging.ERROR}.get(str(level).upper(), logging.INFO)
            try:
                logger.log(py_level, text)
            except Exception:
                pass

    def get_debug_log(self, max_entries: int = 200, min_level: str = "INFO") -> List[Dict[str, Any]]:
        """Return the last `max_entries` log records at >= `min_level`.

        Use this for a one-shot dump (e.g. "give me the last 200 lines").
        For streaming, prefer drain_debug_log() which is sequence-aware.
        """
        priorities = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3}
        min_p = priorities.get(str(min_level).upper(), 1)
        entries = list(self._debug_log)  # snapshot
        out = [e for e in entries if priorities.get(e["level"], 1) >= min_p]
        if max_entries > 0 and len(out) > max_entries:
            out = out[-max_entries:]
        return out

    def drain_debug_log(self, since_seq: int = 0, max_entries: int = 300,
                        min_level: str = "DEBUG") -> List[Dict[str, Any]]:

        priorities = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3}
        min_p = priorities.get(str(min_level).upper(), 0)
        entries = list(self._debug_log)
        filtered = [e for e in entries
                    if e["seq"] > int(since_seq) and priorities.get(e["level"], 1) >= min_p]
        if max_entries > 0 and len(filtered) > max_entries:
            filtered = filtered[-max_entries:]
        return filtered

    # =========================================================
    # UI access
    # =========================================================
    def get_tx_text(self) -> str:
        return self._tx_text

    def get_rx_text(self) -> str:
        with self._lock:
            return self._rx_text

    def get_decode_stats(self) -> Dict[str, Any]:
        with self._lock:
            expected = len(self._tx_payload)
            ratio = (self._match_bytes / expected) if expected > 0 else 0.0
            return {
                "decode_ok": bool(self._decode_ok),
                # Explicit quality tiers mirror the debug/status contract;
                # ``decode_ok`` remains the historical CRC-compatible alias.
                "crc_ok": bool(getattr(self, "last_crc_ok", self._decode_ok)),
                "symbol_quality": str(getattr(self, "last_symbol_quality", "none")),
                "effectively_ok": bool(getattr(self, "last_effectively_ok", self.last_frame_ok)),
                "match_bytes": int(self._match_bytes),
                "expected_bytes": int(expected),
                "match_ratio": float(ratio),
            }

    def _tx_waveform_window(self, num_samples: int, animated: bool = True) -> np.ndarray:
        """Return a contiguous window from the known repeated TX waveform.

        The live TX stream is not mirrored into a Python sink
        because that can starve UHD. Instead, the TX signal is deterministic
        from vector_source_c(repeat=True), so the UI can show a time-advanced
        window based on the sample rate. This fixes the "TX plot looks frozen"
        issue without adding a heavy live TX tap.
        """
        n = max(1, int(num_samples))
        wave = np.asarray(self._tx_waveform, dtype=np.complex64).reshape(-1)
        if wave.size == 0:
            return np.zeros(0, dtype=np.complex64)
        if animated and self._running:
            t0 = float(self._tx_preview_start_t or self._t0)
            start = int(max(0.0, time.time() - t0) * max(self.sample_rate, 1.0)) % int(wave.size)
        else:
            start = 0
        if n <= wave.size:
            end = start + n
            if end <= wave.size:
                return wave[start:end].copy()
            return np.concatenate((wave[start:].copy(), wave[:end - wave.size].copy()))
        reps = int(np.ceil((start + n) / max(wave.size, 1))) + 1
        tiled = np.tile(wave, reps)
        return tiled[start:start + n].copy()

    def get_tx_samples(self, num_samples: int = 2048):
        """Return a time-advanced preview of the repeated TX stream."""
        return self._tx_waveform_window(num_samples, animated=True)

    def get_rx_samples(self, num_samples: int = 2048):
        """Return the most recent live RX samples from the USRP source.

        In v20, RX is normally captured by a C++ probe_signal_vc path.  The
        monitor thread copies the latest vector into _latest_rx_samples for UI
        plotting; fall back to the Python ring only on old GNU Radio builds.
        """
        n = max(1, int(num_samples))
        with self._lock:
            latest = np.asarray(self._latest_rx_samples, dtype=np.complex64).reshape(-1).copy()
        if latest.size > 0:
            return latest[-n:].copy() if latest.size >= n else np.pad(latest, (n - latest.size, 0))
        arr, _, _ = self._rx_buffer.read_latest(n)
        if arr.size == 0:
            return np.zeros(0, dtype=np.complex64)
        return arr[-n:].copy() if arr.size >= n else np.pad(arr, (n - arr.size, 0))

    def get_tx_spectrum_source(self, num_samples: int = 2048):
        return self.get_tx_samples(num_samples)

    def get_rx_spectrum_source(self, num_samples: int = 2048, source: str = "raw"):
        """Return samples for the RX spectrum plot.

        source="raw" is the live stream before synchronization/decoding.
        source="frame"/"pilot"/"data" uses the latest synchronized and CFO-corrected
        segments from the decoder.  A raw spectrum can look perfectly stable
        even while CRC fails, because it does not include timing, channel
        estimation, equalization, or payload parsing.
        """
        n = max(1, int(num_samples))
        src = str(source or "raw").lower()
        with self._lock:
            if src in ("frame", "sync_frame", "cfo_frame"):
                arr = np.asarray(self._latest_rx_frame_samples, dtype=np.complex64).reshape(-1).copy()
            elif src in ("pilot", "pilot_frame"):
                arr = np.asarray(self._latest_rx_pilot_samples, dtype=np.complex64).reshape(-1).copy()
            elif src in ("data", "data_frame"):
                arr = np.asarray(self._latest_rx_data_samples, dtype=np.complex64).reshape(-1).copy()
            else:
                arr = np.asarray(self._latest_rx_samples, dtype=np.complex64).reshape(-1).copy()
        if arr.size > 0:
            return arr[-n:].copy() if arr.size >= n else np.pad(arr, (n - arr.size, 0))
        return self.get_rx_samples(n)

    def get_tx_waveform_preview(self, num_samples: int = 4096):
        n = max(1, int(num_samples))
        wave = np.asarray(self._tx_waveform, dtype=np.complex64).reshape(-1)
        return wave[:n].copy() if wave.size >= n else np.pad(wave, (0, n - wave.size))

    def get_fdidm_preview_constellation(self, domain: str = "tf", max_points: int = 512):
        domain = str(domain).lower()
        arr = self._tx_x_cross if domain in ("cross", "x") else self._tx_x_tf
        pts = np.asarray(arr, dtype=np.complex128).reshape(-1, order="F")
        if pts.size > max_points:
            idx = np.linspace(0, pts.size - 1, max_points, dtype=np.int64)
            pts = pts[idx]
        return pts.astype(np.complex64)

    def get_rx_constellation(self, max_points: int = 256,
                             source: Optional[str] = None,
                             display_mode: Optional[str] = None):
        """Return constellation points for UI diagnostics.

        Default raw/post_equalized view is the latest processed candidate after
        channel equalization and residual scalar correction, regardless of CRC.
        This is intentional: a failed CRC should still let us see whether the
        equalizer output is rotating, noisy, collapsed, or simply bit-mapped
        incorrectly. Diagnostic views expose pre-EQ cross-domain points, raw
        received TF points, last-good post-EQ points, or raw RX IQ samples.
        """
        req = str(source or display_mode or self.constellation_display_mode or "post_equalized").lower()
        mode_to_apply = req
        scale_for_display = False
        with self._lock:
            if req in ("post_equalized_raw", "post_raw", "raw_post_eq"):
                raw = np.asarray(getattr(self, "_latest_constellation_post_eq_raw", np.zeros(0, dtype=np.complex64)), dtype=np.complex64).copy()
                mode_to_apply = "raw"
                view_source = "post_eq_raw_no_scalar"
            elif req in ("pre_equalized", "pre_eq"):
                raw = np.asarray(getattr(self, "_latest_constellation_pre_eq", np.zeros(0, dtype=np.complex64)), dtype=np.complex64).copy()
                mode_to_apply = "raw"
                view_source = "pre_eq_cross"
                scale_for_display = True
            elif req in ("tf_received", "tf", "y_tf"):
                raw = np.asarray(getattr(self, "_latest_constellation_tf", np.zeros(0, dtype=np.complex64)), dtype=np.complex64).copy()
                mode_to_apply = "raw"
                view_source = "raw_y_tf"
                scale_for_display = True
            elif req in ("last_good", "good"):
                raw = np.asarray(getattr(self, "_last_good_constellation", np.zeros(0, dtype=np.complex64)), dtype=np.complex64).copy()
                mode_to_apply = "raw"
                view_source = "last_good_post_eq"
            elif req in ("raw_iq", "iq"):
                raw = np.asarray(getattr(self, "_latest_rx_samples", np.zeros(0, dtype=np.complex64)), dtype=np.complex64).reshape(-1).copy()
                mode_to_apply = "raw"
                view_source = "raw_rx_iq"
                scale_for_display = True
            else:
                raw = np.asarray(getattr(self, "_latest_constellation_post_eq", np.zeros(0, dtype=np.complex64)), dtype=np.complex64).copy()
                if raw.size == 0:
                    raw = np.asarray(getattr(self, "_latest_constellation", np.zeros(0, dtype=np.complex64)), dtype=np.complex64).copy()
                if raw.size == 0 and getattr(self, "_last_good_constellation", np.zeros(0)).size > 0:
                    raw = np.asarray(self._last_good_constellation, dtype=np.complex64).copy()
                    view_source = "last_good_fallback"
                    mode_to_apply = "raw"
                else:
                    view_source = str(getattr(self, "_last_constellation_source", "post_eq"))
            self.last_constellation_source = view_source
        raw = np.asarray(raw, dtype=np.complex64).reshape(-1)
        if raw.size == 0:
            return raw
        if scale_for_display:
            raw = self._normalize_constellation_cloud_for_display(raw)
        pts = self._apply_display_mode(raw, mode_to_apply)
        if pts.size <= max_points:
            return pts
        idx = np.linspace(0, pts.size - 1, max_points, dtype=np.int64)
        return pts[idx].copy()

    def get_estimated_ber(self):
        with self._lock:
            return (np.array(self._ber_hist_t, dtype=np.float64),
                    np.array(self._ber_hist_v, dtype=np.float64))


    def get_debug_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            # Keep lock order consistent with the RX worker and live waveform
            # transition path (_lock -> _adaptive_ab_lock).  Reading adaptive
            # status before acquiring _lock can deadlock against a frame that
            # is publishing evidence while it waits for the adaptive lock.
            adaptive_ab = self.get_alpha_beta_adaptation_status()
            gmi_adaptation = self.get_gmi_adaptation_status()
            validation = dict(adaptive_ab.get("validation", {}) or {})
            gmi_evidence = {
                "objective": "gmi_receiver_dependent"
                if bool(gmi_adaptation.get("enabled", False)) else "legacy_ser",
                "theory": {
                    "receiver_mode": str(gmi_adaptation.get("receiver_mode", self.gmi_receiver_mode)),
                    "receiver_id": str(gmi_adaptation.get("receiver_id", "")),
                    "resource_id": str(gmi_adaptation.get("resource_id", "")),
                    "library_id": str(gmi_adaptation.get("library_id", "")),
                    "catalogue_cap": int(gmi_adaptation.get("catalogue_cap", 0) or 0),
                    "library_size": int(gmi_adaptation.get("library_size", 0) or 0),
                    "active_library_size": int(gmi_adaptation.get("active_library_size", 0) or 0),
                    "scores": list(gmi_adaptation.get("scores", []) or []),
                },
                "selection": {
                    "state": str(gmi_adaptation.get("state", "disabled")),
                    "state_epoch": int(gmi_adaptation.get("state_epoch", -1)),
                    "sequence": int(gmi_adaptation.get("sequence", 0) or 0),
                    "current_token_id": str(gmi_adaptation.get("current_token_id", "")),
                    "candidate_token_id": str(gmi_adaptation.get("candidate_token_id", "")),
                    "gain_lower_nats": float(gmi_adaptation.get("gain_lower_nats", 0.0)),
                    "threshold_nats": float(gmi_adaptation.get("threshold_nats", 0.0)),
                    "switch_allowed": bool(gmi_adaptation.get("switch_allowed", False)),
                    "robustness_profile": str(gmi_adaptation.get("robustness_profile", "")),
                    "reason": str(gmi_adaptation.get("reason", "")),
                },
                "hardware_validation": validation,
                "legacy_ser": {
                    "diagnostic_only": True,
                    "state": str(adaptive_ab.get("state", "disabled")),
                    "predicted_ser_current": float(adaptive_ab.get("predicted_ser_current", float("nan"))),
                    "predicted_ser_best": float(adaptive_ab.get("predicted_ser_best", float("nan"))),
                },
            }
            return {
                "frame_ok": bool(self.last_frame_ok),
                "reason": str(self.last_bad_reason),
                "sync_idx": int(self.last_sync_index),
                "payload_start": int(self.last_payload_start),
                "sync_metric": float(self.last_sync_metric),
                "preamble_reliable": bool(getattr(self, "last_preamble_reliable", False)),
                "preamble_refine_min_score": float(getattr(self, "preamble_refine_min_score", 0.20)),
                "preamble_reject_count": int(getattr(self, "_preamble_reject_count", 0)),
                "rf_tx_port": f"A:{self.tx_antenna}",
                "rf_rx_port": f"A:{self.rx_antenna}",
                "gain_limits_db": {
                    "tx_min": float(FDIDM_GAIN_MIN_DB),
                    "tx_max": float(FDIDM_GAIN_MAX_DB),
                    "rx_min": float(FDIDM_GAIN_MIN_DB),
                    "rx_max": float(FDIDM_GAIN_MAX_DB),
                },
                "cfo_est_hz": float(self.last_cfo_est_hz),
                "cfo_preamble_hz": float(getattr(self, "last_cfo_preamble_hz", self.last_cfo_est_hz)),
                "cfo_source": str(getattr(self, "last_cfo_source", "preamble")),
                "cfo_alias_hz": float(getattr(self, "_last_cfo_alias_hz", float("nan"))),
                "cfo_scan_score": float(getattr(self, "_last_cfo_scan_score", float("nan"))),
                "cfo_last_good_hz": float(getattr(self, "_last_good_cfo_hz", float("nan"))),
                "residual_cfo_hz": float(getattr(self, "last_residual_cfo_hz", 0.0)),
                "residual_cfo_confidence": float(getattr(self, "last_residual_cfo_confidence", 0.0)),
                "residual_cfo_pair_count": int(getattr(self, "last_residual_cfo_pair_count", 0)),
                "residual_cfo_phase_std_rad": float(getattr(self, "last_residual_cfo_phase_std_rad", float("nan"))),
                "residual_cfo_accepted": bool(getattr(self, "last_residual_cfo_accepted", False)),
                "residual_cfo_reject_reason": str(getattr(self, "last_residual_cfo_reject_reason", "")),
                "startup_settling": bool(time.time() < float(getattr(self, "_rx_settle_until_wall", 0.0)) or int(getattr(self, "_rx_settle_windows_remaining", 0)) > 0),
                "startup_settle_windows_remaining": int(getattr(self, "_rx_settle_windows_remaining", 0)),
                "ber": float(self._ber_estimate) if np.isfinite(self._ber_estimate) else float("nan"),
                "measured_ser": float(getattr(self, "_last_measured_ser", float("nan"))),
                "fec_bit_ber": float(getattr(self, "_last_fec_bit_ber", float("nan"))),
                "raw_bit_ber": float(getattr(self, "_last_raw_bit_ber", float("nan"))),
                "ser_errors": int(getattr(self._last_known_symbol_metrics, "ser_errors", 0)),
                "ser_symbols": int(getattr(self._last_known_symbol_metrics, "ser_symbols", 0)),
                "ser_errors_total": int(getattr(self, "_ser_errors_total", 0)),
                "ser_symbols_total": int(getattr(self, "_ser_symbols_total", 0)),
                "data_aided_evm_percent": float(getattr(self._last_known_symbol_metrics, "data_aided_evm_percent", float("nan"))),
                "decision_directed_evm_percent": float(getattr(self._last_known_symbol_metrics, "decision_directed_evm_percent", float("nan"))),
                "htf_leakage": float(self.last_htf_nmse),
                "cond_h_cross": float(self.last_cond_h_cross),
                "noise_var": float(self.last_noise_var),
                "evm_instant_percent": float(self.last_evm_instant_percent),
                "evm_average_percent": float(self.last_evm_average_percent),
                "evm_average_count": len(self._evm_history),
                "residual_gain_abs": float(self.last_residual_gain_abs),
                "residual_phase_deg": float(self.last_residual_phase_deg),
                # Sub-sample RX timing residual and whether this frame was
                # interpolated.  A bench link leaves up to half a sample of
                # group delay that the integer preamble search cannot remove.
                "frac_delay_samples": float(getattr(self, "last_frac_delay_samples", float("nan"))),
                "frac_delay_fractional": float(getattr(self, "last_frac_delay_fractional", float("nan"))),
                "frac_delay_magnitude": float(getattr(self, "last_frac_delay_magnitude", float("nan"))),
                "frac_delay_applied": bool(getattr(self, "last_frac_delay_applied", False)),
                "frac_delay_correction_count": int(getattr(self, "_frac_delay_corrections", 0)),
                "analog_bandwidth_hz": float(getattr(self, "_analog_bandwidth_actual", 0.0) or 0.0),
                "training_probe_guard_len": int(self.training_probe_guard_len),
                "evm_average_frames": int(self.evm_average_frames),
                "rx_samples_seen": int(self._rx_samples_seen),
                "rx_last_new_samples": int(getattr(self, "_rx_last_new_samples", 0)),
                "rx_stream_updates": int(getattr(self, "_rx_stream_updates", 0)),
                "rx_latest_window_len": int(getattr(self, "_rx_latest_window_len", 0)),
                "rx_overflow_count": int(getattr(self, "_rx_overflow_count", 0)),
                "rx_last_overflow_samples": int(getattr(self, "_rx_last_overflow_samples", 0)),
                "rx_overflow_reason": str(getattr(self, "_rx_overflow_reason", "")),
                "rx_overflow_threshold": int(getattr(self, "_rx_overflow_threshold", 0)),
                "rx_processing_gap_count": int(getattr(self, "_rx_processing_gap_count", 0)),
                "rx_last_processing_gap_samples": int(getattr(self, "_rx_last_processing_gap_samples", 0)),
                "rx_processing_gap_reason": str(getattr(self, "_rx_processing_gap_reason", "")),
                "rx_probe_continuity": str(getattr(self, "_rx_probe_continuity", "unknown")),
                "rx_probe_continuity_reason": str(getattr(self, "_rx_probe_continuity_reason", "")),
                "rx_probe_last_abs_est": int(getattr(self, "_rx_probe_last_abs_est", 0)),
                "rx_probe_last_delta": int(getattr(self, "_rx_probe_last_delta", 0)),
                "rx_probe_last_vector_size": int(getattr(self, "_rx_probe_last_vector_size", 0)),
                "rx_probe_generation": int(getattr(self, "_rx_probe_generation", 0)),
                "rx_acquisition_epoch": int(getattr(self, "_rx_acquisition_epoch", 0)),
                "rx_probe_stale_count": int(getattr(self, "_rx_probe_stale_count", 0)),
                # Explicit quality tiers.  ``decode_ok``/``frame_ok`` remain
                # compatibility aliases, while these fields distinguish CRC,
                # soft symbol quality, and a gap-free business result.
                "crc_ok": bool(getattr(self, "last_crc_ok", self._decode_ok)),
                "symbol_quality": str(getattr(self, "last_symbol_quality", "none")),
                "effectively_ok": bool(getattr(self, "last_effectively_ok", self.last_frame_ok)),
                "rx_spectrum_stale": bool(getattr(self, "_rx_spectrum_stale", True)),
                "rx_spectrum_stale_sec": float(getattr(self, "_rx_spectrum_stale_sec", float("inf"))),
                "rx_input_rms": float(getattr(self, "_rx_input_rms", float("nan"))),
                "rx_input_peak": float(getattr(self, "_rx_input_peak", float("nan"))),
                "constellation_source": str(getattr(self, "_last_constellation_source", "none")),
                "constellation_is_good": bool(getattr(self, "_last_constellation_is_good", False)),
                "constellation_good": bool(getattr(self, "_last_constellation_is_good", False)),
                "constellation_points": int(np.asarray(getattr(self, "_latest_constellation", np.zeros(0)), dtype=np.complex64).size),
                "constellation_post_eq_points": int(np.asarray(getattr(self, "_latest_constellation_post_eq", np.zeros(0)), dtype=np.complex64).size),
                "constellation_pre_eq_points": int(np.asarray(getattr(self, "_latest_constellation_pre_eq", np.zeros(0)), dtype=np.complex64).size),
                "constellation_tf_points": int(np.asarray(getattr(self, "_latest_constellation_tf", np.zeros(0)), dtype=np.complex64).size),
                # v17.1 visibility counters: these tick visibly while running
                # so the UI can tell the worker is alive even if a plot is
                # otherwise quiet.
                "frames_processed": int(self._frames_processed),
                "frames_decode_ok": int(self._frames_decode_ok),
                "monitor_cycles": int(self._monitor_cycles),
                "tx_buf_size": len(self._tx_buffer),
                "rx_buf_size": len(self._rx_buffer),
                "debug_seq": int(self._debug_seq),
                "alpha_beta_surface_points": int(sum(1 for _cell in getattr(self, "_ab_metric_history", {}).values() if bool(_cell.get("finalized", False)))),
                "alpha_beta_surface_partial_points": int(sum(1 for _cell in getattr(self, "_ab_metric_history", {}).values() if not bool(_cell.get("finalized", False)))),
                "alpha_beta_surface_context_key": repr(getattr(self, "_ab_surface_context_key", ())),
                "adaptive_alpha_beta": adaptive_ab,
                "adaptive_alpha_beta_enabled": bool(adaptive_ab.get("enabled", False)),
                "adaptive_alpha_beta_state": str(adaptive_ab.get("state", "disabled")),
                "adaptive_alpha_beta_ready": bool(adaptive_ab.get("ready", False)),
                "adaptive_alpha_beta_pending": bool(adaptive_ab.get("pending", False)),
                "gmi_adaptation": gmi_adaptation,
                "gmi_evidence": gmi_evidence,
                "gmi_adaptive_enabled": bool(gmi_adaptation.get("enabled", False)),
                "gmi_receiver_mode": str(gmi_adaptation.get("receiver_mode", self.gmi_receiver_mode)),
                "gmi_resource_id": str(gmi_adaptation.get("resource_id", "")),
                "gmi_library_id": str(gmi_adaptation.get("library_id", "")),
                "gmi_current_token_id": str(gmi_adaptation.get("current_token_id", "")),
                "gmi_candidate_token_id": str(gmi_adaptation.get("candidate_token_id", "")),
                "gmi_gain_lower_nats": float(gmi_adaptation.get("gain_lower_nats", 0.0)),
                "gmi_threshold_nats": float(gmi_adaptation.get("threshold_nats", 0.0)),
                "gmi_decision_reason": str(gmi_adaptation.get("reason", "")),
                "adaptive_recommendation_seq": int(adaptive_ab.get("recommendation_seq", 0)),
                "adaptive_recommended_alpha": float(adaptive_ab.get("recommended_alpha", float("nan"))),
                "adaptive_recommended_beta": float(adaptive_ab.get("recommended_beta", float("nan"))),
                "adaptive_predicted_ser_current": float(adaptive_ab.get("predicted_ser_current", float("nan"))),
                "adaptive_predicted_ser_best": float(adaptive_ab.get("predicted_ser_best", float("nan"))),
                "adaptive_predicted_improvement_db": float(adaptive_ab.get("predicted_improvement_db", float("nan"))),
                "adaptive_predicted_snr_db": float(adaptive_ab.get("predicted_snr_db", float("nan"))),
                "adaptive_active_step": float(adaptive_ab.get("active_step", getattr(self, "_adaptive_active_step", 0.25))),
                "adaptive_next_active_step": float(adaptive_ab.get("next_active_step", getattr(self, "_adaptive_active_step", 0.25))),
                "adaptive_selected_direction": str(adaptive_ab.get("selected_direction", "none")),
                "adaptive_alpha_observable": bool(adaptive_ab.get("alpha_observable", False)),
                "adaptive_beta_observable": bool(adaptive_ab.get("beta_observable", False)),
                "adaptive_alpha_span": float(adaptive_ab.get("alpha_span", float("nan"))),
                "adaptive_beta_span": float(adaptive_ab.get("beta_span", float("nan"))),
                "tx_peak_limited": bool(getattr(self, "_tx_peak_limited", False)),
                "tx_cycle_rms": float(getattr(self._tx_power_metrics, "cycle_rms", float("nan"))),
                "tx_data_rms": float(getattr(self._tx_power_metrics, "data_rms", float("nan"))),
                "tx_peak": float(getattr(self._tx_power_metrics, "peak", float("nan"))),
                "tx_papr_db": float(getattr(self._tx_power_metrics, "papr_db", float("nan"))),
                "tx_power_target_rms": float(getattr(self._tx_power_metrics, "target_rms", float("nan"))),
                "tx_power_safe_rms": float(getattr(self._tx_power_metrics, "safe_rms", float("nan"))),
                "tx_power_backoff_db": float(getattr(self._tx_power_metrics, "backoff_db", float("nan"))),
                "tx_power_contract_id": str(getattr(self._tx_power_metrics, "contract_id", "")),
                "tx_power_contract": (self._tx_power_contract.as_dict()
                                      if self._tx_power_contract is not None else None),
                "adaptive_stable_count": int(adaptive_ab.get("stable_count", 0)),
                "adaptive_stable_required": int(adaptive_ab.get("stable_required", 0)),
                "adaptive_htf_source": str(adaptive_ab.get("htf_source", "")),
                "adaptive_search_seconds": float(adaptive_ab.get("search_seconds", float("nan"))),
                "adaptive_last_error": str(adaptive_ab.get("last_error", "")),
                "adaptive_validation": dict(adaptive_ab.get("validation", {}) or {}),
                "adaptive_validation_state": str(adaptive_ab.get("validation_state", "idle")),
                "adaptive_validation_measured": dict(adaptive_ab.get("validation_measured", {}) or {}),
                "adaptive_validation_reason": str(adaptive_ab.get("validation_reason", "")),
                "rx_probe_mode": str(self._rx_probe_mode),
                "rx_probe_len": int(self._rx_probe_len),
                "process_interval_ms": float(self.process_interval_sec * 1000.0),
                "tx_min_waveform_duration_ms": float(getattr(self, "tx_min_waveform_duration_ms", 0.0)),
                "tx_max_waveform_samples": int(getattr(self, "tx_max_waveform_samples", 0)),
                "tx_waveform_samples": int(np.asarray(getattr(self, "_tx_waveform", np.zeros(0)), dtype=np.complex64).size),
                "tx_base_cycle_len": int(getattr(self, "_tx_base_cycle_len", 0)),
                "tx_uhd_repeats": int(getattr(self, "_tx_uhd_repeats", 1)),
                "tx_tdl_prerendered": bool(getattr(self, "_tx_tdl_prerendered", False)),
                "tx_prerender_tdl_before_rf": bool(getattr(self, "tx_prerender_tdl_before_rf", True)),
                "coding_scheme": str(getattr(self, "coding_scheme", "none")),
                "coding_summary": self._coding_summary(),
                "coding_interleaver": bool(getattr(self, "coding_interleaver", False)),
                "tx_coded_bits_len": int(getattr(self, "_tx_coded_bits_len", 0)),
                "tx_uncoded_bits_len": int(getattr(self, "_tx_uncoded_bits_len", 0)),
                "requested_channel_estimator": str(getattr(self, "requested_channel_estimator", self.channel_estimator)),
                "effective_channel_estimator": str(getattr(self, "channel_estimator", "")),
                "estimator_effective_reason": str(getattr(self, "estimator_effective_reason", "")),
                "fdidm_transform_impl": "fft_4_dft_sum_for_fdit_ifdit",
                "full_htf_update_interval_frames": int(self.full_htf_update_interval_frames),
                "full_htf_once": bool(self.full_htf_once),
                "full_htf_cached": bool(self._cached_htf_full is not None),
                "full_htf_estimates": int(self._full_htf_estimates),
                "use_tdl_param_htf": bool(getattr(self, "use_tdl_param_htf", False)),
                "use_tdl_param": bool(getattr(self, "use_tdl_param_htf", False)),
                "tdl_param_fit_nmse": float(getattr(self, "_last_tdl_param_fit_nmse", float("nan"))),
                "tdl_param_nmse": float(getattr(self, "_last_tdl_param_fit_nmse", float("nan"))),
                "tdl_param_path_count": int(getattr(self, "last_tdl_param_path_count", 0)),
                "tdl_param_rank": int(getattr(self, "last_tdl_param_rank", 0)),
                "tdl_param_cond": float(getattr(self, "last_tdl_param_cond", float("nan"))),
                "tdl_param_ridge": float(getattr(self, "tdl_param_ridge", 0.0)),
                "tdl_param_prune_db": float(getattr(self, "tdl_param_prune_db", -90.0)),
                "tdl_param_num_sinusoids": int(getattr(self, "tdl_param_num_sinusoids", 8)),
                "tdl_param_max_paths": int(getattr(self, "tdl_param_max_paths", 96)),
                "constellation_quality": str(getattr(self, "last_constellation_quality", "unknown")),
                "rx_frame_samples": int(np.asarray(getattr(self, "_latest_rx_frame_samples", []), dtype=np.complex64).size),
                "rx_data_samples": int(np.asarray(getattr(self, "_latest_rx_data_samples", []), dtype=np.complex64).size),
                "rx_pilot_samples": int(np.asarray(getattr(self, "_latest_rx_pilot_samples", []), dtype=np.complex64).size),
                "usrp_buffer_frames": int(self.usrp_buffer_frames),
                "pilot_fit_nmse": float(getattr(self._last_pilot_fit_metrics, "fit_nmse", float("nan"))),
                "pilot_residual_sinr_db": float(getattr(self._last_pilot_fit_metrics, "residual_sinr_db", float("nan"))),
                "pilot_residual_power": float(getattr(self._last_pilot_fit_metrics, "residual_power", float("nan"))),
                "pilot_fitted_power": float(getattr(self._last_pilot_fit_metrics, "fitted_power", float("nan"))),
                "frame_structure": self._frame_structure_evidence(),
            }

    def get_status(self) -> Dict[str, Any]:
        snap = self.get_debug_snapshot()
        stats = self.get_decode_stats()
        # Before the first decoded frame there is no measured CFO yet, but the
        # preamble geometry already defines a finite unambiguous CFO range.
        # Do not expose the reset sentinel (NaN) to the UI/log summary.
        cfo_unambiguous_hz = float(getattr(self, "_last_cfo_unambiguous_hz", float("nan")))
        if not np.isfinite(cfo_unambiguous_hz):
            cfo_unambiguous_hz = float(self._preamble_cfo_unambiguous_hz())
        return {
            "status": self._status,
            "waveform": "FDIDM_STRICT_PAPER",
            "chain": self.strict_chain_name,
            "carrier_freq": self.carrier_freq,
            "sample_rate": self.sample_rate,
            "samp_rate": self.samp_rate,
            "subcarrier_spacing": self.subcarrier_spacing,
            "tx_gain": self.tx_gain,
            "rx_gain": self.rx_gain,
            "gain_limits_db": {
                "tx_min": float(FDIDM_GAIN_MIN_DB),
                "tx_max": float(FDIDM_GAIN_MAX_DB),
                "rx_min": float(FDIDM_GAIN_MIN_DB),
                "rx_max": float(FDIDM_GAIN_MAX_DB),
            },
            "tx_gain_min_db": float(FDIDM_GAIN_MIN_DB),
            "tx_gain_max_db": float(FDIDM_GAIN_MAX_DB),
            "rx_gain_min_db": float(FDIDM_GAIN_MIN_DB),
            "rx_gain_max_db": float(FDIDM_GAIN_MAX_DB),
            "device_type": self.device_type,
            "device_args": self._usrp_args,
            "rf_tx_port": str(snap.get("rf_tx_port", f"A:{self.tx_antenna}")),
            "rf_rx_port": str(snap.get("rf_rx_port", f"A:{self.rx_antenna}")),
            "mod_order": self.mod_order,
            "equalizer": self.equalizer,
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "fdidm_alpha": float(self.alpha),
            "fdidm_beta": float(self.beta),
            "adaptive_alpha_beta": snap.get("adaptive_alpha_beta", {}),
            "adaptive_alpha_beta_enabled": bool(snap.get("adaptive_alpha_beta_enabled", False)),
            "adaptive_alpha_beta_state": str(snap.get("adaptive_alpha_beta_state", "disabled")),
            "adaptive_alpha_beta_ready": bool(snap.get("adaptive_alpha_beta_ready", False)),
            "adaptive_alpha_beta_pending": bool(snap.get("adaptive_alpha_beta_pending", False)),
            "gmi_adaptation": dict(snap.get("gmi_adaptation", {}) or {}),
            "gmi_evidence": dict(snap.get("gmi_evidence", {}) or {}),
            "gmi_adaptive_enabled": bool(snap.get("gmi_adaptive_enabled", False)),
            "gmi_receiver_mode": str(snap.get("gmi_receiver_mode", "diagonal")),
            "gmi_resource_id": str(snap.get("gmi_resource_id", "")),
            "gmi_library_id": str(snap.get("gmi_library_id", "")),
            "gmi_current_token_id": str(snap.get("gmi_current_token_id", "")),
            "gmi_candidate_token_id": str(snap.get("gmi_candidate_token_id", "")),
            "gmi_gain_lower_nats": float(snap.get("gmi_gain_lower_nats", 0.0)),
            "gmi_threshold_nats": float(snap.get("gmi_threshold_nats", 0.0)),
            "gmi_decision_reason": str(snap.get("gmi_decision_reason", "")),
            "adaptive_recommendation_seq": int(snap.get("adaptive_recommendation_seq", 0)),
            "adaptive_recommended_alpha": float(snap.get("adaptive_recommended_alpha", float("nan"))),
            "adaptive_recommended_beta": float(snap.get("adaptive_recommended_beta", float("nan"))),
            "adaptive_predicted_ser_current": float(snap.get("adaptive_predicted_ser_current", float("nan"))),
            "adaptive_predicted_ser_best": float(snap.get("adaptive_predicted_ser_best", float("nan"))),
            "adaptive_predicted_improvement_db": float(snap.get("adaptive_predicted_improvement_db", float("nan"))),
            "adaptive_predicted_snr_db": float(snap.get("adaptive_predicted_snr_db", float("nan"))),
            "adaptive_stable_count": int(snap.get("adaptive_stable_count", 0)),
            "adaptive_stable_required": int(snap.get("adaptive_stable_required", 0)),
            "adaptive_htf_source": str(snap.get("adaptive_htf_source", "")),
            "adaptive_search_seconds": float(snap.get("adaptive_search_seconds", float("nan"))),
            "adaptive_last_error": str(snap.get("adaptive_last_error", "")),
            "adaptive_validation": dict(snap.get("adaptive_validation", {}) or {}),
            "adaptive_validation_state": str(snap.get("adaptive_validation_state", "idle")),
            "adaptive_validation_measured": dict(snap.get("adaptive_validation_measured", {}) or {}),
            "adaptive_validation_reason": str(snap.get("adaptive_validation_reason", "")),
            "fdidm_m": int(self.M),
            "fdidm_n": int(self.N),
            "cp_len": int(self.cp_len),
            # Expose the actual runtime preamble geometry.  The hardware path
            # selects a longer repeated half after UHD is available, while
            # deterministic offline fixtures may request a shorter value.
            "sync_half_len": int(self.sync_half_len),
            "sync_len": int(self.sync_len),
            "preamble_cfo_period_hz": float(self._preamble_cfo_period_hz()),
            "preamble_cfo_unambiguous_hz": float(self._preamble_cfo_unambiguous_hz()),
            "frame_len": int(self.frame_len),
            "htf_training_blocks": int(self.htf_training_blocks),
            "full_htf_order": int(self.M * self.N),
            "channel_estimator": self.channel_estimator,
            "effective_channel_estimator": self.channel_estimator,
            "requested_channel_estimator": str(getattr(self, "requested_channel_estimator", self.channel_estimator)),
            "estimator_effective_reason": str(getattr(self, "estimator_effective_reason", "")),
            "fdidm_transform_impl": "fft_4_dft_sum_for_fdit_ifdit",
            "use_full_htf": bool(self.use_full_htf),
            "full_htf_update_interval_frames": int(self.full_htf_update_interval_frames),
            "full_htf_once": bool(self.full_htf_once),
            "full_htf_cached": bool(snap.get("full_htf_cached", False)),
            "full_htf_estimates": int(snap.get("full_htf_estimates", 0)),
            "use_tdl_param_htf": bool(snap.get("use_tdl_param_htf", False)),
            "use_tdl_param": bool(snap.get("use_tdl_param", snap.get("use_tdl_param_htf", False))),
            "tdl_param_fit_nmse": float(snap.get("tdl_param_fit_nmse", float("nan"))),
            "tdl_param_nmse": float(snap.get("tdl_param_nmse", snap.get("tdl_param_fit_nmse", float("nan")))),
            "tdl_param_path_count": int(snap.get("tdl_param_path_count", 0)),
            "tdl_param_rank": int(snap.get("tdl_param_rank", 0)),
            "tdl_param_cond": float(snap.get("tdl_param_cond", float("nan"))),
            "tdl_param_ridge": float(snap.get("tdl_param_ridge", getattr(self, "tdl_param_ridge", 0.0))),
            "tdl_param_prune_db": float(snap.get("tdl_param_prune_db", getattr(self, "tdl_param_prune_db", -90.0))),
            "tdl_param_num_sinusoids": int(snap.get("tdl_param_num_sinusoids", getattr(self, "tdl_param_num_sinusoids", 8))),
            "tdl_param_max_paths": int(snap.get("tdl_param_max_paths", getattr(self, "tdl_param_max_paths", 96))),
            "rx_overflow_count": int(snap.get("rx_overflow_count", 0)),
            "rx_last_overflow_samples": int(snap.get("rx_last_overflow_samples", 0)),
            "rx_overflow_reason": str(snap.get("rx_overflow_reason", "")),
            "rx_overflow_threshold": int(snap.get("rx_overflow_threshold", 0)),
            "rx_processing_gap_count": int(snap.get("rx_processing_gap_count", 0)),
            "rx_last_processing_gap_samples": int(snap.get("rx_last_processing_gap_samples", 0)),
            "rx_processing_gap_reason": str(snap.get("rx_processing_gap_reason", "")),
            "rx_acquisition_epoch": int(snap.get("rx_acquisition_epoch", 0)),
            "rx_input_rms": float(snap.get("rx_input_rms", float("nan"))),
            "rx_input_peak": float(snap.get("rx_input_peak", float("nan"))),
            "constellation_quality": str(snap.get("constellation_quality", "unknown")),
            "rx_frame_samples": int(snap.get("rx_frame_samples", 0)),
            "rx_data_samples": int(snap.get("rx_data_samples", 0)),
            "rx_pilot_samples": int(snap.get("rx_pilot_samples", 0)),
            "process_interval_ms": float(snap.get("process_interval_ms", self.process_interval_sec * 1000.0)),
            "usrp_buffer_frames": int(snap.get("usrp_buffer_frames", self.usrp_buffer_frames)),
            "tx_min_waveform_duration_ms": float(snap.get("tx_min_waveform_duration_ms", self.tx_min_waveform_duration_ms)),
            "tx_max_waveform_samples": int(snap.get("tx_max_waveform_samples", self.tx_max_waveform_samples)),
            "tx_waveform_samples": int(snap.get("tx_waveform_samples", np.asarray(self._tx_waveform).size)),
            "tx_base_cycle_len": int(snap.get("tx_base_cycle_len", getattr(self, "_tx_base_cycle_len", 0))),
            "tx_uhd_repeats": int(snap.get("tx_uhd_repeats", getattr(self, "_tx_uhd_repeats", 1))),
            "tx_tdl_prerendered": bool(snap.get("tx_tdl_prerendered", getattr(self, "_tx_tdl_prerendered", False))),
            "tx_prerender_tdl_before_rf": bool(snap.get("tx_prerender_tdl_before_rf", getattr(self, "tx_prerender_tdl_before_rf", True))),
            "tx_cycle_rms": float(snap.get("tx_cycle_rms", float("nan"))),
            "tx_data_rms": float(snap.get("tx_data_rms", float("nan"))),
            "tx_peak": float(snap.get("tx_peak", float("nan"))),
            "tx_papr_db": float(snap.get("tx_papr_db", float("nan"))),
            "tx_power_target_rms": float(snap.get("tx_power_target_rms", float("nan"))),
            "tx_power_safe_rms": float(snap.get("tx_power_safe_rms", float("nan"))),
            "tx_power_backoff_db": float(snap.get("tx_power_backoff_db", float("nan"))),
            "tx_peak_limited": bool(snap.get("tx_peak_limited", False)),
            "tx_power_contract_id": str(snap.get("tx_power_contract_id", "")),
            "tx_power_contract": snap.get("tx_power_contract"),
            "coding_scheme": str(snap.get("coding_scheme", getattr(self, "coding_scheme", "none"))),
            "coding_summary": str(snap.get("coding_summary", self._coding_summary())),
            "coding_interleaver": bool(snap.get("coding_interleaver", getattr(self, "coding_interleaver", False))),
            "tx_coded_bits_len": int(snap.get("tx_coded_bits_len", getattr(self, "_tx_coded_bits_len", 0))),
            "tx_uncoded_bits_len": int(snap.get("tx_uncoded_bits_len", getattr(self, "_tx_uncoded_bits_len", 0))),
            "channel_mode": str(self.channel_mode),
            "software_channel_enabled": bool(self._software_channel_enabled()),
            "rf_path_enabled": bool(self._rf_path_enabled()),
            "tdl_before_rf": bool(self._tdl_before_rf_enabled()),
            "tdl_after_rf": bool(self._tdl_after_rf_enabled()),
            "tdl_model": str(self._tdl_model_for_current_mode() or "off"),
            "tdl_rms_delay_spread_ns": float(self.tdl_rms_delay_spread_ns),
            "tdl_doppler_hz": float(self.tdl_doppler_hz),
            "tdl_doppler_spread_hz": float(self.tdl_doppler_spread_hz),
            "tdl_snr_db": float(self.tdl_snr_db),
            "tdl_injected_snr_db": float(self.tdl_snr_db),
            "tdl_seed": int(self.tdl_seed),
            "tdl_normalize_power": bool(self.tdl_normalize_power),
            "tx_frame_count": int(self.tx_frame_count),
            "tx_cycle_frame_count": int(getattr(self, "_tx_cycle_frame_count", self.tx_frame_count)),
            "inter_frame_guard_len": int(self.inter_frame_guard_len),
            "last_error": self._last_error,
            "last_info": self._last_info,
            "frame_ok": snap["frame_ok"],
            "crc_ok": bool(snap.get("crc_ok", snap.get("decode_ok", False))),
            "symbol_quality": str(snap.get("symbol_quality", "none")),
            "effectively_ok": bool(snap.get("effectively_ok", snap["frame_ok"])),
            "reason": snap["reason"],
            "sync_metric": snap["sync_metric"],
            "preamble_reliable": bool(snap.get("preamble_reliable", False)),
            "preamble_refine_min_score": float(snap.get("preamble_refine_min_score", getattr(self, "preamble_refine_min_score", 0.20))),
            "preamble_reject_count": int(snap.get("preamble_reject_count", 0)),
            "evm_valid": bool(snap.get("preamble_reliable", False) and np.isfinite(float(snap.get("evm_instant_percent", float("nan"))))),
            "cfo_est_hz": snap["cfo_est_hz"],
            "cfo_preamble_hz": snap.get("cfo_preamble_hz", snap["cfo_est_hz"]),
            "cfo_source": snap.get("cfo_source", "preamble"),
            "cfo_alias_hz": float(snap.get("cfo_alias_hz", getattr(self, "_last_cfo_alias_hz", float("nan")))),
            "cfo_scan_score": float(snap.get("cfo_scan_score", getattr(self, "_last_cfo_scan_score", float("nan")))),
            "cfo_unambiguous_hz": cfo_unambiguous_hz,
            "residual_cfo_hz": float(snap.get("residual_cfo_hz", getattr(self, "last_residual_cfo_hz", 0.0))),
            "residual_cfo_confidence": float(snap.get("residual_cfo_confidence", getattr(self, "last_residual_cfo_confidence", 0.0))),
            "residual_cfo_pair_count": int(snap.get("residual_cfo_pair_count", getattr(self, "last_residual_cfo_pair_count", 0))),
            "residual_cfo_phase_std_rad": float(snap.get("residual_cfo_phase_std_rad", getattr(self, "last_residual_cfo_phase_std_rad", float("nan")))),
            "residual_cfo_accepted": bool(snap.get("residual_cfo_accepted", getattr(self, "last_residual_cfo_accepted", False))),
            "residual_cfo_reject_reason": str(snap.get("residual_cfo_reject_reason", getattr(self, "last_residual_cfo_reject_reason", ""))),
            "cfo_search_enable": bool(getattr(self, "cfo_search_enable", True)),
            "cfo_search_max_hz": float(getattr(self, "cfo_search_max_hz", 0.0)),
            "residual_cfo_max_hz": float(getattr(self, "residual_cfo_max_hz", 0.0)),
            "startup_settle_ms": float(getattr(self, "startup_settle_sec", 0.0) * 1000.0),
            "startup_settle_windows": int(getattr(self, "startup_settle_windows", 0)),
            "startup_settling": bool(snap.get("startup_settling", False)),
            "cfo_scan_min_score": float(getattr(self, "cfo_scan_min_score", 0.55)),
            "cfo_scan_jump_guard_hz": float(getattr(self, "cfo_scan_jump_guard_hz", 12000.0)),
            "cfo_last_good_hz": float(snap.get("cfo_last_good_hz", getattr(self, "_last_good_cfo_hz", float("nan")))),
            "parameter_limits": self.compute_parameter_limits(),
            "estimator_forced_reason": str(getattr(self, "_estimator_forced_reason", "")),
            "auto_tdl_param_for_software": bool(getattr(self, "auto_tdl_param_for_software", True)),
            "ber": snap["ber"],
            "measured_ser": float(snap.get("measured_ser", float("nan"))),
            "ser_errors": int(snap.get("ser_errors", 0)),
            "ser_symbols": int(snap.get("ser_symbols", 0)),
            "ser_errors_total": int(snap.get("ser_errors_total", 0)),
            "ser_symbols_total": int(snap.get("ser_symbols_total", 0)),
            "fec_bit_ber": snap.get("fec_bit_ber", snap["ber"]),
            "raw_bit_ber": snap.get("raw_bit_ber", float("nan")),
            "htf_leakage": snap["htf_leakage"],
            "cond_h_cross": snap["cond_h_cross"],
            "noise_var": snap["noise_var"],
            "evm_percent": snap["evm_average_percent"],
            "evm_instant_percent": snap["evm_instant_percent"],
            "evm_average_percent": snap["evm_average_percent"],
            "evm_average_count": snap["evm_average_count"],
            "evm_average_frames": snap["evm_average_frames"],
            "data_aided_evm_percent": float(snap.get("data_aided_evm_percent", float("nan"))),
            "decision_directed_evm_percent": float(snap.get("decision_directed_evm_percent", snap["evm_average_percent"])),
            "pilot_fit_nmse": float(snap.get("pilot_fit_nmse", float("nan"))),
            "pilot_residual_sinr_db": float(snap.get("pilot_residual_sinr_db", float("nan"))),
            "pilot_residual_power": float(snap.get("pilot_residual_power", float("nan"))),
            "pilot_fitted_power": float(snap.get("pilot_fitted_power", float("nan"))),
            "frame_structure": dict(snap.get("frame_structure", {}) or {}),
            "rx_samples_seen": snap["rx_samples_seen"],
            "rx_stream_updates": int(snap.get("rx_stream_updates", 0)),
            "rx_latest_window_len": int(snap.get("rx_latest_window_len", 0)),
            # Probe continuity metadata is part of the hardware evidence
            # contract.  Keep it visible in the status API so consumers can
            # distinguish contiguous samples from stale/gapped probe reads.
            "rx_probe_continuity": str(snap.get("rx_probe_continuity", "unknown")),
            "rx_probe_continuity_reason": str(snap.get("rx_probe_continuity_reason", "")),
            "rx_probe_last_abs_est": int(snap.get("rx_probe_last_abs_est", 0)),
            "rx_probe_last_delta": int(snap.get("rx_probe_last_delta", 0)),
            "rx_probe_last_vector_size": int(snap.get("rx_probe_last_vector_size", 0)),
            "rx_probe_generation": int(snap.get("rx_probe_generation", 0)),
            "rx_probe_stale_count": int(snap.get("rx_probe_stale_count", 0)),
            "constellation_good": bool(snap.get("constellation_good", snap.get("constellation_is_good", False))),
            "constellation_post_eq_points": int(snap.get("constellation_post_eq_points", 0)),
            "constellation_tf_points": int(snap.get("constellation_tf_points", 0)),
            "residual_gain_abs": snap["residual_gain_abs"],
            "residual_phase_deg": snap["residual_phase_deg"],
            "frac_delay_samples": float(snap.get("frac_delay_samples", float("nan"))),
            "frac_delay_fractional": float(snap.get("frac_delay_fractional", float("nan"))),
            "frac_delay_magnitude": float(snap.get("frac_delay_magnitude", float("nan"))),
            "frac_delay_applied": bool(snap.get("frac_delay_applied", False)),
            "frac_delay_correction_count": int(snap.get("frac_delay_correction_count", 0)),
            "analog_bandwidth_hz": float(snap.get("analog_bandwidth_hz", 0.0)),
            "training_probe_guard_len": snap["training_probe_guard_len"],
            # v17.1 - visible "is the worker alive?" counters
            "frames_processed": snap["frames_processed"],
            "frames_decode_ok": snap["frames_decode_ok"],
            "monitor_cycles": snap["monitor_cycles"],
            "tx_buf_size": snap["tx_buf_size"],
            "rx_buf_size": snap["rx_buf_size"],
            "debug_seq": snap["debug_seq"],
            "alpha_beta_surface_points": int(snap.get("alpha_beta_surface_points", 0)),
            "alpha_beta_surface_partial_points": int(snap.get("alpha_beta_surface_partial_points", 0)),
            "alpha_beta_surface_context_key": str(snap.get("alpha_beta_surface_context_key", "")),
            "needs_top_block_rebuild": bool(self._needs_top_block_rebuild),
            "rx_probe_mode": snap.get("rx_probe_mode", str(self._rx_probe_mode)),
            "rx_probe_len": snap.get("rx_probe_len", int(self._rx_probe_len)),
            "decode_ok": stats["decode_ok"],
            "match_bytes": stats["match_bytes"],
            "expected_bytes": stats["expected_bytes"],
            "match_ratio": stats["match_ratio"],
            "equalizer_warning": self.last_equalizer_warning,
        }

    def get_last_error(self) -> str:
        return self._last_error


# ---------------------------------------------------------------------------
# 阶段6：统一硬件后端兼容壳
# ---------------------------------------------------------------------------
class FDIDMHardwareTest:
    """兼容壳：委托 _LegacyFDIDMHardwareTest，公开接口不变。"""

    def __init__(self, *args, backend=None, **kwargs):
        self._backend = backend if backend is not None else _LegacyFDIDMHardwareTest(*args, **kwargs)

    def __getattr__(self, name):
        backend = self.__dict__.get("_backend")
        if backend is not None and hasattr(backend, name):
            return getattr(backend, name)
        raise AttributeError(name)


if __name__ == "__main__":
    tb = FDIDMHardwareTest(fdidm_m=16, fdidm_n=16, channel_mode="tdl_a_rf")
    st = tb.get_status()
    print(f"Channel-adaptive FDIDM hardware ready: chain={st['chain']}, channel={st['channel_mode']}, "
          f"coding={st['coding_summary']}, tx_vector={st['tx_waveform_samples']} samples, "
          f"frame_len={st['frame_len']} samples "
          f"({st['frame_len'] / st['sample_rate'] * 1000:.2f} ms at {st['sample_rate'] / 1e6:.2f} MHz)")
