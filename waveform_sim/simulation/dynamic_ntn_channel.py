"""Waveform-independent, replayable SISO NTN evolution and sample propagation.

The PDP stays fixed. Pass-dependent frequency is integrated analytically before
phase evaluation, so random access and block boundaries do not reset fading.
This finite-SOS/FIR educational model is not a certified channel emulator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from typing import Mapping
import uuid

import numpy as np

from .leo_ntn_channel import C_LIGHT, NTN_PROFILES


MODEL_VERSION = "dynamic-ntn-sos-fir-v1"
FIR_LENGTH = 9
NUMERICAL_DELAY_SAMPLES = 4


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _readonly(value, dtype=float):
    array = np.ascontiguousarray(value, dtype=dtype)
    # A bytes-backed array cannot be made writable by a caller either.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class DynamicNTNConfig:
    profile: str = "NTN-TDLC5-200"
    carrier_frequency_hz: float = 2e9
    sample_rate_hz: float = 960_000.0
    duration_s: float = .02
    velocity_kmh: float = 27_000.0
    compensation_ratio: float = .999
    residual_cfo_hz: float = 0.0
    seed: int = 42
    progress_knots: tuple = (0.0, .5, 1.0)
    radial_projection_values: tuple = (1.0, 0.0, -1.0)
    doppler_spread_hz_values: tuple | None = None
    path_loss_db_values: tuple = (12.0, 0.0, 12.0)
    stage_bounds: tuple = (.4, .6)
    large_scale_mode: str = "physical"
    scatter_components: int = 32

    def validated(self):
        profile = str(self.profile).upper().replace("_", "-").strip()
        if profile not in NTN_PROFILES:
            raise ValueError("Unsupported NTN profile")
        numbers = {name: _finite(getattr(self, name), name) for name in (
            "carrier_frequency_hz", "sample_rate_hz", "duration_s", "velocity_kmh",
            "compensation_ratio", "residual_cfo_hz")}
        if any(numbers[name] <= 0 for name in ("carrier_frequency_hz", "sample_rate_hz", "duration_s")):
            raise ValueError("Carrier, sample rate and duration must be positive")
        if numbers["velocity_kmh"] < 0 or not 0 <= numbers["compensation_ratio"] <= 1:
            raise ValueError("Invalid velocity or compensation ratio")
        knots = tuple(_finite(x, "progress_knots") for x in self.progress_knots)
        if len(knots) < 2 or knots[0] != 0 or knots[-1] != 1 or np.any(np.diff(knots) <= 0):
            raise ValueError("Progress knots must increase strictly from 0 to 1")
        curves = {}
        for name in ("radial_projection_values", "doppler_spread_hz_values", "path_loss_db_values"):
            values = getattr(self, name)
            if name == "doppler_spread_hz_values" and values is None:
                values = [NTN_PROFILES[profile].maximum_doppler_hz] * len(knots)
            curve = tuple(_finite(x, name) for x in values)
            if len(curve) != len(knots):
                raise ValueError(f"{name} must match progress_knots")
            curves[name] = curve
        if any(abs(x) > 1 for x in curves["radial_projection_values"]):
            raise ValueError("Signed radial projections must lie in [-1, 1]")
        if any(x < 0 for name in ("doppler_spread_hz_values", "path_loss_db_values") for x in curves[name]):
            raise ValueError("Doppler spread and path loss must be non-negative")
        bounds = tuple(_finite(x, "stage_bounds") for x in self.stage_bounds)
        if len(bounds) != 2 or not 0 < bounds[0] < bounds[1] < 1:
            raise ValueError("Stage boundaries must increase inside (0, 1)")
        mode = str(self.large_scale_mode).lower()
        if mode not in {"physical", "normalized"}:
            raise ValueError("large_scale_mode must be physical or normalized")
        components = _integer(self.scatter_components, "scatter_components", 1)
        if components > 128:
            raise ValueError("scatter_components must not exceed 128")
        orbital_scale = numbers["carrier_frequency_hz"] * (numbers["velocity_kmh"] / 3.6) / C_LIGHT
        common = orbital_scale * (1 - numbers["compensation_ratio"]) * np.asarray(curves["radial_projection_values"]) + numbers["residual_cfo_hz"]
        if not np.isfinite(orbital_scale) or np.any(np.abs(common) + curves["doppler_spread_hz_values"] >= numbers["sample_rate_hz"] / 2):
            raise ValueError("Common residual frequency plus spread exceeds sampling Nyquist range")
        return replace(self, profile=profile, **numbers, seed=_integer(self.seed, "seed"),
                       progress_knots=knots, **curves, stage_bounds=bounds,
                       large_scale_mode=mode, scatter_components=components)


def _curve(config, name, times, integral=False):
    knots = np.asarray(config.progress_knots)
    values = np.asarray(getattr(config, name))
    progress = times / config.duration_s
    if not integral:
        return np.interp(progress, knots, values)
    widths = np.diff(knots)
    cumulative = np.r_[0.0, np.cumsum(widths * (values[:-1] + values[1:]) / 2)]
    segment = np.clip(np.searchsorted(knots, progress, side="right") - 1, 0, len(widths) - 1)
    offset = progress - knots[segment]
    return config.duration_s * (cumulative[segment] + values[segment] * offset
                               + (values[segment + 1] - values[segment]) / widths[segment] * offset**2 / 2)


@dataclass(frozen=True)
class DynamicNTNRunContext:
    config: DynamicNTNConfig
    run_id: str
    trajectory_id: str
    delays_s: np.ndarray
    powers_linear: np.ndarray
    path_types: tuple
    direction_cosines: np.ndarray
    initial_phases_rad: np.ndarray
    source_run_id: str | None = None

    @classmethod
    def create(cls, config):
        config = config.validated()
        profile = NTN_PROFILES[config.profile]
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 7341]))
        shape = (profile.path_count, config.scatter_components)
        directions = np.cos(rng.uniform(-np.pi, np.pi, shape))
        phases = rng.uniform(-np.pi, np.pi, shape)
        for path, kind in enumerate(profile.fading):
            if kind.upper() == "LOS":
                directions[path] = 0
                phases[path, 1:] = 0
        return cls._build(config, directions, phases)

    @classmethod
    def _build(cls, config, directions, phases, source_run_id=None):
        profile = NTN_PROFILES[config.profile]
        shape = (profile.path_count, config.scatter_components)
        directions, phases = np.asarray(directions, dtype=float), np.asarray(phases, dtype=float)
        if directions.shape != shape or phases.shape != shape or not np.all(np.isfinite(phases)) or not np.all(np.isfinite(directions)) or np.any(np.abs(directions) > 1):
            raise ValueError("Invalid trajectory coefficients")
        for path, kind in enumerate(profile.fading):
            if kind.upper() == "LOS" and (np.any(directions[path]) or np.any(phases[path, 1:])):
                raise ValueError("Invalid LOS coefficients")
        powers = 10.0 ** (np.asarray(profile.powers_db) / 10)
        powers /= powers.sum()
        identity = {"version": MODEL_VERSION, "config": asdict(config),
                    "direction_cosines": directions.tolist(), "initial_phases_rad": phases.tolist()}
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return cls(config, uuid.uuid4().hex, hashlib.sha256(encoded).hexdigest(),
                   _readonly(np.asarray(profile.delays_ns) * 1e-9), _readonly(powers),
                   profile.fading, _readonly(directions), _readonly(phases), source_run_id)

    def state_at(self, times_s):
        times = np.asarray(times_s, dtype=float)
        if not np.all(np.isfinite(times)) or np.any(times < 0) or np.any(times > self.config.duration_s):
            raise ValueError("Requested time is outside this trajectory")
        flat = times.reshape(-1)
        cfg = self.config
        orbital_scale = cfg.carrier_frequency_hz * (cfg.velocity_kmh / 3.6) / C_LIGHT
        orbital = orbital_scale * _curve(cfg, "radial_projection_values", flat)
        residual = orbital * (1 - cfg.compensation_ratio) + cfg.residual_cfo_hz
        common_cycles = orbital_scale * (1 - cfg.compensation_ratio) * _curve(cfg, "radial_projection_values", flat, True) + cfg.residual_cfo_hz * flat
        spread_cycles = _curve(cfg, "doppler_spread_hz_values", flat, True)
        loss = _curve(cfg, "path_loss_db_values", flat)
        with np.errstate(under="ignore"):
            large_gain = 10.0 ** (-loss / 20) if cfg.large_scale_mode == "physical" else np.ones(flat.size)
        gains = np.empty((flat.size, len(self.delays_s)), dtype=np.complex128)
        for begin in range(0, flat.size, 8192):
            end = min(flat.size, begin + 8192)
            phases = 2 * np.pi * (common_cycles[begin:end, None, None]
                                 + spread_cycles[begin:end, None, None] * self.direction_cosines[None]) + self.initial_phases_rad[None]
            components = np.exp(1j * phases)
            values = components.sum(axis=2) / math.sqrt(cfg.scatter_components)
            for path, kind in enumerate(self.path_types):
                if kind.upper() == "LOS":
                    values[:, path] = components[:, path, 0]
            gains[begin:end] = values * np.sqrt(self.powers_linear)[None] * large_gain[begin:end, None]
        progress = flat / cfg.duration_s
        stage = np.where(progress < cfg.stage_bounds[0], "Approaching",
                         np.where(progress <= cfg.stage_bounds[1], "Closest Approach", "Receding"))
        result = {"times_s": times, "pass_progress": progress, "stage": stage,
                  "orbital_doppler_hz": orbital, "residual_cfo_hz": residual,
                  "doppler_spread_hz": _curve(cfg, "doppler_spread_hz_values", flat),
                  "path_loss_db": loss, "large_scale_gain": large_gain}
        result = {name: np.asarray(value).reshape(times.shape) for name, value in result.items()}
        result.update(path_gains=gains.reshape(times.shape + (len(self.delays_s),)),
                      delays_s=self.delays_s, powers_linear=self.powers_linear)
        return result

    def gains_at_samples(self, start_sample, count):
        start = _integer(start_sample, "start_sample")
        count = _integer(count, "count")
        return self.state_at((start + np.arange(count)) / self.config.sample_rate_hz)["path_gains"]

    def export_trajectory(self):
        channel = DynamicNTNChannel(self)
        return {"schema": MODEL_VERSION, "run_id": self.run_id, "source_run_id": self.source_run_id,
                "trajectory_id": self.trajectory_id, "config": asdict(self.config),
                "delays_s": self.delays_s.tolist(), "powers_linear": self.powers_linear.tolist(),
                "path_types": list(self.path_types), "direction_cosines": self.direction_cosines.tolist(),
                "initial_phases_rad": self.initial_phases_rad.tolist(),
                "integer_delays": channel.integer_delays.tolist(), "path_kernels": channel.path_kernels.tolist(),
                "fir_length": FIR_LENGTH, "numerical_delay_samples": NUMERICAL_DELAY_SAMPLES,
                "fir_window": "hamming"}

    @classmethod
    def from_trajectory(cls, payload, sample_rate_hz=None):
        if not isinstance(payload, Mapping) or payload.get("schema") != MODEL_VERSION:
            raise ValueError("Unsupported trajectory schema")
        try:
            config = DynamicNTNConfig(**payload["config"]).validated()
            if sample_rate_hz is not None and float(sample_rate_hz) != config.sample_rate_hz:
                raise ValueError("Trajectory sample rate cannot change on import")
            context = cls._build(config, payload["direction_cosines"], payload["initial_phases_rad"], payload["run_id"])
            expected = context.export_trajectory()
            for key in ("trajectory_id", "delays_s", "powers_linear", "path_types", "integer_delays",
                        "path_kernels", "fir_length", "numerical_delay_samples", "fir_window"):
                if payload[key] != expected[key]:
                    raise ValueError(f"Inconsistent trajectory field: {key}")
            return context
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("Incomplete or invalid trajectory") from exc


class DynamicNTNChannel:
    """Pure time-varying FIR; caller owns its waveform-specific signal history."""

    def __init__(self, context: DynamicNTNRunContext):
        self.context = context
        delay = context.delays_s * context.config.sample_rate_hz
        integer = np.floor(delay).astype(np.int64)
        fraction = delay - integer
        kernels = np.sinc(np.arange(FIR_LENGTH)[None] - NUMERICAL_DELAY_SAMPLES - fraction[:, None]) * np.hamming(FIR_LENGTH)[None]
        kernels /= kernels.sum(axis=1, keepdims=True)
        self.integer_delays = _readonly(integer, np.int64)
        self.path_kernels = _readonly(kernels)
        self.max_delay_samples = int(np.max(integer) + FIR_LENGTH - 1)

    def apply_channel(self, samples, start_sample=0, history=None):
        samples = np.asarray(samples, dtype=np.complex128)
        if samples.ndim != 1 or not np.all(np.isfinite(samples)):
            raise ValueError("Channel samples must be a finite one-dimensional array")
        if history is None:
            history = np.zeros(self.max_delay_samples, dtype=np.complex128)
        history = np.asarray(history, dtype=np.complex128)
        if history.shape != (self.max_delay_samples,) or not np.all(np.isfinite(history)):
            raise ValueError("History must contain exactly max_delay_samples finite samples")
        gains = self.context.gains_at_samples(start_sample, samples.size)
        if not samples.size:
            return samples.copy()
        extended = np.r_[history, samples]
        output = np.zeros(samples.size, dtype=np.complex128)
        for path, (delay, kernel) in enumerate(zip(self.integer_delays, self.path_kernels)):
            filtered = np.convolve(extended, kernel, mode="full")
            offset = self.max_delay_samples - int(delay)
            output += gains[:, path] * filtered[offset:offset + samples.size]
        return output

    def channel_matrix(self, start_sample, fft_len, cp_len, slot_index=0):
        start = _integer(start_sample, "start_sample")
        size = _integer(fft_len, "fft_len", 1)
        cp = _integer(cp_len, "cp_len")
        slot = _integer(slot_index, "slot_index")
        if cp < self.max_delay_samples or cp >= size:
            raise ValueError("CP must cover the complete causal FIR support and be shorter than FFT")
        gains = self.context.gains_at_samples(start + slot * (size + cp) + cp, size)
        rows = np.arange(size)
        matrix = np.zeros((size, size), dtype=np.complex128)
        for path, (delay, kernel) in enumerate(zip(self.integer_delays, self.path_kernels)):
            for tap, weight in enumerate(kernel):
                matrix[rows, (rows - int(delay) - tap) % size] += gains[:, path] * weight
        return matrix
