"""Shared observed-pilot CE-BEM tracking; no physical trajectory is an input.

All pilot observations must have arrived before the buffered frame is decoded.
Only known training samples, public delay kernels and a public frequency bound
are used. Rank-deficient near-coincident paths are regularized, not inverted.
"""
from __future__ import annotations

import math

import numpy as np


def _check_cancel(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError("Dynamic NTN simulation cancelled")


def _observed_frequency_center(known, received, operators, sample_rate_hz, bound, stop_event):
    """Common within-pilot ML frequency; each pilot has independent nuisance gains.

    Pilot-to-pilot phase is not unwrapped, so widely spaced training blocks do
    not introduce a coarse-search alias. Multipath spread is an unmodelled
    nuisance here; the subsequent local BEM retains its declared support.
    """
    if bound == 0:
        return 0., 0.
    candidates = np.linspace(-bound, bound, 129)
    samples = np.arange(known.shape[1])/sample_rate_hz
    rotations = np.exp(-2j*np.pi*candidates[:, None]*samples[None])
    scores = np.zeros(candidates.size)
    for block, observation in zip(known, received):
        _check_cancel(stop_event)
        design = np.column_stack([operator @ block for operator in operators])
        u, singular, _ = np.linalg.svd(design, full_matrices=False)
        basis = u[:, singular > singular[0]*1e-6]
        projections = (rotations*observation[None]) @ basis.conj()
        scores += np.sum(np.abs(projections)**2, axis=1)
    best = int(np.argmax(scores))
    center = float(candidates[best])
    spacing = float(candidates[1]-candidates[0])
    if 0 < best < len(candidates)-1:
        curvature = scores[best-1]-2*scores[best]+scores[best+1]
        if curvature < 0:
            offset = .5*(scores[best-1]-scores[best+1])/curvature
            center += float(np.clip(offset, -.5, .5))*spacing
    return center, spacing


def estimate_tracking_matrices(
    pilot_useful, pilot_received, pilot_slots, data_slots, *, cp_len,
    integer_delays, path_kernels, sample_rate_hz, frequency_bound_hz,
    noise_variance, doppler_spread_bound_hz, stop_event=None,
):
    """Fit one common time-varying channel from all received training blocks."""
    _check_cancel(stop_event)
    known = np.asarray(pilot_useful, dtype=np.complex128)
    received = np.asarray(pilot_received, dtype=np.complex128)
    if known.ndim != 2 or received.shape != known.shape or known.shape[0] < 3:
        raise ValueError("Tracking CSI requires at least three matched pilot blocks")
    if not np.all(np.isfinite(known)) or not np.all(np.isfinite(received)):
        raise ValueError("Pilot samples must be finite")
    count, m = known.shape
    stride = m + cp_len
    kernels = {}
    for delay, kernel in zip(integer_delays, path_kernels):
        kernel = np.asarray(kernel, dtype=float)
        kernels[(int(delay), kernel.tobytes())] = (int(delay), kernel)
    rows = np.arange(m)
    operators = []
    for delay, kernel in kernels.values():
        operator = np.zeros((m, m), dtype=np.complex128)
        for tap, weight in enumerate(kernel):
            operator[rows, (rows - delay - tap) % m] += weight
        operators.append(operator)
    observed_samples = np.asarray(pilot_slots)[:, None]*stride + cp_len + rows
    times = observed_samples.reshape(-1) / sample_rate_hz
    origin = float(np.mean(times))
    span = float(times[-1] - times[0])
    bound = float(frequency_bound_hz)
    if not math.isfinite(bound) or bound < 0:
        raise ValueError("Tracking frequency bound must be finite and non-negative")
    spread = float(doppler_spread_bound_hz)
    if not math.isfinite(spread) or spread < 0:
        raise ValueError("Tracking spread bound must be finite and non-negative")
    center, spacing = _observed_frequency_center(
        known, received, operators, sample_rate_hz, bound, stop_event)
    # A wide absolute frequency grid can alias between sparse pilot clusters.
    # Observations select its center, while the public spread supports unknown
    # path offsets on both sides. No instantaneous trajectory CFO is supplied.
    relative_bound = 2*spread + spacing
    # Leave at least three observations per unknown. The bound and duration,
    # rather than any physical path frequency, select the same basis for all.
    maximum = min(19, known.size // (3*len(operators)))
    maximum -= (maximum + 1) % 2
    if maximum < 1:
        raise ValueError("Insufficient common pilot observations for tracking")
    requested = 1 if relative_bound == 0 else 2*int(math.ceil(relative_bound*span)) + 3
    order = min(maximum, requested)
    frequencies = np.asarray([center]) if order == 1 else center + np.linspace(-relative_bound, relative_bound, order)
    basis = np.exp(2j*np.pi*(times-origin)[:, None]*frequencies[None])
    features = [np.concatenate([operator @ block for block in known]) for operator in operators]
    design = np.column_stack([basis[:, q]*feature for feature in features for q in range(order)])
    _check_cancel(stop_event)
    u, singular, vh = np.linalg.svd(design, full_matrices=False)
    largest = float(singular[0]**2)
    # Equal-energy diffuse-basis prior; noise is the common charged-frame noise.
    ridge = max(largest*1e-10, float(noise_variance)*order, 1e-30)
    observation = received.reshape(-1)
    coefficients = vh.conj().T @ ((singular/(singular**2 + ridge)) * (u.conj().T @ observation))
    fitted = design @ coefficients
    residual = float(np.vdot(fitted-observation, fitted-observation).real /
                     max(float(np.vdot(observation, observation).real), 1e-30))
    matrices = []
    for slot in data_slots:
        _check_cancel(stop_event)
        data_times = (slot*stride + cp_len + rows)/sample_rate_hz
        data_basis = np.exp(2j*np.pi*(data_times-origin)[:, None]*frequencies[None])
        matrix = np.zeros((m, m), dtype=np.complex128)
        for path, operator in enumerate(operators):
            gain = data_basis @ coefficients[path*order:(path+1)*order]
            matrix += gain[:, None]*operator
        matrices.append(matrix)
    return np.asarray(matrices), {
        "pilot_fit_residual": residual, "pilot_bem_order": order,
        "pilot_bem_requested_order": requested, "pilot_bem_order_limited": order < requested,
        "pilot_frequency_bound_hz": bound, "pilot_regularization": ridge,
        "pilot_frequency_center_hz": center,
        "pilot_frequency_search_spacing_hz": spacing,
        "pilot_relative_frequency_bound_hz": relative_bound,
        "pilot_declared_spread_bound_hz": spread,
        "pilot_frequency_center_source": "received-pilot ML projection with per-pilot nuisance gains",
        "pilot_observation_count": int(known.size),
        "pilot_design_rank": int(np.count_nonzero(singular > math.sqrt(largest)*1e-6)),
        "pilot_design_columns": int(design.shape[1]),
        "pilot_tracking": "common pilot-only frequency-centered CE-BEM ridge LS; buffered frame decoded after trailing pilot; no channel truth",
        "pilot_tracking_assumptions": "known timing and delay kernels; public maximum frequency/spread bounds; no instantaneous CFO or path frequencies supplied",
    }
