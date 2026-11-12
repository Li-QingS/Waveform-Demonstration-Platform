"""Cumulative comparison statistics retain full frames with bounded live memory."""

import itertools
import tracemalloc

import numpy as np
import pytest

from waveform_sim.simulation.compare_scan_backend import (
    _frame_cluster_bootstrap_interval,
    _frame_cluster_histogram_interval,
    _paired_frame_difference_interval,
)
from waveform_sim.ui.compare_workers import _count_frame, _metrics, _new_counts


def test_cluster_bootstrap_matches_exhaustive_small_sample_distribution():
    # Independently enumerate all 4**4 equally likely frame-index samples.
    errors = np.array([0, 1, 4, 9])
    bits = np.array([2, 3, 5, 11])
    indices = np.array(list(itertools.product(range(4), repeat=4)))
    exact = errors[indices].sum(axis=1) / bits[indices].sum(axis=1)
    expected = np.quantile(exact, [0.025, 0.975])

    low, high, method = _frame_cluster_bootstrap_interval(
        errors, bits, resamples=100_000, seed=73
    )

    assert method == "frame_cluster_bootstrap"
    np.testing.assert_allclose([low, high], expected, atol=0.015, rtol=0)


def test_paired_bootstrap_matches_exhaustive_joint_frame_distribution():
    errors_a = np.array([1, 8, 3, 24])
    errors_b = np.array([1, 2, 3, 4])
    bits = np.array([10, 20, 30, 40])
    indices = np.array(list(itertools.product(range(4), repeat=4)))
    sampled_bits = bits[indices].sum(axis=1)
    exact_difference = (
        errors_a[indices].sum(axis=1) - errors_b[indices].sum(axis=1)
    ) / sampled_bits
    expected = np.quantile(exact_difference, [0.025, 0.975])

    low, high, method = _paired_frame_difference_interval(
        errors_a, bits, errors_b, bits, resamples=100_000, seed=73
    )

    assert method == "paired_frame_cluster_bootstrap"
    np.testing.assert_allclose([low, high], expected, atol=0.015, rtol=0)


@pytest.mark.parametrize("errors", [[0] * 10, [0, 1, 1, 3, 8, 8], [4]])
def test_histogram_retains_the_full_empirical_frame_distribution(errors):
    histogram = {value: errors.count(value) for value in set(errors)}
    expected = _frame_cluster_bootstrap_interval(errors, [10] * len(errors))

    observed = _frame_cluster_histogram_interval(histogram, 10)

    assert observed == expected


def test_live_counts_keep_all_frames_in_a_bounded_histogram():
    counts = _new_counts(keep_frame_samples=False)
    frame_count = 50_000
    for index in range(frame_count):
        _count_frame(counts, {
            "bit_errors": index % 17, "total_bits": 16, "evm_percent": 2.0,
        })

    metrics = _metrics(counts)
    expected_errors = sum(index % 17 for index in range(frame_count))
    assert counts["frame_error_counts"] is counts["frame_bit_counts"] is None
    assert len(counts["frame_error_histogram"]) == 17
    assert sum(counts["frame_error_histogram"].values()) == frame_count
    assert metrics["independent_frames"] == metrics["frames"] == frame_count
    assert metrics["bit_errors"] == expected_errors
    assert metrics["total_bits"] == frame_count * 16
    assert metrics["ber"] == expected_errors / (frame_count * 16)
    assert metrics["ci_low"] <= metrics["ber"] <= metrics["ci_high"]


def test_live_histogram_rejects_a_changed_frame_budget_before_counting():
    counts = _new_counts(keep_frame_samples=False)
    _count_frame(counts, {"bit_errors": 1, "total_bits": 10, "evm_percent": 2.0})

    with pytest.raises(ValueError, match="budget changed"):
        _count_frame(counts, {"bit_errors": 1, "total_bits": 20, "evm_percent": 2.0})

    assert counts["frames"] == 1
    assert counts["total_bits"] == 10
    assert counts["frame_error_histogram"] == {1: 1}


def test_million_frame_bootstrap_never_allocates_a_frame_index_matrix():
    # This represents every frame, including the initial high-error frames.
    # Its sample count is deliberately too large to expand to frame indices.
    tracemalloc.start()
    try:
        low, high, method = _frame_cluster_histogram_interval(
            {0: 500_000, 1: 499_999, 80: 1}, 896
        )
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    ber = (499_999 + 80) / (1_000_000 * 896)
    assert low <= ber <= high
    assert method == "frame_cluster_bootstrap"
    assert peak < 4 * 1024 * 1024
