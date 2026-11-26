"""Receiver structure references and stage statistics from actual paired frames."""
import csv
from dataclasses import replace

import numpy as np
import pytest

from waveform_sim.simulation import dynamic_waveform_compare as experiments
from waveform_sim.simulation.dynamic_ntn_adapter import DynamicWaveformConfig, simulate_dynamic_frame
from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNConfig, DynamicNTNRunContext
from waveform_sim.simulation.dynamic_waveform_compare import (
    DynamicExperimentConfig, DynamicNTNRunner, save_dynamic_result,
)


NAMES = ("OFDM", "OTFS", "AFDM")


def channel(**values):
    return DynamicNTNRunContext.create(DynamicNTNConfig(**values))


@pytest.mark.parametrize("csi", ["pilot", "ideal"])
def test_receiver_policy_changes_only_decode_not_transmission_or_noise(csi):
    context = channel()
    full = simulate_dynamic_frame(context, 9, config=DynamicWaveformConfig(csi_mode=csi))
    practical = simulate_dynamic_frame(context, 9, config=DynamicWaveformConfig(csi_mode=csi, receiver_mode="practical"))
    assert practical["metadata"]["comparison_scope"] == "waveform_and_receiver_structure"
    assert practical["metadata"]["ideal_csi_reference"] == (csi == "ideal")
    for name in NAMES:
        a, b = full["waveforms"][name], practical["waveforms"][name]
        for field in ("tx_bits", "tx_samples", "rx_clean_samples", "noise_samples", "rx_samples"):
            if field in {"rx_clean_samples", "rx_samples"}:
                np.testing.assert_allclose(a[field], b[field], rtol=2e-13, atol=2e-14)
            else:
                np.testing.assert_array_equal(a[field], b[field])
        assert a["tx_energy"] == b["tx_energy"]
        assert b["receiver_iterations_max"] <= 2
        assert b["receiver_complexity_proxy"] > 0
        assert b["receiver_method"] == ("ofdm_one_tap" if name == "OFDM" else "sparse_pcg_lmmse")
    if csi == "pilot":
        # The static circulant pilot estimate is FFT-diagonal. One-tap OFDM
        # already solves that same estimated LMMSE problem: no invented gap.
        np.testing.assert_allclose(full["waveforms"]["OFDM"]["rx_symbols"],
                                   practical["waveforms"]["OFDM"]["rx_symbols"], atol=3e-13)


def test_practical_pilot_does_not_read_true_or_future_channel(monkeypatch):
    from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNChannel
    def forbidden(*args, **kwargs):
        raise AssertionError("pilot receiver accessed channel truth")
    monkeypatch.setattr(DynamicNTNChannel, "channel_matrix", forbidden)
    frame = simulate_dynamic_frame(channel(), 0, config=DynamicWaveformConfig(receiver_mode="practical"))
    assert set(frame["waveforms"]) == set(NAMES)
    assert "no within-frame" in frame["metadata"]["pilot_tracking"]


def test_high_doppler_one_tap_has_real_ici_error_with_same_ideal_csi_reference():
    context = channel(profile="NTN-TDLC5-1200", sample_rate_hz=192000, duration_s=.08,
                      large_scale_mode="normalized", doppler_spread_hz_values=(200, 1200, 200))
    cfg = DynamicWaveformConfig(fft_len=64, n_slots=7, cp_len=8, ebn0_db=100, csi_mode="ideal")
    full = simulate_dynamic_frame(context, 10, ("OFDM",), cfg)["waveforms"]["OFDM"]
    one_tap = simulate_dynamic_frame(context, 10, ("OFDM",), replace(cfg, receiver_mode="practical"))["waveforms"]["OFDM"]
    np.testing.assert_allclose(full["rx_samples"], one_tap["rx_samples"], rtol=2e-13, atol=2e-14)
    assert full["symbol_errors"] == 0
    assert one_tap["symbol_errors"] > 0
    assert one_tap["evm_error_energy"] > full["evm_error_energy"]


def test_single_window_crossing_all_stages_preserves_frame_counts_and_csv(tmp_path):
    context = channel(duration_s=10*128/960000)
    runner = DynamicNTNRunner(context, experiment_config=DynamicExperimentConfig(window_count=1))
    runner.start()
    runner.wait(10)
    result = runner.export_result()
    assert result["status"] == "completed", result["error"]
    phases = result["phase_summary"]
    assert [p["stage"] for p in phases] == ["Approaching", "Closest Approach", "Receding"]
    assert [p["frames"] for p in phases] == [4, 2, 4]
    assert all(p["classification"] == "frame_midpoint" for p in phases)
    assert result["windows"][0]["channel"]["stage"] == "Closest Approach"
    actual_frames = [simulate_dynamic_frame(context, index) for index in range(10)]
    for phase, indices in zip(phases, (range(4), range(4, 6), range(6, 10))):
        for name in NAMES:
            measured = phase["waveforms"][name]
            for field in ("symbol_errors", "total_symbols", "bit_errors", "total_bits", "sample_count",
                          "evm_error_energy", "reference_energy", "tx_energy", "rx_energy"):
                expected = sum(actual_frames[i]["waveforms"][name][field] for i in indices)
                assert measured[field] == pytest.approx(expected)
            assert measured["ser"] == measured["symbol_errors"]/measured["total_symbols"]
            assert measured["evm_percent"] == pytest.approx(100*np.sqrt(measured["evm_error_energy"]/measured["reference_energy"]))
    for name in NAMES:
        assert sum(p["waveforms"][name]["symbol_errors"] for p in phases) == result["windows"][0]["waveforms"][name]["symbol_errors"]
    path = tmp_path/"phases.csv"
    save_dynamic_result(path, result)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    phase_rows = [r for r in rows if r["record_type"] == "phase"]
    assert len(phase_rows) == 9
    assert {r["classification"] for r in phase_rows} == {"frame_midpoint"}


def test_partial_cancelled_window_does_not_commit_unpublished_stage_frames(monkeypatch):
    runner = DynamicNTNRunner(channel(duration_s=8*128/960000),
                              experiment_config=DynamicExperimentConfig(window_count=2))
    original = experiments.simulate_dynamic_frame
    def interrupted(*args, **kwargs):
        if args[1] == 5:
            runner.stop()
            raise InterruptedError()
        return original(*args, **kwargs)
    monkeypatch.setattr(experiments, "simulate_dynamic_frame", interrupted)
    runner.start()
    runner.wait(10)
    result = runner.export_result()
    assert result["status"] == "cancelled"
    assert len(result["windows"]) == 1
    assert sum(p["frames"] for p in result["phase_summary"]) == 4
    for name in NAMES:
        assert sum(p["waveforms"][name]["total_symbols"] for p in result["phase_summary"]) == 4*64


def test_fdidm_rejects_incompatible_practical_receiver_before_start():
    with pytest.raises(ValueError, match="FDIDM.*full_mmse"):
        DynamicNTNRunner(waveform_config=DynamicWaveformConfig(receiver_mode="practical"),
                         experiment_config=DynamicExperimentConfig(waveforms=("FDIDM",)))


def test_group_lookback_reads_matching_precomputed_trace_without_recomputing(monkeypatch):
    context = channel(duration_s=2*128/960000)
    runner = DynamicNTNRunner(context, experiment_config=DynamicExperimentConfig(window_count=1, repetitions=2))
    assert runner.channel_trace_for(0) is None
    runner.start()
    runner.wait(10)
    exported = runner.export_result()
    assert exported["status"] == "completed"
    def forbidden(*args, **kwargs):
        raise AssertionError("lookback recomputed channel in UI")
    monkeypatch.setattr(DynamicNTNRunContext, "state_at", forbidden)
    first = runner.channel_trace_for(0)
    second = runner.channel_trace_for(1)
    assert first["trajectory_id"] == exported["windows"][0]["trajectory_id"]
    assert second["trajectory_id"] == exported["windows"][1]["trajectory_id"]
    assert first["trajectory_id"] != second["trajectory_id"]
    assert not np.array_equal(first["path_gains"]["real"], second["path_gains"]["real"])
    assert runner.snapshot()["channel_trace"] is second
