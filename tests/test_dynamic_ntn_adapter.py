"""Real counts, shared resources, estimated CSI and FDIDM actuation."""
from dataclasses import replace
import threading

import numpy as np
import pytest

from waveform_sim.simulation import dynamic_ntn_adapter as adapter
from waveform_sim.simulation.dynamic_ntn_channel import (
    DynamicNTNChannel, DynamicNTNConfig, DynamicNTNRunContext,
)


WAVEFORMS = ("FDIDM", "OFDM", "OTFS", "AFDM")


def context(**kwargs):
    defaults = dict(velocity_kmh=0, doppler_spread_hz_values=(0, 0, 0),
                    path_loss_db_values=(0, 0, 0))
    return DynamicNTNRunContext.create(DynamicNTNConfig(**{**defaults, **kwargs}))


def test_four_actual_waveforms_share_bits_noise_training_and_complete_frame_energy():
    run = context()
    cfg = adapter.DynamicWaveformConfig(mod_order="16QAM", fdidm_alpha=.35, fdidm_beta=.65)
    frame = adapter.simulate_dynamic_frame(run, 0, WAVEFORMS, cfg)
    assert frame["frame_samples"] == adapter.frame_sample_count(cfg, run) == 128
    assert frame["start_sample"] == 0 and frame["end_sample"] == 128
    baseline = frame["waveforms"]["OFDM"]
    for result in frame["waveforms"].values():
        np.testing.assert_array_equal(result["tx_bits"], baseline["tx_bits"])
        np.testing.assert_array_equal(result["noise_samples"], baseline["noise_samples"])
        np.testing.assert_array_equal(result["tx_samples"][:24], frame["pilot_samples"])
        assert result["total_bits"] == 256 and result["total_symbols"] == 64
        tx = result["tx_samples"]
        assert np.vdot(tx, tx).real == pytest.approx(128, rel=1e-12)
        assert np.vdot(tx[:24], tx[:24]).real == pytest.approx(frame["pilot_energy"])
        assert np.vdot(tx[24:-8], tx[24:-8]).real == pytest.approx(frame["data_energy"])
        np.testing.assert_array_equal(tx[-8:], 0)
        errors = result["tx_bits"] != result["rx_bits"]
        assert result["bit_errors"] == np.count_nonzero(errors)
        assert result["symbol_errors"] == np.count_nonzero(errors.reshape(-1, 4).any(axis=1))
        assert result["ser"] == result["symbol_errors"] / result["total_symbols"]
        assert result["ber"] == result["bit_errors"] / result["total_bits"]
        assert result["evm_error_energy"] == pytest.approx(np.sum(np.abs(result["rx_symbols"] - result["tx_symbols"]) ** 2))
        assert result["sample_count"] == 128
    assert frame["noise_variance"] == pytest.approx(128 / (256 * 10 ** 1.2))


@pytest.mark.parametrize("csi_mode", ["pilot", "ideal"])
@pytest.mark.parametrize("mod_order", ["QPSK", "16QAM", "64QAM"])
def test_actual_receivers_recover_symbols_with_static_channel_at_high_ebn0(csi_mode, mod_order):
    cfg = adapter.DynamicWaveformConfig(ebn0_db=100, csi_mode=csi_mode, mod_order=mod_order,
                                        fdidm_alpha=.4, fdidm_beta=.7)
    results = adapter.simulate_dynamic_frame(context(), 2, WAVEFORMS, cfg)["waveforms"]
    for result in results.values():
        assert result["symbol_errors"] == result["bit_errors"] == 0
        assert result["evm_percent"] < .1


def test_fdidm_endpoints_are_actual_ofdm_and_otfs_time_samples():
    run = context()
    zero = adapter.simulate_dynamic_frame(run, 0, WAVEFORMS)
    np.testing.assert_allclose(zero["waveforms"]["FDIDM"]["tx_samples"], zero["waveforms"]["OFDM"]["tx_samples"], atol=2e-14)
    cfg = adapter.DynamicWaveformConfig(fdidm_alpha=1, fdidm_beta=1)
    one = adapter.simulate_dynamic_frame(run, 0, WAVEFORMS, cfg)
    np.testing.assert_allclose(one["waveforms"]["FDIDM"]["tx_samples"], one["waveforms"]["OTFS"]["tx_samples"], atol=2e-14)
    np.testing.assert_allclose(one["waveforms"]["FDIDM"]["rx_symbols"], one["waveforms"]["OTFS"]["rx_symbols"], atol=5e-14)


def test_order_independence_random_access_and_common_random_numbers_across_ebn0():
    run = context(velocity_kmh=27000, doppler_spread_hz_values=(20, 80, 20))
    cfg = adapter.DynamicWaveformConfig()
    first = adapter.simulate_dynamic_frame(run, 3, WAVEFORMS, cfg)
    reverse = adapter.simulate_dynamic_frame(run, 3, WAVEFORMS[::-1], cfg)
    higher = adapter.simulate_dynamic_frame(run, 3, WAVEFORMS, replace(cfg, ebn0_db=22))
    for name in WAVEFORMS:
        a, b, c = (x["waveforms"][name] for x in (first, reverse, higher))
        for field in ("tx_bits", "tx_samples", "rx_samples", "rx_symbols"):
            np.testing.assert_array_equal(a[field], b[field])
        np.testing.assert_array_equal(a["tx_samples"], c["tx_samples"])
        np.testing.assert_allclose(a["noise_samples"] / np.sqrt(first["noise_variance"]),
                                   c["noise_samples"] / np.sqrt(higher["noise_variance"]), atol=1e-14)
    assert first["start_time_s"] == pytest.approx(3 * 128 / 960000)


def test_pilot_csi_never_reads_true_matrices_and_ideal_has_same_overhead(monkeypatch):
    run = context()
    ideal = adapter.simulate_dynamic_frame(run, 0, WAVEFORMS, adapter.DynamicWaveformConfig(csi_mode="ideal"))
    def oracle_forbidden(*args, **kwargs):
        raise AssertionError("pilot receiver requested oracle channel matrix")
    monkeypatch.setattr(DynamicNTNChannel, "channel_matrix", oracle_forbidden)
    pilot = adapter.simulate_dynamic_frame(run, 0, WAVEFORMS)
    assert ideal["frame_samples"] == pilot["frame_samples"]
    assert ideal["pilot_energy"] == pilot["pilot_energy"]
    for name in WAVEFORMS:
        np.testing.assert_array_equal(ideal["waveforms"][name]["tx_samples"], pilot["waveforms"][name]["tx_samples"])
    assert ideal["metadata"]["ideal_csi_reference"]
    assert not pilot["metadata"]["ideal_csi_reference"]


def test_actual_propagation_covers_cp_and_fractional_fir_guard():
    run = context(velocity_kmh=27000, doppler_spread_hz_values=(90, 200, 90))
    result = adapter.simulate_dynamic_frame(run, 5, ("OFDM",), adapter.DynamicWaveformConfig(csi_mode="ideal"))
    wave = result["waveforms"]["OFDM"]
    channel = DynamicNTNChannel(run)
    raw = wave["tx_samples"][:120].reshape(5, 24)[:, 8:]
    actual = wave["rx_clean_samples"][:120].reshape(5, 24)[:, 8:]
    predicted = np.array([channel.channel_matrix(result["start_sample"], 16, 8, slot_index=i) @ raw[i] for i in range(5)])
    np.testing.assert_allclose(actual, predicted, rtol=1e-12, atol=1e-12)


def test_fdidm_switch_changes_next_frames_real_signal_and_records_used_indices(monkeypatch):
    run = context()
    cfg = adapter.DynamicWaveformConfig(fdidm_adaptive=True)
    state = {"config": {"interval_frames": 1, "stability_evals": 1, "cooldown_frames": 0}}
    def recommendation(snapshots, *args, **kwargs):
        assert snapshots and all(isinstance(s, adapter._EstimatedCSIScore) for s in snapshots)
        return dict(recommended_alpha=.5, recommended_beta=.75, predicted_improvement_db=2,
                    predicted_ser_current=.1, predicted_ser_best=.01)
    monkeypatch.setattr(adapter.SharedWaveformBenchmark, "optimize_fdidm_over_ensemble", recommendation)
    first = adapter.simulate_dynamic_frame(run, 0, ("FDIDM",), cfg, adaptive_state=state)
    second = adapter.simulate_dynamic_frame(run, 1, ("FDIDM",), cfg, adaptive_state=state)
    fixed = adapter.simulate_dynamic_frame(run, 1, ("FDIDM",), replace(cfg, fdidm_adaptive=False, fdidm_alpha=.5, fdidm_beta=.75))
    assert first["waveforms"]["FDIDM"]["alpha"] == 0
    assert first["adaptive_event"]["effective_frame_index"] == 1
    assert first["adaptive_event"]["applied"]
    assert second["waveforms"]["FDIDM"]["alpha"] == .5
    np.testing.assert_array_equal(second["waveforms"]["FDIDM"]["tx_samples"], fixed["waveforms"]["FDIDM"]["tx_samples"])
    with pytest.raises(ValueError, match="different frozen run"):
        adapter.simulate_dynamic_frame(context(), 2, ("FDIDM",), cfg, adaptive_state=state)


def test_adaptive_cancel_discards_all_frame_state(monkeypatch):
    state = {"config": {"interval_frames": 1}}
    stop = threading.Event()
    def cancel(*args, **kwargs):
        stop.set()
        return {"cancelled": True}
    monkeypatch.setattr(adapter.SharedWaveformBenchmark, "optimize_fdidm_over_ensemble", cancel)
    with pytest.raises(InterruptedError):
        adapter.simulate_dynamic_frame(context(), 0, ("FDIDM",), adapter.DynamicWaveformConfig(fdidm_adaptive=True), stop, state)
    assert state == {"config": {"interval_frames": 1}}


def test_real_adaptive_search_uses_estimated_csi_and_respects_gain_gate(monkeypatch):
    def oracle_forbidden(*args, **kwargs):
        raise AssertionError("adaptive pilot search requested channel truth")
    monkeypatch.setattr(DynamicNTNChannel, "channel_matrix", oracle_forbidden)
    state = {"config": {"interval_frames": 1, "stability_evals": 1, "min_improvement_db": 1000}}
    result = adapter.simulate_dynamic_frame(context(), 0, ("FDIDM",),
        adapter.DynamicWaveformConfig(fdidm_adaptive=True), adaptive_state=state)
    event = result["adaptive_event"]
    assert event["candidate_count"] >= 25
    assert event["prediction_source"] == "past_common_pilot_estimated_csi"
    assert np.isfinite(event["predicted_ser_current"])
    assert not event["applied"]
    assert state["alpha"] == state["beta"] == 0


def test_validation_rejects_insufficient_prefix_overrun_and_cancel():
    run = context()
    with pytest.raises(ValueError, match="kernel support"):
        adapter.frame_sample_count(adapter.DynamicWaveformConfig(cp_len=7), run)
    with pytest.raises(ValueError, match="outside"):
        adapter.simulate_dynamic_frame(run, 1000)
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        adapter.simulate_dynamic_frame(run, 0, stop_event=stop)


@pytest.mark.parametrize("changes", [dict(ebn0_db=True), dict(ebn0_db=float("nan")),
    dict(ebn0_db="invalid"), dict(n_slots=10**9), dict(fdidm_alpha=True), dict(fdidm_adaptive="false")])
def test_invalid_external_parameters_fail_before_allocating_channel_samples(changes, monkeypatch):
    def allocation_forbidden(*args, **kwargs):
        raise AssertionError("invalid config reached channel allocation")
    monkeypatch.setattr(adapter, "DynamicNTNChannel", allocation_forbidden)
    with pytest.raises(ValueError):
        adapter.simulate_dynamic_frame(context(), 0, config=adapter.DynamicWaveformConfig(**changes))


def test_one_second_pass_accepts_last_complete_frame_and_has_real_zero_errors():
    run = context(duration_s=1)
    cfg = adapter.DynamicWaveformConfig(ebn0_db=100)
    samples = adapter.frame_sample_count(cfg, run)
    result = adapter.simulate_dynamic_frame(run, int(960000 // samples) - 1, WAVEFORMS, cfg)
    assert result["end_time_s"] == 1
    assert all(r["symbol_errors"] == r["bit_errors"] == 0 for r in result["waveforms"].values())
