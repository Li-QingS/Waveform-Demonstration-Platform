"""Platform contracts through actual sample propagation and complete windows."""
from dataclasses import replace

import numpy as np
import pytest

from waveform_sim.simulation.dynamic_ntn_adapter import (
    DynamicWaveformConfig, simulate_dynamic_frame,
)
from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNConfig, DynamicNTNRunContext
from waveform_sim.simulation.dynamic_waveform_compare import DynamicExperimentConfig, DynamicNTNRunner
from waveform_sim.simulation.leo_ntn_channel import NTN_PROFILES


WAVEFORMS = ("FDIDM", "OFDM", "OTFS", "AFDM")


def test_link_modes_scale_real_channel_samples_without_rescaling_noise_or_payload():
    config = DynamicNTNConfig(path_loss_db_values=(24, 3, 18), doppler_spread_hz_values=(40, 300, 90))
    physical = DynamicNTNRunContext.create(config)
    normalized = DynamicNTNRunContext.create(replace(config, large_scale_mode="normalized"))
    actual = simulate_dynamic_frame(physical, 41, WAVEFORMS)
    compensated = simulate_dynamic_frame(normalized, 41, WAVEFORMS)
    times = (actual["start_sample"] + np.arange(actual["frame_samples"])) / config.sample_rate_hz
    gain = physical.state_at(times)["large_scale_gain"]
    assert actual["noise_variance"] == compensated["noise_variance"]
    assert np.max(gain) < 1
    for name in WAVEFORMS:
        a, b = actual["waveforms"][name], compensated["waveforms"][name]
        np.testing.assert_array_equal(a["tx_bits"], b["tx_bits"])
        np.testing.assert_array_equal(a["tx_samples"], b["tx_samples"])
        np.testing.assert_array_equal(a["noise_samples"], b["noise_samples"])
        np.testing.assert_allclose(a["rx_clean_samples"], gain * b["rx_clean_samples"], rtol=2e-13, atol=2e-14)
        assert a["rx_clean_energy"] < b["rx_clean_energy"]
        assert not np.allclose(a["rx_symbols"], b["rx_symbols"])


@pytest.mark.parametrize("profile", NTN_PROFILES)
@pytest.mark.parametrize("change", [
    {"path_loss_db_values": (22, 4, 15)},
    {"doppler_spread_hz_values": (30, 600, 80)},
    {"residual_cfo_hz": 420.0},
])
def test_every_profile_applies_loss_spread_and_cfo_to_real_received_samples(profile, change):
    config = DynamicNTNConfig(profile=profile, velocity_kmh=0,
        doppler_spread_hz_values=(0, 0, 0), path_loss_db_values=(0, 0, 0))
    baseline = simulate_dynamic_frame(DynamicNTNRunContext.create(config), 37, ("OFDM",))["waveforms"]["OFDM"]
    changed = simulate_dynamic_frame(DynamicNTNRunContext.create(replace(config, **change)), 37, ("OFDM",))["waveforms"]["OFDM"]
    np.testing.assert_array_equal(baseline["tx_samples"], changed["tx_samples"])
    np.testing.assert_array_equal(baseline["noise_samples"], changed["noise_samples"])
    assert np.max(np.abs(baseline["rx_clean_samples"] - changed["rx_clean_samples"])) > 1e-3
    assert np.max(np.abs(baseline["rx_samples"] - changed["rx_samples"])) > 1e-3


def test_exported_context_replays_each_waveforms_actual_samples_after_unordered_queries():
    source = DynamicNTNRunContext.create(DynamicNTNConfig(doppler_spread_hz_values=(60, 400, 90)))
    cfg = DynamicWaveformConfig(fdidm_alpha=.4, fdidm_beta=.8)
    shared = simulate_dynamic_frame(source, 19, WAVEFORMS, cfg)
    for name in WAVEFORMS:
        replay = DynamicNTNRunContext.from_trajectory(source.export_trajectory())
        replay.state_at(np.array([.019, .003, 0, .011]))
        single = simulate_dynamic_frame(replay, 19, (name,), cfg)
        times = (shared["start_sample"] + np.arange(shared["frame_samples"])) / source.config.sample_rate_hz
        np.testing.assert_array_equal(source.state_at(times)["path_gains"], replay.state_at(times)["path_gains"])
        for field in ("tx_samples", "rx_clean_samples", "rx_samples", "rx_symbols", "rx_bits"):
            np.testing.assert_array_equal(shared["waveforms"][name][field], single["waveforms"][name][field])


def test_unequal_nonoverlapping_windows_pool_actual_counts_and_energies():
    context = DynamicNTNRunContext.create(DynamicNTNConfig(duration_s=5 * 128 / 960000))
    cfg = DynamicWaveformConfig(ebn0_db=6)
    names = ("OFDM", "OTFS", "AFDM")
    runner = DynamicNTNRunner(context, cfg, DynamicExperimentConfig(waveforms=names, window_count=2, ebn0_db_values=(6,)))
    runner.start()
    runner.wait(10)
    exported = runner.export_result()
    assert exported["status"] == "completed"
    windows = exported["windows"]
    assert len(windows) == 2
    assert windows[0]["time_end_s"] == windows[1]["time_start_s"]
    frames = [simulate_dynamic_frame(context, i, names, cfg) for i in range(5)]
    for window, indices in zip(windows, ((0, 1, 2), (3, 4))):
        for name in names:
            row = window["waveforms"][name]
            for key in ("symbol_errors", "total_symbols", "bit_errors", "total_bits", "sample_count",
                        "evm_error_energy", "reference_energy", "tx_energy", "rx_energy"):
                assert row[key] == pytest.approx(sum(frames[i]["waveforms"][name][key] for i in indices))
            assert row["ser"] == row["symbol_errors"] / row["total_symbols"]
            assert row["evm_percent"] == pytest.approx(100 * np.sqrt(row["evm_error_energy"] / row["reference_energy"]))
    for row in exported["summary"]:
        totals = [window["waveforms"][row["waveform"]] for window in windows]
        assert row["ser"] == sum(t["symbol_errors"] for t in totals) / sum(t["total_symbols"] for t in totals)


def test_adaptive_resource_budget_rejected_before_background_job_start():
    with pytest.raises(ValueError, match="controller budget"):
        DynamicNTNRunner(waveform_config=DynamicWaveformConfig(fft_len=128, n_slots=5,
            fdidm_adaptive=True), experiment_config=DynamicExperimentConfig(waveforms=("FDIDM",)))
