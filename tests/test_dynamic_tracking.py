"""Common observed-pilot tracking and charged time resources, without channel truth."""
from dataclasses import replace

import numpy as np
import pytest

from waveform_sim.simulation import dynamic_ntn_adapter as adapter
from waveform_sim.simulation.dynamic_ntn_channel import (
    DynamicNTNChannel, DynamicNTNConfig, DynamicNTNRunContext,
)
from waveform_sim.simulation.leo_ntn_channel import C_LIGHT


def context(**changes):
    base = dict(velocity_kmh=0, doppler_spread_hz_values=(0, 0, 0),
                path_loss_db_values=(0, 0, 0))
    return DynamicNTNRunContext.create(DynamicNTNConfig(**{**base, **changes}))


@pytest.mark.parametrize("slots,pilots,expected", [(4, 3, (0, 3, 6)), (7, 5, (0, 3, 6, 9, 11))])
def test_tracking_pilots_are_interleaved_and_charged_for_every_waveform(slots, pilots, expected):
    run = context()
    cfg = adapter.DynamicWaveformConfig(n_slots=slots, pilot_blocks=pilots, csi_mode="pilot_tracking")
    result = adapter.simulate_dynamic_frame(run, 0, config=cfg)
    assert tuple(result["pilot_slots"]) == expected
    assert set(result["pilot_slots"]).isdisjoint(result["data_slots"])
    assert sorted((*result["pilot_slots"], *result["data_slots"])) == list(range(slots + pilots))
    charged = (slots + pilots) * 24 + 8
    assert adapter.frame_sample_count(cfg, run) == result["frame_samples"] == charged
    assert result["metadata"]["pilot_blocks"] == pilots
    assert result["metadata"]["pilot_overhead_fraction"] == pytest.approx(pilots / (slots + pilots))
    baseline = result["waveforms"]["OFDM"]
    for wave in result["waveforms"].values():
        np.testing.assert_array_equal(wave["noise_samples"], baseline["noise_samples"])
        np.testing.assert_array_equal(wave["tx_bits"], baseline["tx_bits"])
        assert wave["tx_energy"] == pytest.approx(charged, rel=1e-12)
        for index, slot in enumerate(expected):
            np.testing.assert_array_equal(
                wave["tx_samples"][slot*24:(slot+1)*24],
                result["pilot_samples"][index*24:(index+1)*24])
            np.testing.assert_allclose(
                wave["rx_samples"][slot*24+8:(slot+1)*24],
                result["pilot_received_useful"][index], atol=2e-13)


def test_tracking_and_ideal_csi_have_identical_transmission_noise_and_overhead(monkeypatch):
    run = context()
    cfg = adapter.DynamicWaveformConfig(pilot_blocks=3, csi_mode="ideal", ebn0_db=100)
    reference = adapter.simulate_dynamic_frame(run, 0, config=cfg)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("tracking receiver accessed true channel matrices")
    monkeypatch.setattr(DynamicNTNChannel, "channel_matrix", forbidden)
    tracked = adapter.simulate_dynamic_frame(run, 0, config=replace(cfg, csi_mode="pilot_tracking"))
    assert tracked["frame_samples"] == reference["frame_samples"]
    assert tracked["pilot_energy"] == reference["pilot_energy"]
    for name, wave in tracked["waveforms"].items():
        for key in ("tx_samples", "noise_samples", "rx_samples"):
            np.testing.assert_array_equal(wave[key], reference["waveforms"][name][key])
        assert wave["symbol_errors"] == wave["bit_errors"] == 0
        assert wave["evm_percent"] < .1


def test_tracking_estimate_follows_observed_frequency_instead_of_freezing_first_pilot():
    run = context(sample_rate_hz=960000, residual_cfo_hz=3000,
                  doppler_spread_hz_values=(600, 600, 600))
    cfg = adapter.DynamicWaveformConfig(fft_len=32, n_slots=4, cp_len=8,
                                       pilot_blocks=3, ebn0_db=30, csi_mode="pilot_tracking")
    tracked = adapter.simulate_dynamic_frame(run, 0, ("OFDM",), cfg)
    stale = adapter.simulate_dynamic_frame(run, 0, ("OFDM",), replace(cfg, csi_mode="pilot"))
    channel = DynamicNTNChannel(run)
    truth = np.asarray([channel.channel_matrix(0, 32, 8, slot_index=slot)
                        for slot in tracked["data_slots"]])
    estimate = tracked["waveforms"]["OFDM"]["estimated_channel"]
    static = stale["waveforms"]["OFDM"]["estimated_channel"]
    assert np.linalg.norm(estimate - truth) < .5 * np.linalg.norm(static - truth)
    assert np.linalg.norm(estimate[0] - estimate[-1]) > .1
    assert tracked["metadata"]["pilot_fit_residual"] >= 0
    assert tracked["metadata"]["pilot_bem_order"] >= 3
    assert tracked["metadata"]["pilot_frequency_bound_hz"] >= 3600
    assert "buffer" in tracked["metadata"]["pilot_tracking"]


@pytest.mark.parametrize("changes", [
    {"pilot_blocks": True}, {"pilot_blocks": 0}, {"pilot_blocks": 10},
    {"pilot_blocks": 1, "csi_mode": "pilot_tracking"},
    {"receiver_row_budget": 0}, {"receiver_iterations": 0},
])
def test_invalid_tracking_and_receiver_budgets_fail_before_propagation(changes):
    with pytest.raises(ValueError):
        adapter.DynamicWaveformConfig(**changes).validated()


def test_fdidm_rejects_the_three_waveform_domain_receiver():
    with pytest.raises(ValueError, match="FDIDM.*full_mmse"):
        adapter.simulate_dynamic_frame(context(), 0, ("FDIDM",),
            adapter.DynamicWaveformConfig(receiver_mode="domain_budget"))


def test_full_domain_budget_converges_to_shared_full_lmmse_reference():
    run = context()
    cfg = adapter.DynamicWaveformConfig(pilot_blocks=3, csi_mode="pilot_tracking", ebn0_db=15)
    reference = adapter.simulate_dynamic_frame(run, 0, config=cfg)
    budget = adapter.simulate_dynamic_frame(run, 0, config=replace(
        cfg, receiver_mode="domain_budget", receiver_row_budget=64, receiver_iterations=64))
    assert budget["metadata"]["comparison_scope"] == "common_waveform_domain_budget"
    for name, wave in budget["waveforms"].items():
        np.testing.assert_array_equal(wave["tx_samples"], reference["waveforms"][name]["tx_samples"])
        np.testing.assert_allclose(wave["rx_symbols"], reference["waveforms"][name]["rx_symbols"],
                                   rtol=1e-7, atol=1e-8)
        assert wave["receiver_coefficients_per_row"] == 64
        assert wave["retained_energy_fraction"] == pytest.approx(1)


def test_pilot_tracking_avoids_global_frequency_grid_aliasing_at_mid_stress():
    # Fixed default seed and physical location reproduce the lost middle-stage
    # tracking, without requiring a particular waveform BER ordering.
    orbital = 2e9*7500/C_LIGHT
    run = context(profile="NTN-TDLA100-200", sample_rate_hz=960000,
                  duration_s=31*4*512/960000, velocity_kmh=27000,
                  compensation_ratio=1-4000/orbital,
                  radial_projection_values=(0, .375, 1),
                  doppler_spread_hz_values=(20, 400, 1200), seed=42)
    cfg = adapter.DynamicWaveformConfig(fft_len=64, n_slots=4, cp_len=8,
                                       pilot_blocks=3, csi_mode="pilot_tracking", ebn0_db=18)
    result = adapter.simulate_dynamic_frame(run, 40, ("OFDM",), cfg)
    truth = np.asarray([DynamicNTNChannel(run).channel_matrix(
        result["start_sample"], 64, 8, slot_index=slot) for slot in result["data_slots"]])
    measured = result["waveforms"]["OFDM"]["estimated_channel"]
    assert np.linalg.norm(measured-truth)**2 / np.linalg.norm(truth)**2 < .05


def test_tracking_accuracy_uses_the_entire_fixed_seed_bank_and_observed_pilots_only():
    orbital = 2e9*7500/C_LIGHT
    error_energy = reference_energy = 0.
    for seed in range(42, 50):
        run = context(profile="NTN-TDLA100-200", sample_rate_hz=960000,
                      duration_s=31*4*512/960000, velocity_kmh=27000,
                      compensation_ratio=1-4000/orbital,
                      radial_projection_values=(0, .375, 1),
                      doppler_spread_hz_values=(20, 400, 1200), seed=seed)
        cfg = adapter.DynamicWaveformConfig(fft_len=64, n_slots=4, cp_len=8,
                                           pilot_blocks=3, csi_mode="pilot_tracking", ebn0_db=18)
        for index in (20, 40, 60):
            result = adapter.simulate_dynamic_frame(run, index, ("OFDM",), cfg)
            truth = np.asarray([DynamicNTNChannel(run).channel_matrix(
                result["start_sample"], 64, 8, slot_index=slot) for slot in result["data_slots"]])
            measured = result["waveforms"]["OFDM"]["estimated_channel"]
            error_energy += np.linalg.norm(measured-truth)**2
            reference_energy += np.linalg.norm(truth)**2
    assert error_energy/reference_energy < .02
