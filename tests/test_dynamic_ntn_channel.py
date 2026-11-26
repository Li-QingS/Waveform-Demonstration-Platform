"""Independent numerical checks for the shared, waveform-free NTN service."""
from dataclasses import replace
import copy
import json

import numpy as np
import pytest

from waveform_sim.simulation.dynamic_ntn_channel import (
    DynamicNTNChannel, DynamicNTNConfig, DynamicNTNRunContext,
)
from waveform_sim.simulation.leo_ntn_channel import C_LIGHT, NTN_PROFILES


def context(**kwargs):
    return DynamicNTNRunContext.create(DynamicNTNConfig(**kwargs))


def test_seed_identity_immutable_state_and_random_access():
    first, same, other = context(), context(), context(seed=43)
    times = np.array([0.0, .000125, .005, .013, .02])
    values = first.state_at(times)["path_gains"]
    np.testing.assert_array_equal(values, same.state_at(times)["path_gains"])
    assert first.trajectory_id == same.trajectory_id != other.trajectory_id
    assert first.run_id != same.run_id
    assert not np.array_equal(values, other.state_at(times)["path_gains"])
    order = [4, 1, 3, 0, 2]
    np.testing.assert_array_equal(values[order], first.state_at(times[order])["path_gains"])
    for array in (first.delays_s, first.powers_linear, first.direction_cosines, first.initial_phases_rad):
        with pytest.raises(ValueError):
            array.setflags(write=True)


def test_variable_doppler_integrates_frequency_not_frequency_times_time():
    ctx = context(path_loss_db_values=(0, 0, 0), residual_cfo_hz=15)
    cfg = ctx.config
    times = np.linspace(0, cfg.duration_s, 13)
    scale = cfg.carrier_frequency_hz * (cfg.velocity_kmh / 3.6) / C_LIGHT
    # Radial projection is exactly 1 - 2*t/T for this configuration.
    integrated_cycles = scale * (1 - cfg.compensation_ratio) * (times - times**2 / cfg.duration_s) + 15 * times
    expected = np.sqrt(ctx.powers_linear[0]) * np.exp(
        1j * (ctx.initial_phases_rad[0, 0] + 2 * np.pi * integrated_cycles)
    )
    np.testing.assert_allclose(ctx.state_at(times)["path_gains"][:, 0], expected, atol=1e-13)
    direct_frequency = scale * (1 - cfg.compensation_ratio) * (1 - 2 * times / cfg.duration_s) + 15
    wrong = np.sqrt(ctx.powers_linear[0]) * np.exp(1j * (ctx.initial_phases_rad[0, 0] + 2 * np.pi * direct_frequency * times))
    assert np.max(np.abs(wrong - expected)) > .01


def test_variable_spread_integral_uses_one_doppler_process():
    ctx = context(profile="NTN-TDLA100-200", velocity_kmh=0, scatter_components=1,
                  doppler_spread_hz_values=(0, 200, 400), path_loss_db_values=(0, 0, 0))
    times = np.linspace(0, .02, 31)
    # spread(t)=20000*t, so its time integral is 10000*t**2.
    expected = np.sqrt(ctx.powers_linear)[None] * np.exp(1j * (
        ctx.initial_phases_rad[:, 0][None] + 2*np.pi*10000*times[:, None]**2*ctx.direction_cosines[:, 0][None]
    ))
    np.testing.assert_allclose(ctx.state_at(times)["path_gains"], expected, atol=1e-13)


def test_zero_spread_static_and_nonzero_common_phase_are_distinct():
    cfg = DynamicNTNConfig(velocity_kmh=0, doppler_spread_hz_values=(0, 0, 0), path_loss_db_values=(0, 0, 0))
    static = DynamicNTNRunContext.create(cfg)
    rotating = DynamicNTNRunContext.create(replace(cfg, residual_cfo_hz=50))
    times = np.linspace(0, .02, 51)
    initial = static.state_at(0)["path_gains"]
    np.testing.assert_allclose(static.state_at(times)["path_gains"], np.tile(initial, (51, 1)))
    np.testing.assert_allclose(rotating.state_at(times)["path_gains"], initial[None]*np.exp(2j*np.pi*50*times[:, None]))


def test_correlated_fading_and_large_scale_modes():
    physical = context(profile="NTN-TDLA100-200", doppler_spread_hz_values=(1200, 1200, 1200))
    normalized = DynamicNTNRunContext.create(replace(physical.config, large_scale_mode="normalized"))
    times = np.linspace(0, .02, 2001)
    state = physical.state_at(times)
    unscaled = normalized.state_at(times)["path_gains"]
    np.testing.assert_allclose(state["path_gains"], unscaled*state["large_scale_gain"][:, None])
    assert state["large_scale_gain"][0] == pytest.approx(10**(-12/20))
    assert state["large_scale_gain"][1000] == 1
    assert np.std(np.abs(unscaled[:, 0])) > .03
    assert np.mean(np.abs(unscaled[1:]-unscaled[:-1])**2) < np.mean(np.abs(unscaled[100:]-unscaled[:-100])**2)
    assert physical.state_at(0)["stage"] == "Approaching"
    assert physical.state_at(.01)["stage"] == "Closest Approach"
    assert physical.state_at(.02)["stage"] == "Receding"


@pytest.mark.parametrize("profile", NTN_PROFILES)
def test_fixed_pdp_is_an_ensemble_expectation(profile):
    samples = [context(profile=profile, seed=seed, large_scale_mode="normalized").state_at(0)["path_gains"]
               for seed in range(256)]
    ctx = context(profile=profile)
    np.testing.assert_array_equal(ctx.delays_s, np.asarray(NTN_PROFILES[profile].delays_ns)*1e-9)
    np.testing.assert_allclose(np.mean(np.abs(samples)**2, axis=0), ctx.powers_linear, rtol=.22)


def test_export_import_replays_actual_coefficients_and_rejects_tampering():
    ctx = context()
    exported = json.loads(json.dumps(ctx.export_trajectory(), allow_nan=False))
    restored = DynamicNTNRunContext.from_trajectory(exported)
    times = np.array([0, .003, .008, .02])
    assert restored.trajectory_id == ctx.trajectory_id and restored.run_id != ctx.run_id
    assert restored.source_run_id == ctx.run_id
    np.testing.assert_array_equal(restored.state_at(times)["path_gains"], ctx.state_at(times)["path_gains"])
    np.testing.assert_array_equal(DynamicNTNChannel(restored).path_kernels, DynamicNTNChannel(ctx).path_kernels)
    for key in ("direction_cosines", "initial_phases_rad", "path_kernels"):
        altered = copy.deepcopy(exported)
        altered[key][-1][0] += .001
        with pytest.raises(ValueError):
            DynamicNTNRunContext.from_trajectory(altered)
    with pytest.raises(ValueError, match="sample rate"):
        DynamicNTNRunContext.from_trajectory(exported, sample_rate_hz=2_400_000)


def test_linear_stream_blocks_match_and_do_not_mutate_shared_context():
    ctx = context()
    channel = DynamicNTNChannel(ctx)
    rng = np.random.default_rng(4)
    tx = rng.normal(size=1200) + 1j*rng.normal(size=1200)
    whole = channel.apply_channel(tx)
    parts, history = [], np.zeros(channel.max_delay_samples, dtype=complex)
    boundaries = [0, 17, 91, 420, 800, 1200]
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        chunk = tx[begin:end]
        parts.append(channel.apply_channel(chunk, start_sample=begin, history=history))
        history = np.r_[history, chunk][-channel.max_delay_samples:]
    np.testing.assert_allclose(np.concatenate(parts), whole, atol=2e-14)
    np.testing.assert_allclose(channel.apply_channel(tx), whole, rtol=0, atol=2e-14)
    np.testing.assert_array_equal(ctx.gains_at_samples(0, 1200), ctx.state_at(np.arange(1200)/ctx.config.sample_rate_hz)["path_gains"])


def test_fractional_delay_two_slot_operator_keeps_original_cp_window():
    ctx = context(profile="NTN-TDLA100-200")
    channel = DynamicNTNChannel(ctx)
    m, cp = 64, 16
    rng = np.random.default_rng(3)
    tx = rng.normal(size=(2,m)) + 1j*rng.normal(size=(2,m))
    samples = np.r_[np.concatenate((tx[:, -cp:], tx), axis=1).ravel(), np.zeros(channel.max_delay_samples)]
    received = channel.apply_channel(samples)
    for slot in range(2):
        begin = slot*(m+cp)+cp
        expected = channel.channel_matrix(0, m, cp, slot) @ tx[slot]
        np.testing.assert_allclose(received[begin:begin+m], expected, atol=2e-14)
    assert np.count_nonzero(np.abs(channel.path_kernels[-1]) > 1e-8) > 1
    assert channel.max_delay_samples == 8
    with pytest.raises(ValueError, match="CP"):
        channel.channel_matrix(0, 64, 7)


@pytest.mark.parametrize("changes", [
    {"profile": "fake"}, {"duration_s": 0}, {"sample_rate_hz": float("nan")},
    {"seed": -1}, {"seed": True}, {"progress_knots": (0,.5,.5,1)},
    {"radial_projection_values": (1,0,2)}, {"stage_bounds": (.6,.4)},
    {"compensation_ratio": 1.1}, {"path_loss_db_values": (0,-1,0)},
    {"doppler_spread_hz_values": (-1,0,1)}, {"large_scale_mode": "unknown"},
    {"velocity_kmh": 0, "residual_cfo_hz": 390000, "doppler_spread_hz_values": (100000,100000,100000)},
])
def test_invalid_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        DynamicNTNRunContext.create(replace(DynamicNTNConfig(), **changes))


def test_time_and_history_boundaries():
    ctx = context()
    channel = DynamicNTNChannel(ctx)
    for t in (-1e-9, .020001, float("nan")):
        with pytest.raises(ValueError):
            ctx.state_at(t)
    with pytest.raises(ValueError):
        ctx.gains_at_samples(-1, 2)
    with pytest.raises(ValueError):
        channel.apply_channel(np.ones(2), history=np.ones(1))
    with pytest.raises(ValueError):
        channel.apply_channel(np.ones((2,2)))
    assert channel.apply_channel(np.array([])).shape == (0,)
