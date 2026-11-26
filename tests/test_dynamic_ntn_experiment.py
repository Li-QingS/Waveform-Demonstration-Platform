"""Finite window accounting, cancellation and exact cross-page replay contracts."""
import numpy as np
import pytest

from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNConfig, DynamicNTNRunContext
from waveform_sim.simulation.dynamic_ntn_adapter import DynamicWaveformConfig
from waveform_sim.simulation import dynamic_waveform_compare as module
from waveform_sim.simulation.dynamic_waveform_compare import (
    DynamicExperimentConfig, DynamicNTNRunner, load_dynamic_trajectory, save_dynamic_result,
)


def context(frames=4):
    return DynamicNTNRunContext.create(DynamicNTNConfig(duration_s=frames * 128 / 960000))


def run(runner):
    runner.start()
    runner.wait(20)
    result = runner.export_result()
    assert result["status"] == "completed", result.get("error")
    return result


def test_actual_three_waveform_windows_and_exact_json_csv_replay(tmp_path):
    source = context()
    result = run(DynamicNTNRunner(source, experiment_config=DynamicExperimentConfig(window_count=2)))
    assert len(result["windows"]) == 2
    assert all(set(w["waveforms"]) == {"OFDM", "OTFS", "AFDM"} for w in result["windows"])
    assert result["windows"][0]["time_end_s"] == result["windows"][1]["time_start_s"]
    for w in result["windows"]:
        for values in w["waveforms"].values():
            assert values["total_symbols"] == 128
            assert values["ser"] == values["symbol_errors"] / values["total_symbols"]
            assert values["ber"] == values["bit_errors"] / values["total_bits"]
            assert values["sample_count"] == 256
    times = np.array([0, .13, .5, .799, 1]) * source.config.duration_s
    expected = source.state_at(times)
    for suffix in (".json", ".csv"):
        path = tmp_path / ("experiment" + suffix)
        save_dynamic_result(path, result)
        loaded = load_dynamic_trajectory(path)
        assert loaded.run_id != source.run_id
        assert loaded.trajectory_id == source.trajectory_id
        for key in ("path_gains", "orbital_doppler_hz", "residual_cfo_hz", "path_loss_db", "delays_s"):
            np.testing.assert_array_equal(loaded.state_at(times)[key], expected[key])


def test_four_single_waveforms_use_replayed_physical_trajectory():
    source = context(2)
    times = np.linspace(0, source.config.duration_s, 13)
    for name in ("FDIDM", "OFDM", "OTFS", "AFDM"):
        replay = DynamicNTNRunContext.from_trajectory(source.export_trajectory())
        result = run(DynamicNTNRunner(replay, experiment_config=DynamicExperimentConfig(waveforms=(name,), window_count=1)))
        assert set(result["windows"][0]["waveforms"]) == {name}
        np.testing.assert_array_equal(replay.state_at(times)["path_gains"], source.state_at(times)["path_gains"])


def test_cancel_discards_incomplete_window_and_restart_uses_fresh_run(monkeypatch):
    job = DynamicNTNRunner(context(8), experiment_config=DynamicExperimentConfig(window_count=2))
    original = module.simulate_dynamic_frame
    def interrupted(*args, **kwargs):
        if args[1] == 2:
            job.stop()
            raise InterruptedError()
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "simulate_dynamic_frame", interrupted)
    job.start()
    job.wait(20)
    assert job.snapshot()["status"] == "cancelled"
    assert job.snapshot()["windows"] == []
    assert job.export_result()["summary"] == []
    with pytest.raises(RuntimeError):
        job.start()


def test_partial_paired_frame_failure_never_publishes_window(monkeypatch):
    def failed(*args, **kwargs):
        raise RuntimeError("receiver failed")
    monkeypatch.setattr(module, "simulate_dynamic_frame", failed)
    job = DynamicNTNRunner(context(2), experiment_config=DynamicExperimentConfig(window_count=1))
    job.start()
    job.wait(20)
    assert job.snapshot()["status"] == "error"
    assert "receiver failed" in job.snapshot()["error"]
    assert not job.snapshot()["windows"]


def test_multiple_snrs_share_trajectory_bank_and_repeat_seeds_are_independent():
    result = run(DynamicNTNRunner(context(2), experiment_config=DynamicExperimentConfig(
        waveforms=("OFDM",), window_count=1, repetitions=2, ebn0_db_values=(8., 16.))))
    assert len(result["trajectories"]) == 2
    rows = result["windows"]
    assert rows[0]["trajectory_id"] == rows[1]["trajectory_id"]
    assert rows[2]["trajectory_id"] == rows[3]["trajectory_id"]
    assert rows[0]["trajectory_id"] != rows[2]["trajectory_id"]
    assert all(row["trajectory_count"] == 2 for row in result["summary"])
    assert rows[0]["channel"]["path_gains"] == rows[1]["channel"]["path_gains"]


@pytest.mark.parametrize("kwargs", [dict(waveforms=("FDIDM", "OFDM")), dict(window_count=0),
    dict(ebn0_db_values=(float("nan"),)), dict(ebn0_db_values=(12, 12)), dict(repetitions=True)])
def test_invalid_jobs_rejected_before_start(kwargs):
    with pytest.raises(ValueError):
        DynamicExperimentConfig(**kwargs).validated()


def test_cancel_retains_formal_counts_of_completed_trajectory_only(monkeypatch):
    source = context(2)
    job = DynamicNTNRunner(source, experiment_config=DynamicExperimentConfig(
        waveforms=("OFDM",), window_count=1, repetitions=2))
    original = module.simulate_dynamic_frame
    def interrupted(ctx, *args, **kwargs):
        if ctx.config.seed != source.config.seed:
            job.stop()
            raise InterruptedError()
        return original(ctx, *args, **kwargs)
    monkeypatch.setattr(module, "simulate_dynamic_frame", interrupted)
    job.start()
    job.wait(20)
    result = job.export_result()
    assert result["status"] == "cancelled"
    assert len(result["windows"]) == 1
    assert result["summary"][0]["trajectory_count"] == 1
    assert result["summary"][0]["total_symbols"] == 128
    assert result["summary"][0]["ci95"] is None


def test_restarting_loaded_trajectory_gets_unique_run_ids_without_changing_path():
    source = context(2)
    a = DynamicNTNRunner(source, experiment_config=DynamicExperimentConfig(window_count=1))
    b = DynamicNTNRunner(source, experiment_config=DynamicExperimentConfig(window_count=1))
    assert a.context.run_id != b.context.run_id != source.run_id
    assert a.context.trajectory_id == b.context.trajectory_id == source.trajectory_id
    np.testing.assert_array_equal(a.context.state_at(.0001)["path_gains"], b.context.state_at(.0001)["path_gains"])


def test_displayed_equivalent_power_matches_real_fir_impulse_responses():
    from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNChannel
    source = DynamicNTNRunContext.create(DynamicNTNConfig())
    trace = module._channel_trace(source)
    channel = DynamicNTNChannel(source)
    sample = round(source.config.duration_s * source.config.sample_rate_hz / 4)
    actual_power = 0.
    for tap in range(channel.max_delay_samples + 1):
        basis = np.zeros(channel.max_delay_samples + 1, complex)
        basis[tap] = 1.
        received = channel.apply_channel(basis[-1:], start_sample=sample, history=basis[:-1])
        actual_power += abs(received[0])**2
    assert trace["equivalent_channel_power"][100] == pytest.approx(actual_power)


def test_current_stage_matches_window_end_progress_not_midpoint():
    result = run(DynamicNTNRunner(context(2), experiment_config=DynamicExperimentConfig(window_count=1)))
    assert result["pass_progress"] == 1
    assert result["stage"] == "Receding"
    assert result["windows"][0]["channel"]["stage"] == "Closest Approach"
