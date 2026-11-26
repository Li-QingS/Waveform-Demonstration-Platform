"""Compare like progress windows using independent, complete trajectories."""
from dataclasses import replace
import csv

import numpy as np
import pytest

from waveform_sim.simulation import dynamic_waveform_compare as experiments
from waveform_sim.simulation.dynamic_ntn_channel import DynamicNTNConfig, DynamicNTNRunContext
from waveform_sim.simulation.dynamic_waveform_compare import (
    DynamicExperimentConfig, DynamicNTNRunner, save_dynamic_result,
)


def context(frames=6, **changes):
    return DynamicNTNRunContext.create(DynamicNTNConfig(
        **{**dict(duration_s=frames * 128 / 960000), **changes}))


def complete(job):
    job.start()
    job.wait(15)
    result = job.export_result()
    assert result['status'] == 'completed', result['error']
    return result


def test_pooled_windows_sum_actual_counts_and_energies_without_inflating_link_rate(tmp_path):
    result = complete(DynamicNTNRunner(context(), experiment_config=DynamicExperimentConfig(
        window_count=3, repetitions=3, ebn0_db_values=(8., 16.))))
    pooled = result['progress_summary']
    assert len(pooled) == 6
    for summary in result['summary']:
        all_rows = [w['waveforms'][summary['waveform']] for w in result['windows']
                    if w['ebn0_db'] == summary['ebn0_db']]
        assert summary['bit_errors'] == sum(row['bit_errors'] for row in all_rows)
        assert summary['total_bits'] == sum(row['total_bits'] for row in all_rows)
        assert summary['ber'] == summary['bit_errors'] / summary['total_bits']
        assert 'ber_ci95' in summary
    for row in pooled:
        raw = [w for w in result['windows']
               if w['ebn0_db'] == row['ebn0_db'] and w['window_index'] == row['window_index']]
        assert row['trajectory_count'] == len(raw) == 3
        assert row['scope'] == 'independent_trajectory_aggregate'
        assert set(row['trajectory_ids']) == {w['trajectory_id'] for w in raw}
        assert row.get('trajectory_id') is None
        for name, values in row['waveforms'].items():
            for field in ('bit_errors', 'total_bits', 'symbol_errors', 'total_symbols',
                          'evm_error_energy', 'reference_energy', 'tx_energy', 'rx_energy', 'sample_count'):
                assert values[field] == pytest.approx(sum(w['waveforms'][name][field] for w in raw))
            assert values['ber'] == values['bit_errors'] / values['total_bits']
            assert values['ser'] == values['symbol_errors'] / values['total_symbols']
            observed_seconds = sum(w['time_end_s'] - w['time_start_s'] for w in raw)
            assert values['information_rate_bps'] == pytest.approx(values['total_bits'] / observed_seconds)
            assert values['tx_power'] == pytest.approx(values['tx_energy'] / values['sample_count'])
            assert values['evm_percent'] == pytest.approx(100*np.sqrt(values['evm_error_energy']/values['reference_energy']))
            for metric in ('ber', 'ser'):
                interval = values[f'{metric}_ci95']
                if values['bit_errors' if metric == 'ber' else 'symbol_errors']:
                    assert interval is not None and 0 <= interval[0] <= interval[1] <= 1
                else:
                    assert interval is None
    path = tmp_path / 'comparison.csv'
    save_dynamic_result(path, result)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['record_type'] == 'progress']
    assert len(rows) == 18
    assert {row['trajectory_count'] for row in rows} == {'3'}


def test_cancelled_partial_trajectory_never_enters_progress_aggregate(monkeypatch):
    source = context(2)
    job = DynamicNTNRunner(source, experiment_config=DynamicExperimentConfig(
        waveforms=('OFDM',), window_count=2, repetitions=2))
    original = experiments.simulate_dynamic_frame

    def interrupted(ctx, index, *args, **kwargs):
        if ctx.config.seed != source.config.seed and index == 1:
            job.stop()
            raise InterruptedError()
        return original(ctx, index, *args, **kwargs)

    monkeypatch.setattr(experiments, 'simulate_dynamic_frame', interrupted)
    job.start()
    job.wait(15)
    result = job.export_result()
    assert result['status'] == 'cancelled' and len(result['windows']) == 3
    assert len(result['progress_summary']) == 2
    for row in result['progress_summary']:
        assert row['trajectory_count'] == 1
        assert row['waveforms']['OFDM']['total_bits'] == 128
        assert row['waveforms']['OFDM']['ber_ci95'] is None


def test_pressure_scenario_validates_monotonic_public_dynamics_before_start():
    config = DynamicExperimentConfig(scenario='increasing_dynamics', window_count=2)
    valid = context(2, radial_projection_values=(0., .3, 1.),
                    doppler_spread_hz_values=(20., 400., 1200.))
    job = DynamicNTNRunner(valid, experiment_config=config)
    assert job.snapshot()['experiment_config']['scenario'] == 'increasing_dynamics'
    with pytest.raises(ValueError, match='monotonic|non-decreasing|递增'):
        DynamicNTNRunner(context(2), experiment_config=config)
    with pytest.raises(ValueError):
        replace(config, scenario='unknown').validated()


def test_pressure_rejects_cfo_crossing_zero_between_increasing_magnitude_knots():
    # The magnitudes increase at knots but dip to zero between the first two.
    source = context(2, radial_projection_values=(-.2, .4, .6))
    with pytest.raises(ValueError, match='non-decreasing|递增|过零'):
        DynamicNTNRunner(source, experiment_config=DynamicExperimentConfig(
            scenario='increasing_dynamics', window_count=2))
