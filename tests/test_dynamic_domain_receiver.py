"""One receiver family, finite row budget, and actual waveform transforms."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from waveform_sim.core.modem import qam_demodulate, qam_modulate
from waveform_sim.simulation.compare_scan_backend import ScanConfig, WaveformScanSimulator
from waveform_sim.simulation import dynamic_domain_receiver as receiver


NAMES = ("OFDM", "OTFS", "AFDM")


def simulator(m=8, t=3):
    return WaveformScanSimulator(ScanConfig(m, t, 0, channel_model="awgn",
        afdm_c1=3/(2*m), afdm_c2=np.sqrt(2)/(2*m)))


def physical_matrices(sim, seed=8):
    rng = np.random.default_rng(seed)
    h = .12*(rng.standard_normal((sim.T, sim.M, sim.M))
             + 1j*rng.standard_normal((sim.T, sim.M, sim.M))) / np.sqrt(sim.M)
    return h + np.eye(sim.M)[None]


def actual_basis(sim, name):
    size = sim.M*sim.T
    return np.column_stack([sim._transmit(name, np.eye(size)[:, i].reshape(sim.T, sim.M)).reshape(-1)
                            for i in range(size)])


@pytest.mark.parametrize("name", NAMES)
def test_effective_channel_matches_real_transmit_channel_receive(name):
    sim = simulator()
    h = physical_matrices(sim)
    rng = np.random.default_rng(18)
    symbols = rng.standard_normal((sim.T, sim.M)) + 1j*rng.standard_normal((sim.T, sim.M))
    tx = sim._transmit(name, symbols)
    channel_output = np.einsum("tij,tj->ti", h, tx)
    expected = sim._receive(name, channel_output).reshape(-1)
    actual = receiver.effective_channel(name, h, sim)
    np.testing.assert_allclose(actual @ symbols.reshape(-1), expected, atol=3e-14)
    np.testing.assert_array_equal(h, physical_matrices(sim))


@pytest.mark.parametrize("name", NAMES)
def test_full_budget_converges_to_untruncated_lmmse(name):
    sim = simulator()
    h = physical_matrices(sim)
    rng = np.random.default_rng(44)
    y = rng.standard_normal((sim.T,sim.M)) + 1j*rng.standard_normal((sim.T,sim.M))
    size = sim.M*sim.T
    u = actual_basis(sim,name)
    h_full = np.zeros((size,size),complex)
    for slot in range(sim.T):
        h_full[slot*sim.M:(slot+1)*sim.M,slot*sim.M:(slot+1)*sim.M]=h[slot]
    g = u.conj().T@h_full@u
    a = 1.3*g
    expected = np.linalg.solve(a.conj().T@a + (.1+1e-12)*np.eye(size), a.conj().T@(u.conj().T@y.ravel()))
    actual, info = receiver.decode_domain_budget(name,y,h,sim,1.3,.1,size,2*size)
    np.testing.assert_allclose(actual,expected,atol=2e-10,rtol=2e-10)
    assert info["receiver_iterations_max"] <= 2*size
    assert info["retained_energy_fraction"] == pytest.approx(1)
    assert info["residual_energy_fraction"] == pytest.approx(0,abs=1e-14)


@pytest.mark.parametrize("name", NAMES)
def test_row_budget_and_iterations_are_common_and_use_only_estimated_matrix(name, monkeypatch):
    sim = simulator()
    h = physical_matrices(sim)
    y = np.ones((sim.T,sim.M),complex)
    observed = {}
    original = receiver._sparse_pcg_mmse
    def inspect(matrix, *args, **kwargs):
        observed["matrix"] = matrix.copy()
        return original(matrix,*args,**kwargs)
    monkeypatch.setattr(receiver,"_sparse_pcg_mmse",inspect)
    _,info = receiver.decode_domain_budget(name,y,h,sim,1.,.03,3,4)
    g = receiver.effective_channel(name,h,sim)
    kept = observed["matrix"]
    assert np.all(np.count_nonzero(kept,axis=1) <= 3)
    expected_energy = np.sort(np.abs(g)**2,axis=1)[:,-3:].sum()
    assert np.vdot(kept,kept).real == pytest.approx(expected_energy)
    assert info["receiver_method"] == "waveform_domain_sparse_pcg_lmmse"
    assert info["receiver_coefficients_per_row"] == 3
    assert info["receiver_iterations_max"] <= 4
    assert info["receiver_complexity_proxy"] <= 2*3*sim.M*sim.T*4
    assert info["retained_energy_fraction"] + info["residual_energy_fraction"] == pytest.approx(1)
    assert info["effective_noise_variance"] >= .03


@pytest.mark.parametrize("name", NAMES)
def test_high_snr_actual_qam_symbols_are_recovered_without_waveform_specific_penalty(name):
    sim = simulator(16,4)
    rng = np.random.default_rng(71)
    bits = rng.integers(0,2,sim.M*sim.T*2,dtype=np.uint8)
    symbols = qam_modulate(bits,"QPSK").reshape(sim.T,sim.M)
    tx = sim._transmit(name,symbols)
    h = np.broadcast_to(np.eye(sim.M),(sim.T,sim.M,sim.M)).copy()
    decoded,info = receiver.decode_domain_budget(name,tx,h,sim,1.,1e-10,3,8)
    np.testing.assert_array_equal(qam_demodulate(decoded,"QPSK"),bits)
    np.testing.assert_allclose(decoded,symbols.ravel(),atol=1e-8)
    assert info["receiver_iterations_max"] <= 8


def test_cancellation_and_invalid_resources_do_not_start_a_solver():
    sim = simulator()
    event = threading.Event(); event.set()
    with pytest.raises(InterruptedError):
        receiver.decode_domain_budget("OFDM",np.ones((3,8)),physical_matrices(sim),sim,1.,.1,3,4,event)
    with pytest.raises(ValueError,match="1024"):
        receiver.decode_domain_budget("OFDM",None,None,SimpleNamespace(M=512,T=3),1.,.1,3,4)


@pytest.mark.parametrize("changes", [dict(name="FDIDM"),dict(row_budget=0),dict(row_budget=True),
    dict(max_iterations=0),dict(scale=0),dict(noise_variance=-1),
    dict(received_time=np.ones((1,8))),dict(estimated_time_matrices=np.ones((3,8,7)))])
def test_invalid_receiver_configuration_is_rejected(changes):
    sim = simulator()
    args = dict(name="OFDM",received_time=np.ones((3,8)),estimated_time_matrices=physical_matrices(sim),
                simulator=sim,scale=1.,noise_variance=.1,row_budget=3,max_iterations=4)
    with pytest.raises(ValueError):
        receiver.decode_domain_budget(**{**args,**changes})
