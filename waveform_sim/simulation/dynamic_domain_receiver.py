"""Common-budget symbol-domain receivers for dynamic waveform comparisons.

Only observed samples and supplied CSI enter this module. OFDM, rectangular
OTFS and DAFT-AFDM use exactly the same largest-estimated-coefficients rule and
the same sparse PCG LMMSE family; their basis, not a waveform-specific penalty,
changes the effective matrix. Its maximum dimension is 1024 information symbols.

The dense O(N**2) effective matrix is constructed with FFTs and small blocks,
never a dense N-by-N basis multiplication. Truncated estimated interference is
treated as zero-mean, unit-symbol-power residual interference: its mean row
energy times transmit scale squared is added to noise variance for every
waveform. This is a receiver model, not measured extra noise in the channel.
"""
from __future__ import annotations

import math

import numpy as np

from .compare_scan_backend import _sparse_pcg_mmse


MAX_DOMAIN_SYMBOLS = 1024
SUPPORTED_WAVEFORMS = ("OFDM", "OTFS", "AFDM")


def _cancel(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError("Dynamic domain receiver cancelled")


def _integer(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


def _dimensions(simulator):
    try:
        m = _integer(simulator.M, "M")
        t = _integer(simulator.T, "T")
    except AttributeError as exc:
        raise ValueError("A waveform simulator with M and T is required") from exc
    if m*t > MAX_DOMAIN_SYMBOLS:
        raise ValueError("Symbol-domain receiver is limited to 1024 information symbols")
    return m,t


def _name(value):
    value = str(value).upper()
    if value not in SUPPORTED_WAVEFORMS:
        raise ValueError("Domain-budget reception supports OFDM, OTFS and AFDM")
    return value


def _finite(value, label, *, positive=False):
    if isinstance(value,(bool,np.bool_)):
        raise ValueError(f"{label} must be a finite number")
    try:
        result=float(value)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"{label} must be {'positive' if positive else 'non-negative'} and finite")
    return result


def effective_channel(name, estimated_time_matrices, simulator, stop_event=None):
    """Return U^H diag(H_t) U in actual symbol vectorization order.

    For this platform's rectangular OTFS transmitter the IFFT cancels the
    delay-axis FFT, leaving U=F_T^H tensor I_M. Thus block (p,q) equals the
    time-axis FFT of H at (p-q) modulo T, divided by T. The OFDM and AFDM
    symbol transforms remain block diagonal and use two FFT axes per block.
    """
    _cancel(stop_event)
    name=_name(name)
    m,t=_dimensions(simulator)
    h=np.asarray(estimated_time_matrices,dtype=np.complex128)
    if h.shape != (t,m,m) or not np.all(np.isfinite(h)):
        raise ValueError("estimated_time_matrices must be finite with shape (T, M, M)")
    if name == "OTFS":
        spectrum=np.fft.fft(h,axis=0)/t
        indices=(np.arange(t)[:,None]-np.arange(t)[None,:])%t
        result=spectrum[indices].transpose(0,2,1,3).reshape(t*m,t*m)
    else:
        if name == "AFDM":
            n=np.arange(m)
            c1=float(simulator.cfg.afdm_c1)
            c2=float(simulator.cfg.afdm_c2)
            d1=np.exp(-2j*np.pi*c1*n*n)
            d2=np.exp(-2j*np.pi*c2*n*n)
            h=d1[None,:,None]*h*d1.conj()[None,None,:]
        blocks=np.fft.ifft(np.fft.fft(h,axis=1,norm="ortho"),axis=2,norm="ortho")
        if name == "AFDM":
            blocks=d2[None,:,None]*blocks*d2.conj()[None,None,:]
        result=np.zeros((t*m,t*m),dtype=np.complex128)
        for slot in range(t):
            _cancel(stop_event)
            section=slice(slot*m,(slot+1)*m)
            result[section,section]=blocks[slot]
    _cancel(stop_event)
    return result


def decode_domain_budget(name, received_time, estimated_time_matrices, simulator,
                         scale, noise_variance, row_budget, max_iterations,
                         stop_event=None):
    """Decode one frame under a common row and iteration budget.

    ``row_budget`` is an upper bound, capped at N. Support is selected solely
    from the supplied estimated effective channel. No run context, physical
    gains, transmitted symbols or waveform-specific ranking enters selection.
    Full K=N converges to the same untruncated LMMSE as the reference receiver
    when sufficient iterations are allowed.
    """
    _cancel(stop_event)
    name=_name(name)
    m,t=_dimensions(simulator)
    row_budget=_integer(row_budget,"row_budget")
    max_iterations=_integer(max_iterations,"max_iterations")
    scale=_finite(scale,"scale",positive=True)
    noise_variance=_finite(noise_variance,"noise_variance")
    y=np.asarray(received_time,dtype=np.complex128)
    if y.shape != (t,m) or not np.all(np.isfinite(y)):
        raise ValueError("received_time must be finite with shape (T, M)")
    g=effective_channel(name,estimated_time_matrices,simulator,stop_event)
    size=m*t
    k=min(row_budget,size)
    with np.errstate(over="ignore",invalid="ignore"):
        power=np.abs(g)**2
        total_energy=float(power.sum())
    if not math.isfinite(total_energy) or not math.isfinite(scale*scale):
        raise ValueError("Estimated channel energy or transmit scale exceeds numerical range")
    # Stable ordering makes equal-strength support deterministic across queries.
    columns=np.argsort(-power,axis=1,kind="stable")[:,:k]
    rows=np.arange(size)[:,None]
    sparse=np.zeros_like(g)
    sparse[rows,columns]=g[rows,columns]
    retained=float(power[rows,columns].sum())
    omitted=max(0.,total_energy-retained)
    interference_variance=scale*scale*omitted/size
    effective_noise=noise_variance+interference_variance
    if not math.isfinite(effective_noise):
        raise ValueError("Receiver noise and omitted interference exceed numerical range")
    _cancel(stop_event)
    observation=simulator._receive(name,y).reshape(-1)
    decoded,iterations,applications=_sparse_pcg_mmse(
        sparse,observation,scale,effective_noise,1e-12,
        max_iterations=max_iterations,stop_event=stop_event)
    _cancel(stop_event)
    fraction=min(1.,max(0.,retained/total_energy)) if total_energy else 1.
    info={"receiver_method":"waveform_domain_sparse_pcg_lmmse",
          "row_budget":row_budget,"receiver_coefficients_per_row":k,
          "max_iterations":max_iterations,"receiver_iterations_max":int(iterations),
          "receiver_complexity_proxy":int(applications),
          "receiver_matrix_nonzeros":int(np.count_nonzero(sparse)),
          "retained_energy_fraction":fraction,"residual_energy_fraction":1.-fraction,
          "estimated_channel_energy":total_energy,
          "omitted_interference_variance":interference_variance,
          "effective_noise_variance":effective_noise,
          "support_selection_source":"estimated_waveform_domain_channel",
          "receiver_budget_note":"same largest estimated coefficients per row and PCG iteration cap; excludes CSI and transforms",
          "interference_model":"mean dropped row energy times scale squared; unit-power independent symbols"}
    return decoded,info
