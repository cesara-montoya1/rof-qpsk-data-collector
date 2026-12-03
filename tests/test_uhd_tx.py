"""Tests for pre-buffered zero-underrun UHD TX waveform synthesis."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from common.acquisition.uhd_tx import (
    _inject_send_frames,
    build_rrc_waveform,
    design_rrc_taps,
)
from common.generate_tx import generate_csprng_bits
from qpsk_src.demodulator import process_signal as process_qpsk
from qpsk_src.pipeline import load_tx_reference as load_qpsk_ref
from importlib import import_module

qam16_demod = import_module("16qam_src.demodulator")
qam16_pipeline = import_module("16qam_src.pipeline")


def test_design_rrc_taps_symmetry_and_unit_energy() -> None:
    taps = design_rrc_taps(sps=2, beta=0.35, span_symbols=11)
    assert len(taps) == 23
    assert np.allclose(taps, taps[::-1], atol=1e-12)
    assert np.sum(taps**2) == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="sps"):
        design_rrc_taps(sps=1)


def test_build_rrc_waveform_roundtrip_qpsk_and_16qam(tmp_path: Path) -> None:
    tx_file = tmp_path / "tx_csprng.txt"
    generate_csprng_bits(num_bits=16384, seed=2026, file_path=tx_file)

    for mod, sps in (("qpsk", 2), ("qpsk", 4), ("16qam", 4)):
        wf = build_rrc_waveform(mod=mod, tx_ref_path=tx_file, samp_sym=sps, peak_amplitude=0.70)
        assert wf.dtype == np.complex64
        assert wf.flags["C_CONTIGUOUS"]
        peak = max(float(np.max(np.abs(wf.real))), float(np.max(np.abs(wf.imag))))
        assert peak == pytest.approx(0.70, rel=1e-4)

        # Matched filter + downsample at symbol centers should recover 0 BER
        taps = design_rrc_taps(sps=sps, beta=0.35, span_symbols=11)
        h_circ = np.zeros(len(wf), dtype=np.float64)
        half = len(taps) // 2
        h_circ[: half + 1] = taps[half:]
        h_circ[-half:] = taps[:half]
        mf = np.fft.ifft(np.fft.fft(wf.astype(np.complex128)) * np.fft.fft(h_circ))
        syms = mf[::sps]

        if mod == "qpsk":
            ref = load_qpsk_ref(tx_file)
            res = process_qpsk(ref, syms, periodic_tx=True)
        else:
            ref = qam16_pipeline.load_tx_reference(tx_file)
            res = qam16_demod.process_signal(ref, syms, periodic_tx=True)

        assert res["ber"] == 0.0
        assert res["evm_rms_pct"] < 1.0


def test_build_rrc_waveform_differential_roundtrip(tmp_path: Path) -> None:
    tx_file = tmp_path / "tx_csprng.txt"
    generate_csprng_bits(num_bits=8192, seed=2026, file_path=tx_file)

    for mod, sps in (("qpsk", 2), ("qpsk", 4), ("16qam", 4)):
        wf = build_rrc_waveform(
            mod=mod,
            tx_ref_path=tx_file,
            samp_sym=sps,
            peak_amplitude=0.70,
            differential=True,
        )
        assert wf.dtype == np.complex64
        assert wf.flags["C_CONTIGUOUS"]

        taps = design_rrc_taps(sps=sps, beta=0.35, span_symbols=11)
        h_circ = np.zeros(len(wf), dtype=np.float64)
        half = len(taps) // 2
        h_circ[: half + 1] = taps[half:]
        h_circ[-half:] = taps[:half]
        mf = np.fft.ifft(np.fft.fft(wf.astype(np.complex128)) * np.fft.fft(h_circ))
        syms = np.tile(mf[::sps], 2)[137 : 137 + 1500] * 1j

        if mod == "qpsk":
            ref = load_qpsk_ref(tx_file, differential=True)
            res = process_qpsk(ref, syms, periodic_tx=True, differential=True)
        else:
            ref = qam16_pipeline.load_tx_reference(tx_file, differential=True)
            res = qam16_demod.process_signal(ref, syms, periodic_tx=True, differential=True)

        assert res["ber"] == 0.0
        assert res["evm_rms_pct"] < 1.0


def test_inject_send_frames_helper() -> None:
    assert _inject_send_frames("") == "num_send_frames=1024"
    assert _inject_send_frames("serial=327AB2E") == "serial=327AB2E,num_send_frames=1024"
    assert _inject_send_frames("serial=327AB2E,num_send_frames=512") == "serial=327AB2E,num_send_frames=512"
