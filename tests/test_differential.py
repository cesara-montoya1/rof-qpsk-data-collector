"""Tests for optional Gray-coded differential encoding (QPSK and 16-QAM)."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pytest

optnet_ml_dir = Path(__file__).resolve().parent.parent
if str(optnet_ml_dir) not in sys.path:
    sys.path.insert(0, str(optnet_ml_dir))

from common.differential import (
    GRAY_PAIR_TO_QUAD,
    QUAD_TO_GRAY_BITS,
    periodic_closure_repeats,
    resolve_cycle_slip_rotations,
    slice_quadrant,
    sync_signals_differential,
)
from common.generate_tx import generate_csprng_bits
from qpsk_src.demodulator import (
    QPSK_CONSTELLATION,
    demodulate_qpsk_differential,
    modulate_qpsk_differential,
    process_signal as process_qpsk,
)
from qpsk_src.diagnostics import generate_signal_diagnostics as qpsk_diagnostics
from qpsk_src.pipeline import load_tx_reference as load_qpsk_ref
from qpsk_src.plotter import plot_constellation as plot_qpsk_constellation

qam16_demod = import_module("16qam_src.demodulator")
qam16_diag = import_module("16qam_src.diagnostics")
qam16_pipeline = import_module("16qam_src.pipeline")
qam16_plotter = import_module("16qam_src.plotter")


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(np.asarray(a) != np.asarray(b)))


def test_dqpsk_gray_adjacency() -> None:
    for q in range(4):
        q_next = (q + 1) % 4
        assert _hamming(QUAD_TO_GRAY_BITS[q], QUAD_TO_GRAY_BITS[q_next]) == 1
        pair = (int(QUAD_TO_GRAY_BITS[q][0]) << 1) | int(QUAD_TO_GRAY_BITS[q][1])
        assert int(GRAY_PAIR_TO_QUAD[pair]) == q


def test_16qam_differential_constellation_and_gray_adjacency() -> None:
    # Build all 16 combinations from initial_quadrant=0 (first symbol only)
    points = []
    bits_by_point = {}
    for idx in range(16):
        b = np.array([(idx >> 3) & 1, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1], dtype=int)
        sym = qam16_demod.modulate_16qam_differential(b, initial_quadrant=0)[0]
        points.append(sym)
        key = (round(float(sym.real), 6), round(float(sym.imag), 6))
        bits_by_point[key] = b

    pts_arr = np.array(points, dtype=np.complex128)
    assert len(bits_by_point) == 16
    assert float(np.mean(np.abs(pts_arr) ** 2)) == pytest.approx(1.0, abs=1e-12)

    # Physical constellation set must match standard unit-power square 16-QAM
    std_keys = {
        (round(float(z.real), 6), round(float(z.imag), 6))
        for z in qam16_demod.QAM16_CONSTELLATION
    }
    assert set(bits_by_point.keys()) == std_keys

    # Verify Hamming distance 1 for nearest neighbors within the same quadrant
    # and across adjacent quadrants on the inner/outer boundary
    d_min = 2.0 / np.sqrt(10.0)
    keys = list(bits_by_point.keys())
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            dist = np.hypot(k1[0] - k2[0], k1[1] - k2[1])
            if np.isclose(dist, d_min, atol=1e-5):
                # Same quadrant OR symmetric quadrant step across axis
                q1 = int(slice_quadrant(np.array([k1[0] + 1j * k1[1]]))[0])
                q2 = int(slice_quadrant(np.array([k2[0] + 1j * k2[1]]))[0])
                if q1 == q2:
                    assert _hamming(bits_by_point[k1], bits_by_point[k2]) == 1


@pytest.mark.parametrize("rot", [1.0, 1j, -1.0, -1j])
def test_roundtrip_noiseless_qpsk_and_16qam(rot: complex) -> None:
    rng = np.random.default_rng(42)
    bits_qpsk = rng.integers(0, 2, size=4096, dtype=np.uint8)
    tx_qpsk = modulate_qpsk_differential(bits_qpsk)
    # Prepend reference symbol in quadrant 0 so all 2048 transitions are decoded
    tx_with_ref = np.concatenate(([QPSK_CONSTELLATION[0]], tx_qpsk))
    rx_qpsk = tx_with_ref * rot
    dec_qpsk = demodulate_qpsk_differential(rx_qpsk)
    assert np.array_equal(dec_qpsk, bits_qpsk)

    # Finite burst process_signal with leading delay and warm-up skip
    rx_delayed = np.concatenate((np.zeros(37, dtype=np.complex128), tx_qpsk * rot))
    res_q = process_qpsk(
        tx_qpsk,
        rx_delayed,
        skip_initial_symbols=20,
        periodic_tx=False,
        differential=True,
    )
    assert res_q["ber"] == 0.0
    assert res_q["detected_delay"] == 37
    assert res_q["evm_rms_pct"] < 1e-6
    assert res_q["cycle_slips"] == 0

    bits_16 = rng.integers(0, 2, size=4096, dtype=np.uint8)
    tx_16 = qam16_demod.modulate_16qam_differential(bits_16)
    ref_16 = qam16_demod.modulate_16qam_differential(np.array([0, 0, 0, 0]))
    rx_16_with_ref = np.concatenate((ref_16, tx_16)) * (2.5 * rot)
    # Must normalize amplitude before demodulate_16qam_differential
    rx_16_norm = qam16_demod.normalize_rx_to_tx(rx_16_with_ref, np.concatenate((ref_16, tx_16)))
    dec_16 = qam16_demod.demodulate_16qam_differential(rx_16_norm)
    assert np.array_equal(dec_16, bits_16)

    rx_16_delayed = np.concatenate((np.zeros(29, dtype=np.complex128), tx_16 * (2.5 * rot)))
    res_16 = qam16_demod.process_signal(
        tx_16,
        rx_16_delayed,
        skip_initial_symbols=20,
        periodic_tx=False,
        differential=True,
    )
    assert res_16["ber"] == 0.0
    assert res_16["detected_delay"] == 29
    assert res_16["evm_rms_pct"] < 1e-6
    assert res_16["cycle_slips"] == 0


@pytest.mark.parametrize("target_shift,expected_repeats", [(0, 1), (1, 4), (2, 2), (3, 4)])
def test_periodic_closure_wraparound_all_shifts(
    tmp_path: Path, target_shift: int, expected_repeats: int
) -> None:
    # Build 200-symbol QPSK sequence with exact net quadrant shift mod 4
    rng = np.random.default_rng(100 + target_shift)
    bits = rng.integers(0, 2, size=400, dtype=np.uint8)
    # Adjust last pair so sum(dq) % 4 == target_shift
    reshaped = bits[:-2].reshape(-1, 2)
    dq_prefix = GRAY_PAIR_TO_QUAD[(reshaped[:, 0] << 1) | reshaped[:, 1]]
    needed = (target_shift - int(np.sum(dq_prefix))) % 4
    bits[-2:] = QUAD_TO_GRAY_BITS[needed]

    assert periodic_closure_repeats(np.append(dq_prefix, needed)) == expected_repeats

    tx_file = tmp_path / f"tx_shift_{target_shift}.txt"
    tx_file.write_text("".join(str(int(b)) for b in bits), encoding="utf-8")

    tx_qpsk = load_qpsk_ref(tx_file, differential=True)
    assert len(tx_qpsk) == expected_repeats * 200

    # Create a periodic RX burst crossing multiple wrap-around seams
    offset = 173
    burst = np.tile(tx_qpsk, 3)[offset : offset + 900] * 1j
    res_q = process_qpsk(
        tx_qpsk,
        burst,
        skip_initial_symbols=50,
        periodic_tx=True,
        differential=True,
    )
    assert res_q["ber"] == 0.0
    assert res_q["evm_rms_pct"] < 1e-6

    # Same check for 16-QAM
    bits_16 = rng.integers(0, 2, size=800, dtype=np.uint8)
    reshaped_16 = bits_16[:-4].reshape(-1, 4)
    dq_16 = GRAY_PAIR_TO_QUAD[(reshaped_16[:, 0] << 1) | reshaped_16[:, 1]]
    needed_16 = (target_shift - int(np.sum(dq_16))) % 4
    bits_16[-4:-2] = QUAD_TO_GRAY_BITS[needed_16]
    tx_16_file = tmp_path / f"tx16_shift_{target_shift}.txt"
    tx_16_file.write_text("".join(str(int(b)) for b in bits_16), encoding="utf-8")

    tx_16 = qam16_pipeline.load_tx_reference(tx_16_file, differential=True)
    assert len(tx_16) == expected_repeats * 200
    burst_16 = np.tile(tx_16, 3)[offset : offset + 900] * (-1j)
    res_16 = qam16_demod.process_signal(
        tx_16,
        burst_16,
        skip_initial_symbols=50,
        periodic_tx=True,
        differential=True,
    )
    assert res_16["ber"] == 0.0
    assert res_16["evm_rms_pct"] < 1e-6


def test_cycle_slip_immunity_qpsk_and_16qam(tmp_path: Path) -> None:
    tx_file = tmp_path / "tx_csprng.txt"
    generate_csprng_bits(num_bits=16384, seed=2026, file_path=tx_file)

    rng = np.random.default_rng(2026)

    # --- QPSK with 3 mid-burst cycle slips + mild AWGN ---
    tx_diff_q = load_qpsk_ref(tx_file, differential=True)
    tx_std_q = load_qpsk_ref(tx_file, differential=False)
    n_burst = 10000
    rx_base_q = np.tile(tx_diff_q, 2)[111 : 111 + n_burst].copy()
    rx_std_base_q = np.tile(tx_std_q, 2)[111 : 111 + n_burst].copy()

    slip_profile = np.ones(n_burst, dtype=np.complex128)
    slip_profile[2500:5000] = 1j
    slip_profile[5000:7500] = -1.0
    slip_profile[7500:] = -1j

    noise_q = 0.05 * (rng.standard_normal(n_burst) + 1j * rng.standard_normal(n_burst))
    rx_slip_q = rx_base_q * slip_profile + noise_q
    rx_std_slip_q = rx_std_base_q * slip_profile + noise_q

    res_diff_q = process_qpsk(
        tx_diff_q, rx_slip_q, skip_initial_symbols=100, periodic_tx=True, differential=True
    )
    res_std_q = process_qpsk(
        tx_std_q, rx_std_slip_q, skip_initial_symbols=100, periodic_tx=True, differential=False
    )
    assert res_diff_q["ber"] < 2e-3
    assert res_diff_q["cycle_slips"] == 3
    assert 4.0 < res_diff_q["evm_rms_pct"] < 10.0
    assert res_std_q["ber"] > 0.25

    # --- 16-QAM with 3 mid-burst cycle slips + mild AWGN ---
    tx_diff_16 = qam16_pipeline.load_tx_reference(tx_file, differential=True)
    tx_std_16 = qam16_pipeline.load_tx_reference(tx_file, differential=False)
    rx_base_16 = np.tile(tx_diff_16, 4)[77 : 77 + n_burst].copy()
    rx_std_base_16 = np.tile(tx_std_16, 4)[77 : 77 + n_burst].copy()

    noise_16 = 0.03 * (rng.standard_normal(n_burst) + 1j * rng.standard_normal(n_burst))
    rx_slip_16 = rx_base_16 * slip_profile + noise_16
    rx_std_slip_16 = rx_std_base_16 * slip_profile + noise_16

    res_diff_16 = qam16_demod.process_signal(
        tx_diff_16, rx_slip_16, skip_initial_symbols=100, periodic_tx=True, differential=True
    )
    res_std_16 = qam16_demod.process_signal(
        tx_std_16, rx_std_slip_16, skip_initial_symbols=100, periodic_tx=True, differential=False
    )
    assert res_diff_16["ber"] < 2e-3
    assert res_diff_16["cycle_slips"] == 3
    assert 2.0 < res_diff_16["evm_rms_pct"] < 7.0
    assert res_std_16["ber"] > 0.20


def test_warmup_isolation_ignores_corrupted_prefix() -> None:
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=2000, dtype=np.uint8)
    tx_q = modulate_qpsk_differential(bits)
    rx_q = tx_q.copy()
    # Corrupt first 50 symbols completely (including symbol 49!)
    rx_q[:50] = -tx_q[:50] * 1j

    res = process_qpsk(
        tx_q, rx_q, skip_initial_symbols=50, periodic_tx=False, differential=True
    )
    assert res["ber"] == 0.0
    assert res["evm_rms_pct"] < 1e-6


def test_resolve_cycle_slip_rotations_preserves_isolated_errors() -> None:
    rng = np.random.default_rng(99)
    tx = QPSK_CONSTELLATION[rng.integers(0, 4, size=500)]
    rx = tx.copy()
    # Flip 1 isolated symbol in the middle -> smoothed window must stay at 1+0j
    rx[250] = -rx[250]
    rot_seq, dom, slips = resolve_cycle_slip_rotations(tx, rx, window=65)
    assert slips == 0
    assert dom == complex(1)
    assert np.all(rot_seq == 1.0 + 0.0j)


def test_plot_constellation_and_diagnostics_differential_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    bits_q = rng.integers(0, 2, size=2000, dtype=np.uint8)
    tx_q = modulate_qpsk_differential(bits_q)
    rx_q = tx_q * 1j
    rx_q[500:] *= 1j  # inject 1 cycle slip

    out_png_q, metrics_q = plot_qpsk_constellation(
        rx_q,
        tx_q,
        output_file=tmp_path / "qpsk_diff.png",
        skip_initial_symbols=10,
        best_window_symbols=200,
        show=False,
        return_metrics=True,
        differential=True,
    )
    assert out_png_q.is_file()
    assert metrics_q["ber"] < 2e-3
    assert "slips=1" in metrics_q["best_rotation"]

    diag_q = qpsk_diagnostics(
        rx_q,
        tx_q,
        output_dir=tmp_path / "diag_q",
        skip_initial_symbols=10,
        differential=True,
    )
    assert len(diag_q) == 4
    assert all(p.is_file() for p in diag_q)

    bits_16 = rng.integers(0, 2, size=4000, dtype=np.uint8)
    tx_16 = qam16_demod.modulate_16qam_differential(bits_16)
    rx_16 = tx_16 * (-1j)
    rx_16[500:] *= 1j

    out_png_16, metrics_16 = qam16_plotter.plot_constellation(
        rx_16,
        tx_16,
        output_file=tmp_path / "16qam_diff.png",
        skip_initial_symbols=10,
        best_window_symbols=200,
        show=False,
        return_metrics=True,
        differential=True,
    )
    assert out_png_16.is_file()
    assert metrics_16["ber"] < 2e-3
    assert "slips=1" in metrics_16["best_rotation"]

    diag_16 = qam16_diag.generate_signal_diagnostics(
        rx_16,
        tx_16,
        output_dir=tmp_path / "diag_16",
        skip_initial_symbols=10,
        differential=True,
    )
    assert len(diag_16) == 4
    assert all(p.is_file() for p in diag_16)


def test_offline_dsp_differential_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("gnuradio")
    from common.acquisition.uhd_tx import build_rrc_waveform
    from tools.offline_dsp import run_offline_dsp

    tx_file = tmp_path / "tx_csprng.txt"
    generate_csprng_bits(num_bits=16384, seed=2026, file_path=tx_file)

    for mod in ("qpsk", "16qam"):
        wf = build_rrc_waveform(mod=mod, tx_ref_path=tx_file, samp_sym=4, differential=True)
        burst = np.tile(wf, 3)
        iq_path = tmp_path / f"{mod}_diff.complex64"
        burst.astype(np.complex64).tofile(iq_path)

        res = run_offline_dsp(
            raw_iq_path=iq_path,
            mod=mod,
            tx_ref_path=tx_file,
            samp_rate=61.44e6,
            samp_sym=4,
            skip_initial_symbols=1000,
            differential=True,
        )
        assert res["ber"] == 0.0
