"""Tests for demodulator module."""

import numpy as np
import pytest
from qpsk_src.demodulator import (
    QPSK_CONSTELLATION,
    modulate_qpsk,
    demodulate_qpsk,
    sync_signals,
    sync_signals_periodic,
    process_signal,
)
from qpsk_src.pipeline import load_tx_reference


def test_modulate_demodulate_roundtrip():
    """Test that modulate_qpsk followed by demodulate_qpsk accurately reconstructs bits."""
    bits = np.random.randint(0, 2, 1000)
    symbols = modulate_qpsk(bits)
    demodulated_bits = demodulate_qpsk(symbols)
    assert np.array_equal(bits, demodulated_bits)


def test_modulate_known_bits():
    """Test known bit mapping to QPSK constellation."""
    bits = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    symbols = modulate_qpsk(bits)
    expected = QPSK_CONSTELLATION
    np.testing.assert_allclose(symbols, expected)


def test_demodulate_known_symbols():
    """Test demodulating constellation points directly."""
    symbols = np.copy(QPSK_CONSTELLATION)
    bits = demodulate_qpsk(symbols)
    expected = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    assert np.array_equal(bits, expected)


def test_demodulate_noisy_equivalence():
    """Verify that demodulate_qpsk matches minimum Euclidean distance for arbitrary noisy samples."""
    np.random.seed(42)
    # Generate 10000 noisy samples across all quadrants
    samples = (np.random.randn(10000) + 1j * np.random.randn(10000)).astype(np.complex128)
    
    # Reference Euclidean distance computation
    distances = np.abs(samples[:, None] - QPSK_CONSTELLATION[None, :])
    indices = np.argmin(distances, axis=1)
    ref_bits = np.zeros(len(indices) * 2, dtype=int)
    ref_bits[0::2] = (indices >> 1) & 1
    ref_bits[1::2] = indices & 1

    actual_bits = demodulate_qpsk(samples)
    assert np.array_equal(actual_bits, ref_bits)



def test_sync_signals_perfect_match():
    """Test sync_signals when rx matches tx with a positive delay."""
    bits = np.random.randint(0, 2, 200)
    tx = modulate_qpsk(bits)
    delay_offset = 15
    # Create rx by prepending zeros (delay = 15)
    rx = np.concatenate([np.zeros(delay_offset, dtype=np.complex128), tx])

    tx_s, rx_s, detected_delay = sync_signals(tx, rx)
    assert detected_delay == delay_offset
    assert len(tx_s) == len(rx_s)
    np.testing.assert_allclose(tx_s, rx_s, atol=1e-5)


def test_process_signal_clean_with_rotation():
    """Test process_signal on a clean signal subject to delay and phase rotation."""
    bits = np.random.randint(0, 2, 400)
    tx_ref = modulate_qpsk(bits)
    rotation = -1j
    delay = 10
    rx_signal = np.concatenate([np.zeros(delay, dtype=np.complex128), tx_ref * (1 / rotation)])

    res = process_signal(tx_ref, rx_signal)
    assert res["ber"] == 0.0
    assert res["detected_delay"] == delay
    assert res["phase_rotation"] == rotation


def test_empty_signals():
    """Test handling of empty inputs in demodulator functions."""
    assert len(modulate_qpsk(np.array([]))) == 0
    assert len(demodulate_qpsk(np.array([]))) == 0
    tx_s, rx_s, delay = sync_signals(np.array([]), np.array([]))
    assert len(tx_s) == 0 and len(rx_s) == 0 and delay == 0


def test_process_signal_with_evm_options():
    """Test process_signal with warm-up skip and best-window search."""
    np.random.seed(42)
    bits = np.random.randint(0, 2, 800)
    tx_ref = modulate_qpsk(bits)
    # Add heavy noise to first 50 symbols, then low noise with a pristine segment
    noise = (np.random.normal(0, 0.05, len(tx_ref)) + 1j * np.random.normal(0, 0.05, len(tx_ref)))
    noise[:50] = 2.0  # heavy warm-up distortion
    noise[150:250] = 0.001  # pristine block
    rx = tx_ref + noise

    res = process_signal(tx_ref, rx, skip_initial_symbols=50, best_window_symbols=100)
    assert res["ber"] < 0.05
    assert res["evm_rms_pct"] < 15.0
    assert res["evm_best_rms_pct"] < res["evm_rms_pct"]
    assert res["evm_delta_rms_pct"] > 0
    assert res["best_window_start"] is not None


def test_sync_signals_periodic_evaluates_full_multi_period_burst():
    """Verify sync_signals_periodic aligns full multi-period and wrapped sub-period bursts."""
    empty_tx, empty_rx, empty_phase = sync_signals_periodic(
        np.array([], dtype=np.complex128), np.array([1 + 1j], dtype=np.complex128)
    )
    assert len(empty_tx) == 0 and len(empty_rx) == 0 and empty_phase == 0

    empty_tx2, empty_rx2, empty_phase2 = sync_signals_periodic(
        np.array([1 + 1j], dtype=np.complex128), np.array([], dtype=np.complex128)
    )
    assert len(empty_tx2) == 0 and len(empty_rx2) == 0 and empty_phase2 == 0

    rng = np.random.default_rng(42)
    tx_bits = rng.integers(0, 2, size=2000, dtype=int)
    tx_period = modulate_qpsk(tx_bits)  # 1000 symbols

    # Case 1: Multi-period burst (len(rx) > len(tx_period)) with 90-degree phase shift
    start_phase = 317
    n_rx = 2600
    rot = 1j
    indices = (np.arange(n_rx, dtype=np.int64) + start_phase) % len(tx_period)
    rx_multi = tx_period[indices] * rot

    tx_s, rx_s, detected_phase = sync_signals_periodic(tx_period, rx_multi)
    assert detected_phase == start_phase
    assert len(tx_s) == n_rx and len(rx_s) == n_rx
    np.testing.assert_allclose(tx_s * rot, rx_s, atol=1e-9)

    res_clean = process_signal(tx_period, rx_multi, periodic_tx=True)
    assert res_clean["ber"] == 0.0
    assert res_clean["detected_delay"] == start_phase
    assert res_clean["phase_rotation"] == -1j
    assert res_clean["evm_rms_pct"] < 1e-6

    # Inject errors strictly beyond the first period to verify full-burst BER evaluation
    rx_err = rx_multi.copy()
    rx_err[2000:2100] = -rx_err[2000:2100]
    res_err = process_signal(tx_period, rx_err, periodic_tx=True)
    # Negating a QPSK symbol in qpsk_src flips bit 0 while preserving bit 1 (1 bit error/symbol)
    assert res_err["ber"] == pytest.approx(100.0 / (2 * n_rx))
    assert res_err["detected_delay"] == start_phase

    # Case 2: Sub-period burst (len(rx) < len(tx_period)) wrapping past end of tx_period
    wrap_phase = 850
    n_sub = 350
    sub_indices = (np.arange(n_sub, dtype=np.int64) + wrap_phase) % len(tx_period)
    rx_sub = tx_period[sub_indices] * (-1j)

    tx_sub_s, rx_sub_s, detected_sub_phase = sync_signals_periodic(tx_period, rx_sub)
    assert detected_sub_phase == wrap_phase
    assert len(tx_sub_s) == n_sub and len(rx_sub_s) == n_sub
    np.testing.assert_allclose(tx_sub_s * (-1j), rx_sub_s, atol=1e-9)

    res_sub = process_signal(tx_period, rx_sub, periodic_tx=True)
    assert res_sub["ber"] == 0.0
    assert res_sub["detected_delay"] == wrap_phase
    assert res_sub["phase_rotation"] == 1j


def test_qpsk_load_tx_reference_odd_bit_length_tiles_exact_period(tmp_path):
    """Verify QPSK TX reference tiles odd-length bitstreams to cover both 2-bit alignments."""
    # Even bit length: no tiling (64 bits -> 32 symbols)
    p_even = tmp_path / "tx_even.txt"
    p_even.write_text("00011011" * 8, encoding="utf-8")
    syms_even = load_tx_reference(p_even)
    assert len(syms_even) == 32

    # Odd PRBS length (127 bits -> gcd(127, 2) = 1 -> 2x tiled -> 254 bits -> 127 symbols)
    rng = np.random.default_rng(127)
    raw_bits = rng.integers(0, 2, size=127, dtype=int)
    prbs_str = "".join(str(b) for b in raw_bits)
    p_odd = tmp_path / "tx_odd.txt"
    p_odd.write_text(prbs_str, encoding="utf-8")

    syms_odd = load_tx_reference(p_odd)
    assert len(syms_odd) == 127
    decoded_ref_bits = "".join(str(b) for b in demodulate_qpsk(syms_odd))
    assert decoded_ref_bits == (prbs_str * 2)

    # Continuous periodic transmission spanning multiple odd-PRBS wrap-arounds must yield BER == 0
    stream_bits = np.tile(raw_bits, 6)
    stream_syms = modulate_qpsk(stream_bits)  # 381 symbols = 3 exact periods of syms_odd
    rx_offset = 73
    rx_stream = stream_syms[rx_offset:]
    res = process_signal(syms_odd, rx_stream, periodic_tx=True)
    assert res["ber"] == 0.0
    assert res["detected_delay"] == rx_offset


def test_sync_signals_periodic_skips_warmup_transients():
    """Verify periodic sync ignores leading corrupted warm-up symbols exceeding one TX period."""
    rng = np.random.default_rng(77)
    tx_bits = rng.integers(0, 2, size=1000, dtype=int)
    tx_period = modulate_qpsk(tx_bits)  # n_tx = 500 symbols

    # Case 1: Active tail >= n_tx while leading warm-up corruption exceeds full period (600 > 500)
    skip_syms = 600
    start_phase = 123
    n_rx = 1600
    rot = -1j
    indices = (np.arange(n_rx, dtype=np.int64) + start_phase) % len(tx_period)
    rx = tx_period[indices] * rot
    rx[:skip_syms] = 50.0 * (rng.normal(size=skip_syms) + 1j * rng.normal(size=skip_syms))

    tx_s, rx_s, detected_phase = sync_signals_periodic(tx_period, rx, start_index=skip_syms)
    assert detected_phase == start_phase
    assert len(tx_s) == n_rx and len(rx_s) == n_rx

    res = process_signal(tx_period, rx, skip_initial_symbols=skip_syms, periodic_tx=True)
    assert res["ber"] == 0.0
    assert res["detected_delay"] == start_phase
    assert res["phase_rotation"] == 1j
    assert res["evm_rms_pct"] < 1e-6

    # Case 2: Active tail < n_tx (wrapped sub-period after warm-up skip)
    start_phase_short = 250
    n_rx_short = 900  # n_active = 300 < 500, wraps past end of tx_period
    indices_short = (np.arange(n_rx_short, dtype=np.int64) + start_phase_short) % len(tx_period)
    rx_short = tx_period[indices_short] * 1j
    rx_short[:skip_syms] = 50.0 * (rng.normal(size=skip_syms) + 1j * rng.normal(size=skip_syms))

    res_short = process_signal(
        tx_period, rx_short, skip_initial_symbols=skip_syms, periodic_tx=True
    )
    assert res_short["ber"] == 0.0
    assert res_short["detected_delay"] == start_phase_short
    assert res_short["phase_rotation"] == -1j

    # Case 3: start_index >= len(rx) falls back safely to start_index=0 without crashing
    tx_fb, rx_fb, phase_fb = sync_signals_periodic(
        tx_period, tx_period[:100], start_index=500
    )
    assert phase_fb == 0
    assert len(tx_fb) == 100 and len(rx_fb) == 100

