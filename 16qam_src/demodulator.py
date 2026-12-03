"""16-QAM Demodulation, Modulation, Synchronization, and Signal Processing Core."""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from common.differential import (
    GRAY_PAIR_TO_QUAD,
    QUAD_DEROTATIONS,
    QUAD_ROTATIONS,
    QUAD_TO_GRAY_BITS,
    periodic_closure_repeats,
    resolve_cycle_slip_rotations,
    slice_quadrant,
    sync_signals_differential,
)

from .evm import compute_evm

# Gray-coded unit-average-power square 16-QAM constellation:
# 2-bit Gray PAM-4 per axis:
#   00 -> -3 / sqrt(10)
#   01 -> -1 / sqrt(10)
#   11 -> +1 / sqrt(10)
#   10 -> +3 / sqrt(10)
# Symbol index (b0, b1, b2, b3): (b0, b1) selects I, (b2, b3) selects Q.
INV_SQRT10 = float(1.0 / np.sqrt(10.0))
QAM16_THRESHOLD = float(2.0 * INV_SQRT10)
_PAM4_MAP = {
    0b00: -3.0 * INV_SQRT10,
    0b01: -1.0 * INV_SQRT10,
    0b11: 1.0 * INV_SQRT10,
    0b10: 3.0 * INV_SQRT10,
}

QAM16_CONSTELLATION = np.array(
    [
        complex(_PAM4_MAP[(idx >> 2) & 0b11], _PAM4_MAP[idx & 0b11])
        for idx in range(16)
    ],
    dtype=np.complex128,
)


def modulate_16qam(bits: np.ndarray) -> np.ndarray:
    """
    Modulates a 1D binary array into Gray-coded unit-power 16-QAM complex symbols.

    Each 4-bit tuple (b0, b1, b2, b3) maps (b0, b1) to I and (b2, b3) to Q using
    Gray PAM-4 levels {-3, -1, +1, +3} / sqrt(10). Trailing incomplete symbols
    are zero-padded to a multiple of 4 bits.

    Args:
        bits: 1D array of binary values (0 or 1).

    Returns:
        1D numpy array of complex 16-QAM symbols.
    """
    bits_arr = np.asarray(bits, dtype=int)
    if len(bits_arr) == 0:
        return np.array([], dtype=np.complex128)

    remainder = len(bits_arr) % 4
    if remainder != 0:
        bits_arr = np.concatenate([bits_arr, np.zeros(4 - remainder, dtype=int)])

    reshaped = bits_arr.reshape(-1, 4)
    indices = (
        (reshaped[:, 0] << 3)
        | (reshaped[:, 1] << 2)
        | (reshaped[:, 2] << 1)
        | reshaped[:, 3]
    )
    return QAM16_CONSTELLATION[indices]


def demodulate_16qam(signal: np.ndarray) -> np.ndarray:
    """
    Demodulates a 1D array of complex unit-power 16-QAM samples into bits using
    optimal Gray-coded axis thresholds at 0 and +/- 2 / sqrt(10).

    Args:
        signal: 1D numpy array of normalized complex 16-QAM samples.

    Returns:
        1D numpy array of bits (0 or 1).
    """
    sig_arr = np.asarray(signal)
    if len(sig_arr) == 0:
        return np.array([], dtype=int)

    re = sig_arr.real
    im = sig_arr.imag

    bits = np.empty(len(sig_arr) * 4, dtype=int)
    bits[0::4] = re >= 0.0
    bits[1::4] = np.abs(re) < QAM16_THRESHOLD
    bits[2::4] = im >= 0.0
    bits[3::4] = np.abs(im) < QAM16_THRESHOLD
    return bits


def modulate_16qam_differential(
    bits: np.ndarray,
    initial_quadrant: int = 0,
    periodic_closure: bool = False,
) -> np.ndarray:
    """Modulate bits into 90-degree rotationally invariant Gray quadrant-differential 16-QAM.

    For each 4-bit symbol ``(b0, b1, b2, b3)``:
    - ``(b0, b1)`` selects the Gray-coded CCW quadrant step ``dq`` in ``{0, 1, 2, 3}``.
    - ``(b2, b3)`` selects the Gray-coded 2x2 sub-point in Quadrant I
      (``{1, 3} / sqrt(10)`` along local I/Q), then rotates by ``q_tx[k]``.
    """
    bits_arr = np.asarray(bits, dtype=int)
    if len(bits_arr) == 0:
        return np.array([], dtype=np.complex128)

    remainder = len(bits_arr) % 4
    if remainder != 0:
        bits_arr = np.concatenate([bits_arr, np.zeros(4 - remainder, dtype=int)])

    reshaped = bits_arr.reshape(-1, 4)
    dq = GRAY_PAIR_TO_QUAD[(reshaped[:, 0] << 1) | reshaped[:, 1]]
    i_q1 = np.where(reshaped[:, 2] == 0, 1.0, 3.0) * INV_SQRT10
    q_q1 = np.where(reshaped[:, 3] == 0, 1.0, 3.0) * INV_SQRT10
    z_q1 = (i_q1 + 1j * q_q1).astype(np.complex128)

    if periodic_closure:
        repeats = periodic_closure_repeats(dq)
        if repeats > 1:
            dq = np.tile(dq, repeats)
            z_q1 = np.tile(z_q1, repeats)

    q_tx = (int(initial_quadrant) + np.cumsum(dq)) % 4
    return z_q1 * QUAD_ROTATIONS[q_tx]


def demodulate_16qam_differential(signal: np.ndarray) -> np.ndarray:
    """Demodulate unit-power Gray quadrant-differential 16-QAM symbols into bits.

    Returns ``4 * (len(signal) - 1)`` bits because sample 0 serves as the phase
    reference for sample 1.
    """
    sig_arr = np.asarray(signal)
    if len(sig_arr) < 2:
        return np.array([], dtype=int)

    q = slice_quadrant(sig_arr)
    dq = (q[1:] - q[:-1]) % 4
    b01 = QUAD_TO_GRAY_BITS[dq]

    z_q1 = sig_arr[1:] * QUAD_DEROTATIONS[q[1:]]
    b2 = (z_q1.real >= QAM16_THRESHOLD).astype(int)
    b3 = (z_q1.imag >= QAM16_THRESHOLD).astype(int)

    bits = np.empty((len(sig_arr) - 1) * 4, dtype=int)
    bits[0::4] = b01[:, 0]
    bits[1::4] = b01[:, 1]
    bits[2::4] = b2
    bits[3::4] = b3
    return bits


def sync_signals(
    tx: np.ndarray, rx: np.ndarray, eps: float = 1e-9
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Synchronizes tx and rx signals by cross-correlating I and Q components independently.

    Args:
        tx: 1D complex array representing transmitted reference symbols.
        rx: 1D complex array representing received signal samples.
        eps: Epsilon parameter for numerical stability during normalization.

    Returns:
        Tuple of (tx_sync, rx_sync, delay) where tx_sync and rx_sync are aligned slices.
    """
    if len(tx) == 0 or len(rx) == 0:
        return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128), 0

    tx_i = (tx.real - np.mean(tx.real)) / (np.std(tx.real) + eps)
    tx_q = (tx.imag - np.mean(tx.imag)) / (np.std(tx.imag) + eps)
    rx_i = (rx.real - np.mean(rx.real)) / (np.std(rx.real) + eps)
    rx_q = (rx.imag - np.mean(rx.imag)) / (np.std(rx.imag) + eps)

    corr_ii = np.correlate(rx_i, tx_i, mode="full")
    corr_qq = np.correlate(rx_q, tx_q, mode="full")
    total_corr = corr_ii + corr_qq

    lags = np.arange(-len(tx) + 1, len(rx))
    delay = int(lags[np.argmax(total_corr)])

    if delay < 0:
        rx_sync = rx[0 : len(tx) + delay]
        tx_sync = tx[-delay : -delay + len(rx_sync)]
    else:
        rx_sync = rx[delay : delay + len(tx)]
        tx_sync = tx[: len(rx_sync)]

    return tx_sync, rx_sync, delay


def sync_signals_complex(
    tx: np.ndarray, rx: np.ndarray, eps: float = 1e-9
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Synchronizes tx and rx signals using fast FFT complex cross-correlation magnitude.
    Delay estimation is robust against carrier phase offset and runs in O(N log N).
    """
    n_tx, n_rx = len(tx), len(rx)
    if n_tx == 0 or n_rx == 0:
        return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128), 0

    tx_norm = (tx - np.mean(tx)) / (np.std(tx) + eps)
    rx_norm = (rx - np.mean(rx)) / (np.std(rx) + eps)

    conv_len = n_rx + n_tx - 1
    fft_len = 1 << conv_len.bit_length()

    fft_rx = np.fft.fft(rx_norm, fft_len)
    fft_tx = np.fft.fft(tx_norm, fft_len)
    corr_fft = np.fft.ifft(fft_rx * np.conj(fft_tx))

    # Unwrap circular lags: negative lags [-(n_tx-1) .. -1] then positive [0 .. n_rx-1]
    corr_full = np.concatenate([corr_fft[fft_len - (n_tx - 1) :], corr_fft[:n_rx]])
    total_corr = np.abs(corr_full)

    lags = np.arange(-n_tx + 1, n_rx)
    delay = int(lags[np.argmax(total_corr)])

    if delay < 0:
        rx_sync = rx[0 : n_tx + delay]
        tx_sync = tx[-delay : -delay + len(rx_sync)]
    else:
        rx_sync = rx[delay : delay + n_tx]
        tx_sync = tx[: len(rx_sync)]

    return tx_sync, rx_sync, delay


def sync_signals_periodic(
    tx_period: np.ndarray,
    rx: np.ndarray,
    eps: float = 1e-9,
    start_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Synchronizes a continuously repeating periodic TX sequence against an arbitrary-length
    RX burst using circular FFT cross-correlation magnitude, aligning every RX sample.

    Args:
        tx_period: 1D complex array representing one full period of transmitted symbols.
        rx: 1D complex array representing received signal samples.
        eps: Epsilon parameter for numerical stability during normalization.
        start_index: Optional leading sample offset in rx to ignore during phase estimation
            (e.g., equalizer/AGC warm-up transients). Returned arrays remain full-length.

    Returns:
        Tuple of (tx_sync, rx_sync, start_phase) where len(tx_sync) == len(rx_sync) == len(rx)
        and start_phase is the symbol index in [0, len(tx_period)) aligning rx[0] to tx_period.
    """
    n_tx, n_rx = len(tx_period), len(rx)
    if n_tx == 0 or n_rx == 0:
        return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128), 0

    s = max(0, int(start_index))
    if s >= n_rx:
        s = 0
    rx_active = rx[s:]
    n_active = len(rx_active)

    tx_norm = (tx_period - np.mean(tx_period)) / (np.std(tx_period) + eps)

    if n_active >= n_tx:
        rx_seg = rx_active[:n_tx]
        rx_norm = (rx_seg - np.mean(rx_seg)) / (np.std(rx_seg) + eps)
        corr = np.fft.ifft(np.fft.fft(tx_norm) * np.conj(np.fft.fft(rx_norm)))
        phase_at_s = int(np.argmax(np.abs(corr)))
    else:
        rx_norm = (rx_active - np.mean(rx_active)) / (np.std(rx_active) + eps)
        tx_double = np.concatenate([tx_norm, tx_norm])
        fft_len = 1 << (len(tx_double) + n_active - 1).bit_length()
        corr_fft = np.fft.ifft(
            np.fft.fft(tx_double, fft_len) * np.conj(np.fft.fft(rx_norm, fft_len))
        )
        phase_at_s = int(np.argmax(np.abs(corr_fft[:n_tx])))

    start_phase = int((phase_at_s - s) % n_tx)
    indices = (np.arange(n_rx, dtype=np.int64) + start_phase) % n_tx
    return tx_period[indices], rx, start_phase


def normalize_rx_to_tx(
    rx_s: np.ndarray, tx_s: np.ndarray, skip_initial_symbols: int = 0, eps: float = 1e-12
) -> np.ndarray:
    """Normalizes received symbol RMS power to match transmitted reference RMS power."""
    start_idx = max(0, int(skip_initial_symbols))
    tx_ref = tx_s[start_idx:] if start_idx < len(tx_s) else tx_s
    rx_ref = rx_s[start_idx:] if start_idx < len(rx_s) else rx_s
    tx_power = float(np.mean(np.abs(tx_ref) ** 2))
    rx_power = float(np.mean(np.abs(rx_ref) ** 2))
    scale = float(np.sqrt(tx_power / (rx_power + eps)))
    return rx_s * scale


def process_signal(
    tx_ref: np.ndarray,
    rx_signal: np.ndarray,
    skip_initial_symbols: int = 0,
    best_window_symbols: Optional[int] = None,
    periodic_tx: bool = False,
    differential: bool = False,
) -> Dict[str, Any]:
    """
    Finds the optimal delay and phase rotation (1, 1j, -1, -1j) producing
    the minimum Bit Error Rate (BER) for 16-QAM, and computes Error Vector Magnitude (EVM).

    Args:
        tx_ref: 1D complex array of transmitted reference symbols.
        rx_signal: 1D complex array of received signal samples.
        skip_initial_symbols: Number of initial symbols to ignore to allow equalizer/PLL/AGC warm-up.
        best_window_symbols: Optional contiguous block size (M) to find the lowest-noise EVM window.
        periodic_tx: If True, treat tx_ref as a continuously repeating periodic sequence and align
            the full RX burst via sync_signals_periodic; otherwise use finite-burst sync_signals_complex.
        differential: If True, use cycle-slip-immune differential synchronization and Gray
            quadrant-differential 16-QAM demodulation.

    Returns:
        Dict containing:
            - 'ber': Minimum BER achieved (float)
            - 'detected_delay': Estimated delay in samples (int)
            - 'phase_rotation': Phase rotation factor that produced minimum BER (complex)
            - 'evm_rms_pct': RMS EVM in percent (%)
            - 'evm_db': RMS EVM in dB
            - 'evm_peak_pct': Peak EVM in percent (%)
            - 'evm_best_rms_pct': Best-window RMS EVM (%) or None
            - 'evm_best_db': Best-window EVM in dB or None
            - 'evm_delta_rms_pct': Delta EVM (%) or None
            - 'evm_delta_db': Delta EVM in dB or None
            - 'best_window_start': Start index of best window or None
    """
    rotations = [1, 1j, -1, -1j]
    best_ber = 1.0
    best_delay = 0
    best_rotation = 1
    best_tx_s = None
    best_rx_s = None

    if len(tx_ref) == 0 or len(rx_signal) == 0:
        out = {
            "ber": 1.0,
            "detected_delay": 0,
            "phase_rotation": complex(1),
            "evm_rms_pct": float("nan"),
            "evm_db": float("nan"),
            "evm_peak_pct": float("nan"),
            "evm_best_rms_pct": None if best_window_symbols is None else float("nan"),
            "evm_best_db": None if best_window_symbols is None else float("nan"),
            "evm_delta_rms_pct": None if best_window_symbols is None else float("nan"),
            "evm_delta_db": None if best_window_symbols is None else float("nan"),
            "best_window_start": None,
        }
        if differential:
            out["cycle_slips"] = 0
        return out

    if differential:
        start_idx = max(0, int(skip_initial_symbols))
        tx_s, rx_s, delay = sync_signals_differential(
            tx_ref,
            rx_signal,
            periodic_tx=periodic_tx,
            start_index=start_idx,
        )
        n_sym = min(len(tx_s), len(rx_s))
        if n_sym < 2 or start_idx >= n_sym - 1:
            return {
                "ber": 1.0,
                "detected_delay": int(delay),
                "phase_rotation": complex(1),
                "evm_rms_pct": float("nan"),
                "evm_db": float("nan"),
                "evm_peak_pct": float("nan"),
                "evm_best_rms_pct": None if best_window_symbols is None else float("nan"),
                "evm_best_db": None if best_window_symbols is None else float("nan"),
                "evm_delta_rms_pct": None if best_window_symbols is None else float("nan"),
                "evm_delta_db": None if best_window_symbols is None else float("nan"),
                "best_window_start": None,
                "cycle_slips": 0,
            }

        rx_s_norm = normalize_rx_to_tx(
            rx_s[:n_sym], tx_s[:n_sym], skip_initial_symbols=start_idx
        )
        b_ref = demodulate_16qam_differential(tx_s[start_idx:n_sym])
        b_rx = demodulate_16qam_differential(rx_s_norm[start_idx:n_sym])
        n_bits = min(len(b_ref), len(b_rx))
        best_ber = float(np.mean(b_ref[:n_bits] != b_rx[:n_bits])) if n_bits > 0 else 1.0

        tx_eval = tx_s[start_idx:n_sym]
        rx_eval = rx_s_norm[start_idx:n_sym]
        rot_seq, dom_rot, num_slips = resolve_cycle_slip_rotations(tx_eval, rx_eval)
        rx_aligned = np.asarray(rx_s_norm[:n_sym], dtype=np.complex128).copy()
        rx_aligned[start_idx:n_sym] *= rot_seq

        evm_res = compute_evm(
            rx_aligned,
            tx_s[:n_sym],
            skip_initial_symbols=start_idx,
            best_window_symbols=best_window_symbols,
        )
        return {
            "ber": best_ber,
            "detected_delay": int(delay),
            "phase_rotation": complex(dom_rot),
            "evm_rms_pct": evm_res["evm_rms_pct"],
            "evm_db": evm_res["evm_db"],
            "evm_peak_pct": evm_res["evm_peak_pct"],
            "evm_best_rms_pct": evm_res.get("evm_best_rms_pct"),
            "evm_best_db": evm_res.get("evm_best_db"),
            "evm_delta_rms_pct": evm_res.get("evm_delta_rms_pct"),
            "evm_delta_db": evm_res.get("evm_delta_db"),
            "best_window_start": evm_res.get("best_window_start"),
            "cycle_slips": int(num_slips),
        }

    if periodic_tx:
        tx_s, rx_s, delay = sync_signals_periodic(
            tx_ref, rx_signal, start_index=max(0, int(skip_initial_symbols))
        )
    else:
        tx_s, rx_s, delay = sync_signals_complex(tx_ref, rx_signal)
    if len(tx_s) == 0 or len(rx_s) == 0:
        return {
            "ber": 1.0,
            "detected_delay": 0,
            "phase_rotation": complex(1),
            "evm_rms_pct": float("nan"),
            "evm_db": float("nan"),
            "evm_peak_pct": float("nan"),
            "evm_best_rms_pct": None if best_window_symbols is None else float("nan"),
            "evm_best_db": None if best_window_symbols is None else float("nan"),
            "evm_delta_rms_pct": None if best_window_symbols is None else float("nan"),
            "evm_delta_db": None if best_window_symbols is None else float("nan"),
            "best_window_start": None,
        }

    # Normalize RX RMS amplitude before slicing because 16-QAM inner/outer thresholds depend on scale
    rx_s_norm = normalize_rx_to_tx(rx_s, tx_s, skip_initial_symbols=skip_initial_symbols)
    b_ref = demodulate_16qam(tx_s)
    n_ref = len(b_ref)
    bit_skip = 4 * max(0, int(skip_initial_symbols))

    for rot in rotations:
        rx_rotated = rx_s_norm * rot
        b_rx = demodulate_16qam(rx_rotated)

        n = min(n_ref, len(b_rx))
        if n <= bit_skip:
            continue

        ber = float(np.mean(b_ref[bit_skip:n] != b_rx[bit_skip:n]))
        if ber < best_ber:
            best_ber = ber
            best_delay = delay
            best_rotation = rot
            best_tx_s = tx_s
            best_rx_s = rx_rotated

    if best_tx_s is not None and best_rx_s is not None and len(best_tx_s) > 0 and len(best_rx_s) > 0:
        n_sym = min(len(best_tx_s), len(best_rx_s))
        evm_res = compute_evm(
            best_rx_s[:n_sym],
            best_tx_s[:n_sym],
            skip_initial_symbols=skip_initial_symbols,
            best_window_symbols=best_window_symbols,
        )
    else:
        evm_res = {
            "evm_rms_pct": float("nan"),
            "evm_db": float("nan"),
            "evm_peak_pct": float("nan"),
            "evm_best_rms_pct": None if best_window_symbols is None else float("nan"),
            "evm_best_db": None if best_window_symbols is None else float("nan"),
            "evm_delta_rms_pct": None if best_window_symbols is None else float("nan"),
            "evm_delta_db": None if best_window_symbols is None else float("nan"),
            "best_window_start": None,
        }

    return {
        "ber": best_ber,
        "detected_delay": int(best_delay),
        "phase_rotation": complex(best_rotation),
        "evm_rms_pct": evm_res["evm_rms_pct"],
        "evm_db": evm_res["evm_db"],
        "evm_peak_pct": evm_res["evm_peak_pct"],
        "evm_best_rms_pct": evm_res.get("evm_best_rms_pct"),
        "evm_best_db": evm_res.get("evm_best_db"),
        "evm_delta_rms_pct": evm_res.get("evm_delta_rms_pct"),
        "evm_delta_db": evm_res.get("evm_delta_db"),
        "best_window_start": evm_res.get("best_window_start"),
    }
