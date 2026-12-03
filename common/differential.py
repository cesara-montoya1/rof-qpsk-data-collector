"""Shared Gray-coded differential encoding/decoding and cycle-slip-immune sync utilities."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

# Gray-coded 2-bit quadrant step mapping (CCW quadrant indexing):
#   00 -> 0 (0 deg)
#   01 -> 1 (+90 deg)
#   11 -> 2 (+180 deg)
#   10 -> 3 (+270 deg)
GRAY_PAIR_TO_QUAD = np.array([0, 1, 3, 2], dtype=np.int64)
QUAD_TO_GRAY_BITS = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=int)

QUAD_ROTATIONS = np.array([1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j], dtype=np.complex128)
QUAD_DEROTATIONS = np.array([1.0 + 0.0j, -1.0j, -1.0 + 0.0j, 1.0j], dtype=np.complex128)


def slice_quadrant(signal: np.ndarray) -> np.ndarray:
    """Map complex samples to CCW quadrant indices in {0, 1, 2, 3}.

    Quadrant convention:
    - 0 (Q1): Re >= 0, Im >= 0
    - 1 (Q2): Re <  0, Im >= 0
    - 2 (Q3): Re <  0, Im <  0
    - 3 (Q4): Re >= 0, Im <  0
    """
    sig = np.asarray(signal)
    if len(sig) == 0:
        return np.array([], dtype=np.int64)
    re_neg = sig.real < 0.0
    im_neg = sig.imag < 0.0
    return np.where(im_neg, np.where(re_neg, 2, 3), np.where(re_neg, 1, 0)).astype(np.int64)


def periodic_closure_repeats(dq: np.ndarray) -> int:
    """Return minimal tiling factor P in {1, 2, 4} so cumulative phase wraps cleanly mod 4."""
    if len(dq) == 0:
        return 1
    total_shift = int(np.sum(dq) % 4)
    return 4 // math.gcd(total_shift, 4)


def sync_signals_differential(
    tx_ref: np.ndarray,
    rx_signal: np.ndarray,
    periodic_tx: bool = False,
    start_index: int = 0,
    eps: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Synchronize TX and RX in the 1-step differential domain (immune to 90-deg cycle slips).

    Args:
        tx_ref: 1D complex array of transmitted reference symbols.
        rx_signal: 1D complex array of received symbols.
        periodic_tx: If True, treat ``tx_ref`` as a continuously repeating periodic buffer.
        start_index: Leading RX symbol offset to ignore during periodic phase estimation.
        eps: Numerical stability epsilon for normalization.

    Returns:
        Tuple ``(tx_sync, rx_sync, offset)`` where ``offset`` is ``start_phase`` when
        ``periodic_tx=True`` and integer lag ``delay`` when ``periodic_tx=False``.
    """
    tx_arr = np.asarray(tx_ref, dtype=np.complex128)
    rx_arr = np.asarray(rx_signal, dtype=np.complex128)
    n_tx, n_rx = len(tx_arr), len(rx_arr)
    if n_tx < 2 or n_rx < 2:
        return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128), 0

    d_rx = rx_arr[1:] * np.conj(rx_arr[:-1])

    if periodic_tx:
        d_tx = tx_arr * np.conj(np.roll(tx_arr, 1))
        d_tx_base = d_tx
        for p in (4, 2):
            if n_tx % p == 0:
                base_len = n_tx // p
                if base_len > 0 and np.allclose(
                    d_tx.reshape(p, base_len), d_tx[:base_len], rtol=0.0, atol=1e-9
                ):
                    d_tx_base = d_tx[:base_len]
                    break

        n_tx_d = len(d_tx_base)
        s = max(0, int(start_index))
        if s >= len(d_rx):
            s = 0
        d_rx_active = d_rx[s:]
        n_active = len(d_rx_active)

        tx_norm = (d_tx_base - np.mean(d_tx_base)) / (np.std(d_tx_base) + eps)
        if n_active >= n_tx_d:
            rx_seg = d_rx_active[:n_tx_d]
            rx_norm = (rx_seg - np.mean(rx_seg)) / (np.std(rx_seg) + eps)
            corr = np.fft.ifft(np.fft.fft(tx_norm) * np.conj(np.fft.fft(rx_norm)))
            phase_at_s = int(np.argmax(np.abs(corr)))
        else:
            rx_norm = (d_rx_active - np.mean(d_rx_active)) / (np.std(d_rx_active) + eps)
            tx_double = np.concatenate([tx_norm, tx_norm])
            fft_len = 1 << (len(tx_double) + n_active - 1).bit_length()
            corr_fft = np.fft.ifft(
                np.fft.fft(tx_double, fft_len) * np.conj(np.fft.fft(rx_norm, fft_len))
            )
            phase_at_s = int(np.argmax(np.abs(corr_fft[:n_tx_d])))

        start_phase_d = int((phase_at_s - s) % n_tx_d)
        start_phase_0 = int((start_phase_d - 1) % n_tx)
        indices = (np.arange(n_rx, dtype=np.int64) + start_phase_0) % n_tx
        return tx_arr[indices], rx_arr, start_phase_0

    d_tx = tx_arr[1:] * np.conj(tx_arr[:-1])
    n_tx_d, n_rx_d = len(d_tx), len(d_rx)
    tx_norm = (d_tx - np.mean(d_tx)) / (np.std(d_tx) + eps)
    rx_norm = (d_rx - np.mean(d_rx)) / (np.std(d_rx) + eps)

    conv_len = n_rx_d + n_tx_d - 1
    fft_len = 1 << conv_len.bit_length()
    corr_fft = np.fft.ifft(
        np.fft.fft(rx_norm, fft_len) * np.conj(np.fft.fft(tx_norm, fft_len))
    )
    corr_full = np.concatenate([corr_fft[fft_len - (n_tx_d - 1) :], corr_fft[:n_rx_d]])
    lags = np.arange(-n_tx_d + 1, n_rx_d)
    delay = int(lags[np.argmax(np.abs(corr_full))])

    if delay < 0:
        rx_sync = rx_arr[0 : n_tx + delay]
        tx_sync = tx_arr[-delay : -delay + len(rx_sync)]
    else:
        rx_sync = rx_arr[delay : delay + n_tx]
        tx_sync = tx_arr[: len(rx_sync)]

    return tx_sync, rx_sync, delay


def resolve_cycle_slip_rotations(
    tx_s: np.ndarray,
    rx_s: np.ndarray,
    window: int = 65,
) -> Tuple[np.ndarray, complex, int]:
    """Estimate piecewise-constant 90-degree phase rotations to track cycle slips.

    Uses a centered moving average of ``tx_s * conj(rx_s)`` snapped to
    ``{1, 1j, -1, -1j}`` so persistent cycle slips are tracked while isolated
    symbol errors are not masked.

    Returns:
        Tuple ``(rot_seq, dominant_rotation, num_slips)``.
    """
    n = min(len(tx_s), len(rx_s))
    if n == 0:
        return np.array([], dtype=np.complex128), complex(1), 0

    p = np.asarray(tx_s[:n], dtype=np.complex128) * np.conj(
        np.asarray(rx_s[:n], dtype=np.complex128)
    )
    w = max(1, min(int(window), n))
    if w > 1 and w % 2 == 0:
        w -= 1

    if w == 1:
        smoothed = p
    else:
        half = w // 2
        padded = np.pad(p, (half, half), mode="edge")
        csum = np.concatenate(([0.0 + 0.0j], np.cumsum(padded)))
        smoothed = csum[w : w + n] - csum[:n]

    re = smoothed.real
    im = smoothed.imag
    use_re = np.abs(re) >= np.abs(im)
    rot_seq = np.where(
        use_re,
        np.where(re >= 0.0, 1.0 + 0.0j, -1.0 + 0.0j),
        np.where(im >= 0.0, 0.0 + 1.0j, 0.0 - 1.0j),
    ).astype(np.complex128)

    candidates = (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)
    dominant_rotation = max(candidates, key=lambda c: int(np.sum(rot_seq == c)))
    num_slips = int(np.sum(rot_seq[1:] != rot_seq[:-1])) if n > 1 else 0
    return rot_seq, complex(dominant_rotation), num_slips
