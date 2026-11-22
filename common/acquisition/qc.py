"""Fast in-RAM burst quality-control metrics and pass/fail evaluation."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Tuple

import numpy as np


def compute_burst_qc(
    samples: np.ndarray,
    clipping_threshold: float = 0.98,
) -> Dict[str, Any]:
    """Compute in-RAM integrity and RF quality-control metrics for a complex burst.

    Args:
        samples: Complex baseband samples (converted to contiguous ``np.complex64``).
        clipping_threshold: Absolute I/Q rail threshold at or above which a sample
            is counted as clipped.

    Returns:
        Dictionary containing sample counts, SHA-256 digest, RMS levels, DC offsets,
        peak magnitude, clipping fraction, and finiteness flag.
    """
    if not (math.isfinite(clipping_threshold) and clipping_threshold > 0.0):
        raise ValueError(
            f"clipping_threshold must be finite and > 0, got {clipping_threshold!r}"
        )

    arr = np.ascontiguousarray(samples, dtype=np.complex64)
    num_samples = int(arr.size)
    size_bytes = int(arr.nbytes)
    burst_sha256 = hashlib.sha256(arr.tobytes()).hexdigest()

    if num_samples == 0:
        return {
            "num_samples": 0,
            "size_bytes": 0,
            "burst_sha256": burst_sha256,
            "rms_linear": 0.0,
            "rms_dbfs": float("-inf"),
            "dc_offset_i": 0.0,
            "dc_offset_q": 0.0,
            "peak_abs": 0.0,
            "clipping_fraction": 0.0,
            "is_finite": True,
        }

    re = arr.real.astype(np.float64)
    im = arr.imag.astype(np.float64)
    is_finite = bool(np.all(np.isfinite(re) & np.isfinite(im)))

    dc_offset_i = float(np.mean(re))
    dc_offset_q = float(np.mean(im))
    rms_linear = float(np.sqrt(np.mean(re * re + im * im)))
    rms_dbfs = float(20.0 * math.log10(max(rms_linear, 1e-12)))
    peak_abs = float(np.max(np.hypot(re, im)))
    clipped = (np.abs(re) >= clipping_threshold) | (np.abs(im) >= clipping_threshold)
    clipping_fraction = float(np.mean(clipped))

    return {
        "num_samples": num_samples,
        "size_bytes": size_bytes,
        "burst_sha256": burst_sha256,
        "rms_linear": rms_linear,
        "rms_dbfs": rms_dbfs,
        "dc_offset_i": dc_offset_i,
        "dc_offset_q": dc_offset_q,
        "peak_abs": peak_abs,
        "clipping_fraction": clipping_fraction,
        "is_finite": is_finite,
    }


def evaluate_qc_thresholds(
    qc: Dict[str, Any],
    uhd_overflows_burst: int,
    lo_locked: bool,
    max_burst_overflows: int = 0,
    max_clipping_ratio: float = 0.01,
    min_rms_dbfs: float = -70.0,
) -> Tuple[bool, List[str]]:
    """Evaluate hardware and signal QC metrics against acceptance thresholds.

    Returns:
        Tuple of ``(passed, reasons)`` where ``reasons`` lists all failed checks.
    """
    reasons: List[str] = []

    if not lo_locked:
        reasons.append("LO unlocked")

    if uhd_overflows_burst > max_burst_overflows:
        reasons.append(
            f"UHD overflows in burst ({uhd_overflows_burst} > {max_burst_overflows})"
        )

    if not qc.get("is_finite", True):
        reasons.append("Non-finite samples detected (NaN/Inf)")

    if qc.get("num_samples", 0) <= 0:
        reasons.append("Empty burst (num_samples <= 0)")

    clipping_fraction = float(qc.get("clipping_fraction", 0.0))
    if not (clipping_fraction <= max_clipping_ratio):
        reasons.append(
            f"Clipping ratio {clipping_fraction:.4f} > {max_clipping_ratio:.4f}"
        )

    rms_dbfs = float(qc.get("rms_dbfs", float("-inf")))
    if not (rms_dbfs >= min_rms_dbfs):
        reasons.append(f"RMS level {rms_dbfs:.2f} dBFS < {min_rms_dbfs:.2f} dBFS")

    return (len(reasons) == 0, reasons)
