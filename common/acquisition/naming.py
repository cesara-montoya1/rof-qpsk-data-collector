"""Collision-free acquisition file naming without mutating physical parameters."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

_VALID_OPTICAL_NOISE_METRICS = ("osnr", "otnr")


def format_p_float(
    value: float,
    max_decimals: int = 2,
    fixed_decimals: Optional[int] = None,
) -> str:
    """Format a finite float using 'p' as the decimal separator.

    Compatible with ``common.metadata.parse_filename_metadata``.

    Args:
        value: Finite numeric value to format.
        max_decimals: Maximum decimal places when ``fixed_decimals`` is None.
        fixed_decimals: If provided, always emit exactly this many decimal places.

    Returns:
        Formatted string with ``'p'`` in place of ``'.'``.
    """
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Expected a finite float, got {value!r}")

    if fixed_decimals is not None:
        if fixed_decimals < 0:
            raise ValueError(f"fixed_decimals must be >= 0, got {fixed_decimals}")
        val = round(val, fixed_decimals)
        if val == 0.0:
            val = 0.0
        return f"{val:.{fixed_decimals}f}".replace(".", "p")

    if max_decimals < 0:
        raise ValueError(f"max_decimals must be >= 0, got {max_decimals}")

    rounded = round(val, max_decimals)
    if rounded == 0.0:
        return "0"
    if rounded == int(rounded):
        return str(int(rounded))

    text = f"{rounded:.{max_decimals}f}".rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text.replace(".", "p")


def _format_capture_prefix(
    power_dbm: float,
    distance_km: float,
    optical_noise_db: float,
    freq_hz: float,
    max_sample_rate_hz: float,
    samp_rate_div: int,
    samp_sym: int,
    bits_per_symbol: int,
    snr_db: Optional[float] = None,
    optical_noise_metric: str = "osnr",
) -> str:
    """Validate physical capture parameters and build the canonical filename prefix."""
    metric_tag = optical_noise_metric.strip().lower()
    if metric_tag not in _VALID_OPTICAL_NOISE_METRICS:
        raise ValueError(
            f"optical_noise_metric must be one of {_VALID_OPTICAL_NOISE_METRICS}, "
            f"got {optical_noise_metric!r}"
        )

    if not (math.isfinite(max_sample_rate_hz) and max_sample_rate_hz > 0):
        raise ValueError(
            f"max_sample_rate_hz must be finite and > 0, got {max_sample_rate_hz}"
        )
    if samp_rate_div <= 0:
        raise ValueError(f"samp_rate_div must be > 0, got {samp_rate_div}")
    if samp_sym <= 0:
        raise ValueError(f"samp_sym must be > 0, got {samp_sym}")
    if bits_per_symbol <= 0:
        raise ValueError(f"bits_per_symbol must be > 0, got {bits_per_symbol}")

    mbps = (max_sample_rate_hz / 1e6) / (samp_rate_div * samp_sym) * bits_per_symbol

    pwr_p = format_p_float(power_dbm)
    dist_p = format_p_float(distance_km)
    opt_p = format_p_float(optical_noise_db, fixed_decimals=2)
    freq_p = format_p_float(freq_hz / 1e6)
    mbps_p = format_p_float(mbps, fixed_decimals=2)

    prefix = (
        f"rof_{pwr_p}dBm_{dist_p}km_"
        f"{metric_tag}{opt_p}dB_{freq_p}mhz_{mbps_p}mbps"
    )
    if snr_db is not None:
        snr_p = format_p_float(snr_db, fixed_decimals=2)
        prefix = f"{prefix}_snr{snr_p}dB"
    return prefix


def build_capture_filepath(
    out_dir: Path | str,
    power_dbm: float,
    distance_km: float,
    optical_noise_db: float,
    freq_hz: float,
    max_sample_rate_hz: float,
    samp_rate_div: int,
    samp_sym: int,
    bits_per_symbol: int,
    snr_db: Optional[float] = None,
    optical_noise_metric: str = "osnr",
    timestamp_utc: Optional[datetime] = None,
    extension: str = ".complex64",
) -> Path:
    """Build a collision-free capture filepath with monotonic repetition index.

    Never mutates physical SNR, OSNR/OTNR, power, or distance values to avoid
    collisions. Existing captures sharing the same physical prefix increment a
    deterministic ``_repNNN`` index.
    """
    prefix = _format_capture_prefix(
        power_dbm=power_dbm,
        distance_km=distance_km,
        optical_noise_db=optical_noise_db,
        freq_hz=freq_hz,
        max_sample_rate_hz=max_sample_rate_hz,
        samp_rate_div=samp_rate_div,
        samp_sym=samp_sym,
        bits_per_symbol=bits_per_symbol,
        snr_db=snr_db,
        optical_noise_metric=optical_noise_metric,
    )

    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    rep_pattern = re.compile(rf"^{re.escape(prefix)}_rep(\d+)(?:_|\.)")
    max_rep = 0
    for entry in dest_dir.iterdir():
        match = rep_pattern.match(entry.name)
        if match:
            max_rep = max(max_rep, int(match.group(1)))

    if timestamp_utc is None:
        ts_dt = datetime.now(timezone.utc)
    elif timestamp_utc.tzinfo is None:
        ts_dt = timestamp_utc.replace(tzinfo=timezone.utc)
    else:
        ts_dt = timestamp_utc.astimezone(timezone.utc)
    ts = ts_dt.strftime("%Y%m%dT%H%M%SZ")

    if extension and not extension.startswith("."):
        extension = f".{extension}"

    rep = max_rep + 1
    while True:
        candidate = dest_dir / f"{prefix}_rep{rep:03d}_{ts}{extension}"
        if not candidate.exists():
            return candidate
        rep += 1


def build_legacy_filepath(
    out_dir: Path | str,
    params: Mapping[str, Any],
    avg_snr: float,
    bits_per_symbol: int,
) -> str:
    """Generate a legacy-compatible capture filepath without mutating SNR.

    Preserves the exact base filename ``<stem>.complex64`` when no collision
    exists, and appends deterministic ``_rep002``, ``_rep003``, ... suffixes
    on collision.
    """
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    stem = _format_capture_prefix(
        power_dbm=params["power"],
        distance_km=params["dist"],
        optical_noise_db=params["osnr"],
        freq_hz=params["freq"],
        max_sample_rate_hz=params.get("max_sample_rate", 15e6),
        samp_rate_div=params["samp_rate_div"],
        samp_sym=params["samp_sym"],
        bits_per_symbol=bits_per_symbol,
        snr_db=avg_snr,
        optical_noise_metric="osnr",
    )

    base_path = dest_dir / f"{stem}.complex64"
    if not base_path.exists():
        return str(base_path)

    logger.warning(
        f"File exists: {stem}.complex64. Resolving collision with _repNNN suffix..."
    )
    rep = 2
    while True:
        candidate = dest_dir / f"{stem}_rep{rep:03d}.complex64"
        if not candidate.exists():
            return str(candidate)
        rep += 1


def move_capture_file(src: Path | str, dest: Path | str) -> bool:
    """Move a capture file from temporary path to final destination."""
    if os.path.exists(src):
        shutil.move(str(src), str(dest))
        logger.info(f"File successfully moved to: {dest}")
        return True
    logger.error(f"Source file not found: {src}")
    return False
