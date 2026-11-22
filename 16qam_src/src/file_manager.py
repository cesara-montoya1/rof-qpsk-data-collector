"""Output file naming and collision avoidance for 16-QAM RoF captures."""

import logging
import os
import shutil

from common.acquisition.naming import format_p_float

logger = logging.getLogger(__name__)


def get_unique_filepath(out_dir, params, avg_snr):
    """
    Generates a unique filename including OSNR, Frequency, and Mbps for 16-QAM (4 bits/sym).
    Mbps is calculated from max_sample_rate, samp_rate_div, and samp_sym.
    Collisions are resolved with deterministic _repNNN suffixes without mutating SNR.
    """
    os.makedirs(out_dir, exist_ok=True)

    power_p = format_p_float(params["power"])
    dist_p = format_p_float(params["dist"])
    osnr_p = format_p_float(params["osnr"], fixed_decimals=2)
    freq_mhz = format_p_float(params["freq"] / 1e6)

    # Mbps Calculation: (max_samp_rate / div / samp_sym) * 4 bits/symbol
    max_samp_rate = params.get("max_sample_rate", 15e6) / 1e6
    mbps_val = (max_samp_rate / (params["samp_rate_div"] * params["samp_sym"])) * 4
    mbps_p = format_p_float(mbps_val, fixed_decimals=2)
    snr_p = format_p_float(avg_snr, fixed_decimals=2)

    stem = (
        f"rof_{power_p}dBm_{dist_p}km_"
        f"osnr{osnr_p}dB_{freq_mhz}mhz_{mbps_p}mbps_snr{snr_p}dB"
    )
    base_path = os.path.join(out_dir, f"{stem}.complex64")
    if not os.path.exists(base_path):
        return base_path

    logger.warning(
        f"File exists: {stem}.complex64. Resolving collision with _repNNN suffix..."
    )
    rep = 2
    while True:
        candidate = os.path.join(out_dir, f"{stem}_rep{rep:03d}.complex64")
        if not os.path.exists(candidate):
            return candidate
        rep += 1


def move_output_file(src, dest):
    """Moves capture file from temporary path to final destination."""
    if os.path.exists(src):
        shutil.move(src, dest)
        logger.info(f"File successfully moved to: {dest}")
        return True
    logger.error(f"Source file not found: {src}")
    return False
