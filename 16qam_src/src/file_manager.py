"""Output file naming and collision avoidance for 16-QAM RoF captures."""

from common.acquisition.naming import build_legacy_filepath, move_capture_file


def get_unique_filepath(out_dir, params, avg_snr):
    """
    Generates a unique filename including OSNR, Frequency, and Mbps for 16-QAM (4 bits/sym).
    Mbps is calculated from max_sample_rate, samp_rate_div, and samp_sym.
    Collisions are resolved with deterministic _repNNN suffixes without mutating SNR.
    """
    return build_legacy_filepath(out_dir, params, avg_snr, bits_per_symbol=4)


def move_output_file(src, dest):
    """Moves capture file from temporary path to final destination."""
    return move_capture_file(src, dest)
