import numpy as np
import pytest
from pathlib import Path
import sys

# Ensure optnet_ml directory is in sys.path
optnet_ml_dir = Path(__file__).resolve().parent.parent
if str(optnet_ml_dir) not in sys.path:
    sys.path.insert(0, str(optnet_ml_dir))

from qpsk_src.metadata import extract_value, parse_filename_metadata


def test_parse_filename_metadata_example():
    filename = "rof_dfb_0dBm_20km_osnr32p50dB_900mhz_1p88mbps_snr11p40dB.complex64"
    metadata = parse_filename_metadata(filename)

    assert metadata["launch_power_dbm"] == pytest.approx(0.0)
    assert metadata["distance_km"] == pytest.approx(20.0)
    assert metadata["osnr_db"] == pytest.approx(32.50)
    assert metadata["snr_db"] == pytest.approx(11.40)
    assert metadata["freq_mhz"] == pytest.approx(900.0)
    assert metadata["bitrate_mbps"] == pytest.approx(1.88)


def test_parse_filename_metadata_variations():
    filename_with_path = "/path/to/data/rof_0dBm_0km_osnr32p82dB_650mhz_2mbps_snr3p38dB.complex64"
    metadata = parse_filename_metadata(filename_with_path)

    assert metadata["launch_power_dbm"] == pytest.approx(0.0)
    assert metadata["distance_km"] == pytest.approx(0.0)
    assert metadata["osnr_db"] == pytest.approx(32.82)
    assert metadata["snr_db"] == pytest.approx(3.38)
    assert metadata["freq_mhz"] == pytest.approx(650.0)
    assert metadata["bitrate_mbps"] == pytest.approx(2.0)

    filename_negative_pwr = "rof_dfb_-5dBm_0p5km_osnr15p0dB_1200mhz_10mbps_snr8p5dB.complex64"
    metadata_neg = parse_filename_metadata(filename_negative_pwr)
    assert metadata_neg["launch_power_dbm"] == pytest.approx(-5.0)
    assert metadata_neg["distance_km"] == pytest.approx(0.5)


def test_extract_value_custom_and_errors():
    assert extract_value(r"(\d+)km", "20km", int) == 20
    assert extract_value(r"(\d+(?:p\d+)?)km", "0p5km", float) == pytest.approx(0.5)

    with pytest.raises(ValueError, match="Pattern '.*' not found"):
        extract_value(r"(\d+)GHz", "900MHz")


def test_parse_filename_metadata_fallback():
    """Missing fields should produce NaN when fallback is enabled instead of raising ValueError."""
    filename_missing_osnr = "rof_0dBm_0km_650mhz_2mbps_snr3p38dB.complex64"
    meta = parse_filename_metadata(filename_missing_osnr, fallback_on_missing=True)
    assert meta["launch_power_dbm"] == pytest.approx(0.0)
    assert meta["distance_km"] == pytest.approx(0.0)
    assert meta["osnr_db"] is None or np.isnan(meta["osnr_db"])
    assert meta["snr_db"] == pytest.approx(3.38)


def test_parse_filename_metadata_negative_snr_and_otnr():
    """Verify negative SNR/OSNR values and OTNR alias are parsed without colliding with SNR."""
    fn_neg_snr = "rof_0dBm_20km_osnr18p50dB_650mhz_61p44mbps_snr-2p35dB.complex64"
    meta_neg_snr = parse_filename_metadata(fn_neg_snr)
    assert meta_neg_snr["osnr_db"] == pytest.approx(18.50)
    assert meta_neg_snr["snr_db"] == pytest.approx(-2.35)

    fn_otnr_neg = "rof_-3dBm_50km_otnr-1p75dB_900mhz_15mbps_snr-0.50dB.complex64"
    meta_otnr = parse_filename_metadata(fn_otnr_neg)
    assert meta_otnr["launch_power_dbm"] == pytest.approx(-3.0)
    assert meta_otnr["distance_km"] == pytest.approx(50.0)
    assert meta_otnr["osnr_db"] == pytest.approx(-1.75)
    assert meta_otnr["snr_db"] == pytest.approx(-0.50)
    assert meta_otnr["freq_mhz"] == pytest.approx(900.0)
    assert meta_otnr["bitrate_mbps"] == pytest.approx(15.0)

    fn_otnr_upper = "rof_0dBm_10km_OTNR24.25dB_650mhz_61p44mbps_snr-4dB.complex64"
    meta_upper = parse_filename_metadata(fn_otnr_upper)
    assert meta_upper["osnr_db"] == pytest.approx(24.25)
    assert meta_upper["snr_db"] == pytest.approx(-4.0)

    fn_only_otnr = "rof_0dBm_10km_otnr20p0dB_650mhz_15mbps.complex64"
    meta_only_otnr = parse_filename_metadata(fn_only_otnr, fallback_on_missing=True)
    assert meta_only_otnr["osnr_db"] == pytest.approx(20.0)
    assert np.isnan(meta_only_otnr["snr_db"])

    fn_tsnr_guard = "rof_0dBm_10km_osnr20p0dB_650mhz_15mbps_tsnr5p0dB.complex64"
    meta_tsnr_guard = parse_filename_metadata(fn_tsnr_guard, fallback_on_missing=True)
    assert meta_tsnr_guard["osnr_db"] == pytest.approx(20.0)
    assert np.isnan(meta_tsnr_guard["snr_db"])

