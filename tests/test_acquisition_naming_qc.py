"""Unit tests for collision-free acquisition naming, burst QC, and legacy file_manager fixes."""

from __future__ import annotations

import hashlib
import importlib
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from common.acquisition import (
    build_capture_filepath,
    compute_burst_qc,
    evaluate_qc_thresholds,
    format_p_float,
)
from common.metadata import parse_filename_metadata

qpsk_file_manager = importlib.import_module("qpsk_src.src.file_manager")
qam16_file_manager = importlib.import_module("16qam_src.src.file_manager")


def test_format_p_float_variants_and_validation() -> None:
    """Verify 'p'-decimal formatting for integers, -0.0, decimals, and fixed precision."""
    assert format_p_float(0) == "0"
    assert format_p_float(20.0) == "20"
    assert format_p_float(-3) == "-3"
    assert format_p_float(-0.0) == "0"
    assert format_p_float(-0.001, max_decimals=2) == "0"
    assert format_p_float(0.5) == "0p5"
    assert format_p_float(-2.5) == "-2p5"
    assert format_p_float(-0.25) == "-0p25"
    assert format_p_float(61.40) == "61p4"
    assert format_p_float(61.44) == "61p44"

    assert format_p_float(20.0, fixed_decimals=2) == "20p00"
    assert format_p_float(28.5, fixed_decimals=2) == "28p50"
    assert format_p_float(-0.0, fixed_decimals=2) == "0p00"
    assert format_p_float(-0.001, fixed_decimals=2) == "0p00"
    assert format_p_float(20.0, fixed_decimals=0) == "20"

    with pytest.raises(ValueError):
        format_p_float(float("nan"))
    with pytest.raises(ValueError):
        format_p_float(float("inf"))
    with pytest.raises(ValueError):
        format_p_float(1.0, max_decimals=-1)
    with pytest.raises(ValueError):
        format_p_float(1.0, fixed_decimals=-1)


def test_build_capture_filepath_metadata_roundtrip_osnr_and_otnr(tmp_path: Path) -> None:
    """Verify OSNR/OTNR and raw/SNR-probe filenames round-trip through parse_filename_metadata."""
    ts = datetime(2026, 11, 22, 1, 28, 55, tzinfo=timezone.utc)

    # OSNR with SNR probe
    osnr_path = build_capture_filepath(
        out_dir=tmp_path / "osnr",
        power_dbm=-2.5,
        distance_km=0.5,
        optical_noise_db=28.5,
        freq_hz=650e6,
        max_sample_rate_hz=61.44e6,
        samp_rate_div=1,
        samp_sym=4,
        bits_per_symbol=4,
        snr_db=22.10,
        optical_noise_metric="osnr",
        timestamp_utc=ts,
    )
    assert osnr_path.name == (
        "rof_-2p5dBm_0p5km_osnr28p50dB_650mhz_61p44mbps_snr22p10dB"
        "_rep001_20261122T012855Z.complex64"
    )
    meta_osnr = parse_filename_metadata(osnr_path)
    assert meta_osnr["launch_power_dbm"] == pytest.approx(-2.5)
    assert meta_osnr["distance_km"] == pytest.approx(0.5)
    assert meta_osnr["osnr_db"] == pytest.approx(28.5)
    assert meta_osnr["snr_db"] == pytest.approx(22.1)
    assert meta_osnr["freq_mhz"] == pytest.approx(650.0)
    assert meta_osnr["bitrate_mbps"] == pytest.approx(61.44)

    # OTNR raw capture (no SNR tag)
    otnr_path = build_capture_filepath(
        out_dir=tmp_path / "otnr",
        power_dbm=0,
        distance_km=25,
        optical_noise_db=19.25,
        freq_hz=2400e6,
        max_sample_rate_hz=15e6,
        samp_rate_div=2,
        samp_sym=8,
        bits_per_symbol=2,
        snr_db=None,
        optical_noise_metric=" OTNR ",
        timestamp_utc=ts,
    )
    assert "_snr" not in otnr_path.name
    assert "_otnr19p25dB_" in otnr_path.name
    meta_otnr = parse_filename_metadata(otnr_path, fallback_on_missing=True)
    assert meta_otnr["launch_power_dbm"] == pytest.approx(0.0)
    assert meta_otnr["distance_km"] == pytest.approx(25.0)
    assert meta_otnr["osnr_db"] == pytest.approx(19.25)
    assert math.isnan(meta_otnr["snr_db"])
    assert meta_otnr["freq_mhz"] == pytest.approx(2400.0)
    assert meta_otnr["bitrate_mbps"] == pytest.approx(1.875, abs=0.01)


def test_build_capture_filepath_validation(tmp_path: Path) -> None:
    """Verify invalid optical metric or sampling parameters raise ValueError."""
    kwargs = dict(
        out_dir=tmp_path,
        power_dbm=0.0,
        distance_km=20.0,
        optical_noise_db=25.0,
        freq_hz=650e6,
        max_sample_rate_hz=15e6,
        samp_rate_div=1,
        samp_sym=8,
        bits_per_symbol=2,
    )
    with pytest.raises(ValueError):
        build_capture_filepath(**kwargs, optical_noise_metric="ebn0")
    with pytest.raises(ValueError):
        build_capture_filepath(**{**kwargs, "max_sample_rate_hz": 0.0})
    with pytest.raises(ValueError):
        build_capture_filepath(**{**kwargs, "max_sample_rate_hz": float("nan")})
    with pytest.raises(ValueError):
        build_capture_filepath(**{**kwargs, "max_sample_rate_hz": float("inf")})
    with pytest.raises(ValueError):
        build_capture_filepath(**{**kwargs, "samp_rate_div": 0})
    with pytest.raises(ValueError):
        build_capture_filepath(**{**kwargs, "samp_sym": -1})
    with pytest.raises(ValueError):
        build_capture_filepath(**{**kwargs, "bits_per_symbol": 0})


def test_build_capture_filepath_20_identical_captures_never_mutate_snr(tmp_path: Path) -> None:
    """Verify 20 identical captures produce 20 distinct paths without mutating SNR."""
    ts = datetime(2026, 11, 22, 1, 28, 55, tzinfo=timezone.utc)
    paths: list[Path] = []

    for i in range(1, 21):
        p = build_capture_filepath(
            out_dir=tmp_path,
            power_dbm=0.0,
            distance_km=20.0,
            optical_noise_db=25.5,
            freq_hz=650e6,
            max_sample_rate_hz=15e6,
            samp_rate_div=1,
            samp_sym=16,
            bits_per_symbol=2,
            snr_db=22.40,
            timestamp_utc=ts,
        )
        p.write_bytes(b"iq")
        paths.append(p)
        assert f"_rep{i:03d}_" in p.name
        meta = parse_filename_metadata(p)
        assert meta["snr_db"] == pytest.approx(22.40)
        assert meta["osnr_db"] == pytest.approx(25.50)

    assert len(set(paths)) == 20


@pytest.mark.parametrize(
    "fm, bits_per_sym, max_sr, expected_mbps",
    [
        (qpsk_file_manager, 2, 15e6, "3p75mbps"),
        (qpsk_file_manager, 2, 61.44e6, "15p36mbps"),
        (qam16_file_manager, 4, 61.44e6, "30p72mbps"),
    ],
)
def test_legacy_file_managers_15_collisions_no_snr_mutation(
    tmp_path: Path,
    fm,
    bits_per_sym: int,
    max_sr: float,
    expected_mbps: str,
) -> None:
    """Verify legacy QPSK and 16-QAM file managers preserve base name, handle >7 collisions, and format floats."""
    params = {
        "osnr": 28.5,
        "dist": 25,
        "power": 0,
        "freq": 650e6,
        "samp_rate_div": 1,
        "samp_sym": 8,
        "max_sample_rate": max_sr,
    }
    avg_snr = 22.10
    generated: list[str] = []

    # First capture preserves exact legacy base filename (no _rep suffix)
    first = fm.get_unique_filepath(str(tmp_path), params, avg_snr)
    assert first is not None
    expected_base = (
        f"rof_0dBm_25km_osnr28p50dB_650mhz_{expected_mbps}_snr22p10dB.complex64"
    )
    assert Path(first).name == expected_base
    Path(first).write_bytes(b"iq")
    generated.append(first)

    # Next 15 collisions produce _rep002.._rep016, never None and never mutating SNR
    for rep in range(2, 17):
        nxt = fm.get_unique_filepath(str(tmp_path), params, avg_snr)
        assert nxt is not None
        assert Path(nxt).name.endswith(f"_snr22p10dB_rep{rep:03d}.complex64")
        meta = parse_filename_metadata(nxt)
        assert meta["snr_db"] == pytest.approx(22.10)
        Path(nxt).write_bytes(b"iq")
        generated.append(nxt)

    assert len(set(generated)) == 16

    # Float power and distance format with 'p', and default max_sample_rate works for QPSK
    float_params = {
        "osnr": 20.0,
        "dist": 0.5,
        "power": -2.5,
        "freq": 650e6,
        "samp_rate_div": 1,
        "samp_sym": 16,
    }
    fp_float = fm.get_unique_filepath(str(tmp_path), float_params, 18.0)
    assert fp_float is not None
    expected_float_mbps = "1p88mbps" if bits_per_sym == 2 else "3p75mbps"
    assert Path(fp_float).name == (
        f"rof_-2p5dBm_0p5km_osnr20p00dB_650mhz_{expected_float_mbps}_snr18p00dB.complex64"
    )

    # move_output_file keeps boolean contract
    src_file = tmp_path / "temp.complex64"
    dest_file = tmp_path / "moved.complex64"
    assert fm.move_output_file(str(src_file), str(dest_file)) is False
    src_file.write_bytes(b"data")
    assert fm.move_output_file(str(src_file), str(dest_file)) is True
    assert dest_file.exists() and not src_file.exists()


def test_compute_burst_qc_and_thresholds() -> None:
    """Verify QC metrics and threshold checks across clean, empty, NaN, and clipped bursts."""
    # Clean burst with known RMS & DC offset
    rng = np.random.default_rng(42)
    clean = (0.1 + 0.05j) + 0.1 * (
        rng.normal(size=1024) + 1j * rng.normal(size=1024)
    )
    clean_c64 = np.ascontiguousarray(clean, dtype=np.complex64)
    qc_clean = compute_burst_qc(clean)
    assert qc_clean["num_samples"] == 1024
    assert qc_clean["size_bytes"] == 1024 * 8
    assert qc_clean["burst_sha256"] == hashlib.sha256(clean_c64.tobytes()).hexdigest()
    assert qc_clean["is_finite"] is True
    assert qc_clean["clipping_fraction"] == 0.0
    assert qc_clean["peak_abs"] < 0.98
    assert qc_clean["rms_dbfs"] > -30.0
    assert qc_clean["dc_offset_i"] == pytest.approx(float(np.mean(clean_c64.real.astype(np.float64))))
    assert qc_clean["dc_offset_q"] == pytest.approx(float(np.mean(clean_c64.imag.astype(np.float64))))

    passed, reasons = evaluate_qc_thresholds(qc_clean, uhd_overflows_burst=0, lo_locked=True)
    assert passed is True
    assert reasons == []

    # Empty burst
    qc_empty = compute_burst_qc(np.array([], dtype=np.complex64))
    assert qc_empty["num_samples"] == 0
    assert qc_empty["size_bytes"] == 0
    assert qc_empty["rms_linear"] == 0.0
    assert qc_empty["rms_dbfs"] == float("-inf")
    assert qc_empty["clipping_fraction"] == 0.0
    assert qc_empty["is_finite"] is True
    passed_empty, reasons_empty = evaluate_qc_thresholds(qc_empty, 0, True)
    assert passed_empty is False
    assert any("Empty burst" in r for r in reasons_empty)

    # Non-finite NaN burst
    nan_burst = np.array([0.1 + 0.1j, complex(float("nan"), 0.0)], dtype=np.complex64)
    qc_nan = compute_burst_qc(nan_burst)
    assert qc_nan["is_finite"] is False
    passed_nan, reasons_nan = evaluate_qc_thresholds(qc_nan, 0, True)
    assert passed_nan is False
    assert any("Non-finite" in r for r in reasons_nan)

    # Clipped burst + overflow + LO unlock
    clipped_burst = np.array([0.99 + 0.0j, 0.2 - 0.98j, 0.1 + 0.1j, 0.1 + 0.1j], dtype=np.complex64)
    qc_clip = compute_burst_qc(clipped_burst, clipping_threshold=0.98)
    assert qc_clip["clipping_fraction"] == pytest.approx(0.5)
    passed_clip, reasons_clip = evaluate_qc_thresholds(
        qc_clip,
        uhd_overflows_burst=3,
        lo_locked=False,
        max_burst_overflows=0,
        max_clipping_ratio=0.01,
    )
    assert passed_clip is False
    assert len(reasons_clip) == 3
    assert any("LO unlocked" in r for r in reasons_clip)
    assert any("overflow" in r.lower() for r in reasons_clip)
    assert any("clipping" in r.lower() for r in reasons_clip)

    # Very low RMS burst fails min_rms_dbfs
    quiet_burst = np.full(64, 1e-5 + 0j, dtype=np.complex64)
    qc_quiet = compute_burst_qc(quiet_burst)
    assert qc_quiet["rms_dbfs"] < -70.0
    passed_quiet, reasons_quiet = evaluate_qc_thresholds(qc_quiet, 0, True, min_rms_dbfs=-70.0)
    assert passed_quiet is False
    assert any("RMS level" in r for r in reasons_quiet)

    # Float64 accumulation prevents float32 squared overflow on large amplitudes
    large_burst = np.array([1e20 + 0j, 1e20 + 0j], dtype=np.complex64)
    qc_large = compute_burst_qc(large_burst)
    assert qc_large["is_finite"] is True
    assert math.isfinite(qc_large["rms_linear"])
    assert qc_large["rms_linear"] == pytest.approx(1e20, rel=1e-5)

    # Inf burst fails finiteness
    inf_burst = np.array([0.1 + 0.1j, complex(float("inf"), 0.0)], dtype=np.complex64)
    qc_inf = compute_burst_qc(inf_burst)
    assert qc_inf["is_finite"] is False
    passed_inf, reasons_inf = evaluate_qc_thresholds(qc_inf, 0, True)
    assert passed_inf is False
    assert any("Non-finite" in r for r in reasons_inf)

    # All-zero burst is finite with floored -240 dBFS RMS and fails min_rms_dbfs
    zero_burst = np.zeros(128, dtype=np.complex64)
    qc_zero = compute_burst_qc(zero_burst)
    assert qc_zero["is_finite"] is True
    assert qc_zero["rms_linear"] == 0.0
    assert qc_zero["rms_dbfs"] == pytest.approx(-240.0)
    assert qc_zero["clipping_fraction"] == 0.0
    passed_zero, reasons_zero = evaluate_qc_thresholds(qc_zero, 0, True, min_rms_dbfs=-70.0)
    assert passed_zero is False
    assert any("RMS level" in r for r in reasons_zero)

    # Invalid clipping_threshold raises ValueError
    with pytest.raises(ValueError):
        compute_burst_qc(clean_c64, clipping_threshold=0.0)
    with pytest.raises(ValueError):
        compute_burst_qc(clean_c64, clipping_threshold=-0.5)
    with pytest.raises(ValueError):
        compute_burst_qc(clean_c64, clipping_threshold=float("nan"))

    # NaN clipping_fraction fails evaluate_qc_thresholds
    qc_nan_clip = {**qc_clean, "clipping_fraction": float("nan")}
    passed_nan_clip, reasons_nan_clip = evaluate_qc_thresholds(qc_nan_clip, 0, True)
    assert passed_nan_clip is False
    assert any("clipping" in r.lower() for r in reasons_nan_clip)
