"""Tests for self-contained NPZ compression and backward compatibility."""

import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile
import numpy as np
import pytest

optnet_ml_dir = Path(__file__).resolve().parent.parent
if str(optnet_ml_dir) not in sys.path:
    sys.path.insert(0, str(optnet_ml_dir))

from common.compressor import (
    MANIFEST_SCHEMA_VERSION,
    assert_symbol_domain_archive,
    build_npz_filename,
    compress_distance_folder,
    folder_has_raw_iq_indicators,
    infer_scenario_slug,
    infer_signal_domain,
    is_raw_iq_archive,
    load_archive_manifest,
    manifest_path_for_npz,
)
from qpsk_src.compressor import compress_distance_folder as qpsk_compress


def test_build_npz_filename_with_technology_ancestry(tmp_path: Path):
    dist_dir = tmp_path / "sofa_datasets" / "rof_qpsk" / "uspl" / "nlna_step0p5db_370ma_650mhz_ch24" / "0km"
    dist_dir.mkdir(parents=True)

    slug = infer_scenario_slug(dist_dir)
    assert slug == "rof_qpsk_uspl_nlna_step0p5db_370ma_650mhz_ch24"

    fname = build_npz_filename(dist_dir)
    assert fname == "usrp_rx_gui_rof_qpsk_uspl_nlna_step0p5db_370ma_650mhz_ch24_0km.npz"

    raw_fname = build_npz_filename(dist_dir, capture_mode="usrp_rx_raw")
    assert raw_fname == "usrp_rx_raw_rof_qpsk_uspl_nlna_step0p5db_370ma_650mhz_ch24_0km.npz"


def test_compress_distance_folder_with_complex64(tmp_path: Path):
    exp_dir = tmp_path / "rof_qpsk" / "dfb" / "baseline_650mhz"
    dist_dir = exp_dir / "20km"
    dist_dir.mkdir(parents=True)

    sig1 = np.array([1 + 2j, 3 - 4j, 5 + 6j], dtype=np.complex64)
    sig2 = np.array([0 + 1j, -1 + 0j, 2 - 2j], dtype=np.complex64)

    file1 = dist_dir / "rof_0dBm_20km_osnr30dB_900mhz_2mbps_snr10dB.complex64"
    file2 = dist_dir / "rof_0dBm_20km_osnr31dB_900mhz_2mbps_snr11dB.complex64"

    sig1.tofile(file1)
    sig2.tofile(file2)

    result_npz = compress_distance_folder(dist_dir)

    assert result_npz == dist_dir / "usrp_rx_gui_rof_qpsk_dfb_baseline_650mhz_20km.npz"
    assert result_npz.exists()

    with np.load(result_npz) as npz_data:
        assert set(npz_data.files) == {file1.stem, file2.stem}
        np.testing.assert_array_equal(npz_data[file1.stem], sig1)
        np.testing.assert_array_equal(npz_data[file2.stem], sig2)


def test_compress_distance_folder_skips_when_npz_is_newer(tmp_path: Path):
    dist_dir = tmp_path / "exp_test" / "5km"
    dist_dir.mkdir(parents=True)
    file1 = dist_dir / "sig1.complex64"
    file1.write_bytes(b"\x00" * 16)

    npz1 = qpsk_compress(dist_dir)
    assert npz1 is not None
    mtime1 = npz1.stat().st_mtime_ns

    npz2 = qpsk_compress(dist_dir)
    assert npz2 == npz1
    assert npz2.stat().st_mtime_ns == mtime1


def test_compress_distance_folder_legacy_npz_fallback(tmp_path: Path):
    dist_dir = tmp_path / "10km"
    dist_dir.mkdir()

    legacy_npz = dist_dir / "data_10km.npz"
    np.savez_compressed(legacy_npz, sample=np.array([1, 2, 3]))

    result_npz = compress_distance_folder(dist_dir)
    assert result_npz == legacy_npz


def test_compress_distance_folder_empty(tmp_path: Path):
    dist_dir = tmp_path / "0km"
    dist_dir.mkdir()

    result = compress_distance_folder(dist_dir)
    assert result is None


def test_compress_distance_folder_invalid_path(tmp_path: Path):
    non_existent = tmp_path / "non_existent"
    with pytest.raises(FileNotFoundError):
        compress_distance_folder(non_existent)

    sample_file = tmp_path / "file.txt"
    sample_file.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError):
        compress_distance_folder(sample_file)


def test_streaming_npz_writes_external_manifest_and_exact_pread_offsets(tmp_path: Path):
    dist_dir = tmp_path / "rof_qpsk" / "dfb" / "raw_sweep_650mhz" / "0km"
    dist_dir.mkdir(parents=True)

    rng = np.random.default_rng(2026)
    sig1 = (rng.standard_normal(137) + 1j * rng.standard_normal(137)).astype(np.complex64)
    sig2 = (rng.standard_normal(259) + 1j * rng.standard_normal(259)).astype(np.complex64)

    file1 = dist_dir / "rof_0dBm_0km_osnr30p00dB_650mhz_30p72mbps_rep001.complex64"
    file2 = dist_dir / "rof_0dBm_0km_osnr28p00dB_650mhz_30p72mbps_rep002.complex64"
    sig1.tofile(file1)
    sig2.tofile(file2)

    sidecar_meta = {
        "schema_version": 1,
        "capture_mode": "usrp_rx_raw",
        "signal_domain": "raw_iq",
        "sps": 4,
        "sample_rate": 61.44e6,
        "qc": {"rms_dbfs": -18.5, "clipping_fraction": 0.0},
    }
    meta1_path = dist_dir / f"{file1.stem}.meta.json"
    meta1_path.write_text(json.dumps(sidecar_meta), encoding="utf-8")

    result_npz = compress_distance_folder(dist_dir, capture_mode="usrp_rx_raw")
    assert result_npz is not None
    assert result_npz.exists()
    assert result_npz.name == "usrp_rx_raw_rof_qpsk_dfb_raw_sweep_650mhz_0km.npz"

    # Strictly pure .npy members stored uncompressed (ZIP_STORED)
    with zipfile.ZipFile(result_npz, mode="r") as zf:
        infos = zf.infolist()
        names = [info.filename for info in infos]
        assert set(names) == {f"{file1.stem}.npy", f"{file2.stem}.npy"}
        assert all(name.endswith(".npy") for name in names)
        assert not any(name.endswith(".json") for name in names)
        assert all(info.compress_type == zipfile.ZIP_STORED for info in infos)

    # Full np.load(..., allow_pickle=False) round-trip compatibility
    with np.load(result_npz, allow_pickle=False) as npz_data:
        assert set(npz_data.files) == {file1.stem, file2.stem}
        assert np.array_equal(npz_data[file1.stem], sig1)
        assert np.array_equal(npz_data[file2.stem], sig2)

    # External sibling .manifest.json verification
    manifest_path = manifest_path_for_npz(result_npz)
    assert manifest_path == result_npz.with_suffix(".manifest.json")
    assert manifest_path.exists()

    manifest = load_archive_manifest(result_npz)
    assert manifest is not None
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION == 1
    assert manifest["archive_name"] == result_npz.name
    assert manifest["capture_mode"] == "usrp_rx_raw"
    assert manifest["signal_domain"] == "raw_iq"
    assert manifest["storage_dtype"] == "complex64"
    assert manifest["sps"] == 4
    assert manifest["member_count"] == 2

    assert infer_signal_domain("usrp_rx_raw") == "raw_iq"
    assert infer_signal_domain("usrp_rx_gui") == "recovered_symbols"
    assert is_raw_iq_archive(result_npz) is True
    assert folder_has_raw_iq_indicators(dist_dir) is True
    with pytest.raises(ValueError, match="raw I/Q"):
        assert_symbol_domain_archive(result_npz)

    expected_by_stem = {
        file1.stem: (file1, sig1, sidecar_meta),
        file2.stem: (file2, sig2, None),
    }

    fd = os.open(result_npz, os.O_RDONLY)
    try:
        for stem, (src_file, expected_sig, expected_meta) in expected_by_stem.items():
            entry = manifest["members"][stem]
            file_bytes = src_file.read_bytes()
            assert entry["source_filename"] == src_file.name
            assert entry["size_bytes"] == len(file_bytes)
            assert entry["num_samples"] == len(expected_sig)
            assert entry["sha256"] == hashlib.sha256(file_bytes).hexdigest()
            assert entry["npy_header_bytes"] > 0
            assert entry["data_byte_offset"] > entry["npy_header_bytes"]
            assert entry["meta"] == expected_meta

            raw_slice = os.pread(fd, entry["size_bytes"], entry["data_byte_offset"])
            recovered = np.frombuffer(raw_slice, dtype=np.complex64)
            assert np.array_equal(recovered, expected_sig)
    finally:
        os.close(fd)

    # Missing vs corrupt manifest behavior & filename-prefix fallback
    assert load_archive_manifest(tmp_path / "missing.npz") is None
    corrupt_npz = tmp_path / "corrupt.npz"
    manifest_path_for_npz(corrupt_npz).write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt archive manifest"):
        load_archive_manifest(corrupt_npz)

    prefix_only_raw = tmp_path / "usrp_rx_raw_no_manifest_0km.npz"
    assert is_raw_iq_archive(prefix_only_raw) is True
    with pytest.raises(ValueError, match="raw I/Q"):
        assert_symbol_domain_archive(prefix_only_raw)

    gui_npz = tmp_path / "usrp_rx_gui_no_manifest_0km.npz"
    assert is_raw_iq_archive(gui_npz) is False
    assert_symbol_domain_archive(gui_npz)


def test_compressor_rejects_corrupt_truncated_or_empty_complex64(tmp_path: Path):
    empty_dir = tmp_path / "exp_empty" / "0km"
    empty_dir.mkdir(parents=True)
    (empty_dir / "zero_bytes.complex64").write_bytes(b"")

    with pytest.raises(ValueError, match="Corrupt or truncated complex64 file"):
        compress_distance_folder(empty_dir)
    assert list(empty_dir.glob("*.npz")) == []
    assert list(empty_dir.glob("*.manifest.json")) == []
    assert list(empty_dir.glob("*.tmp")) == []

    trunc_dir = tmp_path / "exp_trunc" / "2km"
    trunc_dir.mkdir(parents=True)
    (trunc_dir / "valid.complex64").write_bytes(b"\x00" * 16)
    (trunc_dir / "truncated.complex64").write_bytes(b"\x01" * 13)

    with pytest.raises(ValueError, match="size 13 bytes is not a positive multiple of 8"):
        compress_distance_folder(trunc_dir)
    assert list(trunc_dir.glob("*.npz")) == []
    assert list(trunc_dir.glob("*.manifest.json")) == []
    assert list(trunc_dir.glob("*.tmp")) == []


def test_compressor_rebuilds_when_source_deleted_or_changed(tmp_path: Path):
    dist_dir = tmp_path / "exp_rebuild" / "10km"
    dist_dir.mkdir(parents=True)

    sig1 = np.array([1 + 2j, 3 - 4j], dtype=np.complex64)
    sig2 = np.array([-1 + 0j, 0 + 2j, 5 - 1j], dtype=np.complex64)
    file1 = dist_dir / "cap1.complex64"
    file2 = dist_dir / "cap2.complex64"
    sig1.tofile(file1)
    sig2.tofile(file2)

    npz1 = compress_distance_folder(dist_dir)
    assert npz1 is not None
    manifest1 = load_archive_manifest(npz1)
    assert manifest1 is not None
    assert manifest1["member_count"] == 2
    mtime1 = npz1.stat().st_mtime_ns
    ino1 = npz1.stat().st_ino

    # Unchanged inputs -> freshness check skips rebuild
    npz_cached = compress_distance_folder(dist_dir)
    assert npz_cached == npz1
    assert npz_cached.stat().st_mtime_ns == mtime1
    assert npz_cached.stat().st_ino == ino1

    # Modify file1 in place (same byte size, bumped mtime_ns) -> must rebuild
    sig1_updated = np.array([9 + 8j, -7 + 6j], dtype=np.complex64)
    old_mtime_ns = file1.stat().st_mtime_ns
    sig1_updated.tofile(file1)
    bumped_ns = old_mtime_ns + 2_000_000_000
    os.utime(file1, ns=(bumped_ns, bumped_ns))

    npz2 = compress_distance_folder(dist_dir)
    assert npz2 == npz1
    with np.load(npz2, allow_pickle=False) as npz_data:
        assert set(npz_data.files) == {"cap1", "cap2"}
        assert np.array_equal(npz_data["cap1"], sig1_updated)
        assert np.array_equal(npz_data["cap2"], sig2)
    manifest2 = load_archive_manifest(npz2)
    assert manifest2 is not None
    assert manifest2["members"]["cap1"]["sha256"] == hashlib.sha256(
        file1.read_bytes()
    ).hexdigest()

    # Delete file2 -> must rebuild and remove deleted member
    file2.unlink()
    npz3 = compress_distance_folder(dist_dir)
    assert npz3 == npz1
    with np.load(npz3, allow_pickle=False) as npz_data:
        assert npz_data.files == ["cap1"]
        assert np.array_equal(npz_data["cap1"], sig1_updated)
    manifest3 = load_archive_manifest(npz3)
    assert manifest3 is not None
    assert manifest3["member_count"] == 1
    assert list(manifest3["members"].keys()) == ["cap1"]
