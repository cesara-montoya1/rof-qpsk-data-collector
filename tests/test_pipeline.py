"""Tests for pipeline orchestrator and CLI."""

import csv
import importlib
import json
import sys
from pathlib import Path
import numpy as np
import pytest

from common.compressor import compress_distance_folder
from qpsk_src.demodulator import modulate_qpsk
from qpsk_src.pipeline import load_tx_reference, run_pipeline
from qpsk_src.cli import main as cli_main


def test_load_tx_reference(tmp_path: Path):
    tx_file = tmp_path / "tx.txt"
    tx_file.write_text("00011011\n")
    ref_symbols = load_tx_reference(tx_file)
    assert len(ref_symbols) == 4
    bits = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    expected = modulate_qpsk(bits)
    np.testing.assert_allclose(ref_symbols, expected)


def test_load_tx_reference_not_found():
    with pytest.raises(FileNotFoundError):
        load_tx_reference("non_existent_file.txt")


def test_run_pipeline_end_to_end(tmp_path: Path):
    # 1. Create reference TX bits file
    bits = np.tile([0, 0, 0, 1, 1, 0, 1, 1], 50)
    tx_file = tmp_path / "tx.txt"
    tx_file.write_text("".join(map(str, bits)))

    # 2. Create mock dataset directory structure
    dataset_dir = tmp_path / "test_dataset"
    dist_dir = dataset_dir / "0km"
    dist_dir.mkdir(parents=True)

    # 3. Create a mock signal file
    sig_symbols = modulate_qpsk(bits)
    sig_file = dist_dir / "rof_0dBm_0km_osnr32p82dB_650mhz_2mbps_snr5p50dB.complex64"
    sig_symbols.astype(np.complex64).tofile(sig_file)

    # 4. Run pipeline
    output_csv = run_pipeline(dataset_dir, tx_file)

    assert output_csv.exists()
    assert output_csv.name == "results_test_dataset.csv"

    # 5. Inspect generated CSV
    with open(output_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    row = rows[0]
    assert row["filename"] == "rof_0dBm_0km_osnr32p82dB_650mhz_2mbps_snr5p50dB"
    assert float(row["ber"]) == 0.0
    assert float(row["osnr_db"]) == 32.82
    assert float(row["snr_db"]) == 5.50
    assert "evm_rms_pct" in row
    assert float(row["evm_rms_pct"]) < 1e-3
    assert "evm_db" in row
    assert "evm_peak_pct" in row

    # 6. Test resumption / idempotency (re-running should not duplicate results)
    run_pipeline(dataset_dir, tx_file)
    with open(output_csv, "r", encoding="utf-8") as f:
        rows_after = list(csv.DictReader(f))
    assert len(rows_after) == 1
    assert "evm_rms_pct" in rows_after[0]


def test_pipeline_backfill_evm_for_existing_ber(tmp_path: Path):
    """
    If a CSV already exists with BER but missing EVM columns,
    re-running the pipeline should compute EVM and update existing rows without duplicating.
    """
    bits = np.tile([0, 0, 0, 1, 1, 0, 1, 1], 40)
    tx_file = tmp_path / "tx.txt"
    tx_file.write_text("".join(map(str, bits)))

    dataset_dir = tmp_path / "backfill_dataset"
    dist_dir = dataset_dir / "0km"
    dist_dir.mkdir(parents=True)

    sig_symbols = modulate_qpsk(bits)
    filename = "rof_0dBm_0km_osnr30p0dB_650mhz_2mbps_snr10p0dB"
    sig_file = dist_dir / f"{filename}.complex64"
    sig_symbols.astype(np.complex64).tofile(sig_file)

    # Pre-create output CSV with ONLY BER (no EVM fields)
    csv_file = dataset_dir / "results_backfill_dataset.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "launch_power_dbm",
                "distance_km",
                "osnr_db",
                "snr_db",
                "freq_mhz",
                "bitrate_mbps",
                "filename",
                "ber",
                "detected_delay",
                "npz_source",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "launch_power_dbm": "0.0",
            "distance_km": "0.0",
            "osnr_db": "30.0",
            "snr_db": "10.0",
            "freq_mhz": "650",
            "bitrate_mbps": "2",
            "filename": filename,
            "ber": "0.0",
            "detected_delay": "0",
            "npz_source": "data_0km.npz",
        })

    # Run pipeline on the dataset with existing CSV
    out_csv = run_pipeline(dataset_dir, tx_file, output_csv_path=csv_file)

    with open(out_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Should NOT have duplicated rows
    assert len(rows) == 1
    updated_row = rows[0]
    assert updated_row["filename"] == filename
    assert updated_row["ber"] == "0.0"
    # EVM should now be calculated and filled in
    assert "evm_rms_pct" in updated_row
    assert float(updated_row["evm_rms_pct"]) < 1e-3
    assert "evm_db" in updated_row
    assert "evm_peak_pct" in updated_row


def test_cli_commands(tmp_path: Path, monkeypatch):
    bits = np.tile([0, 0, 0, 1, 1, 0, 1, 1], 20)
    tx_file = tmp_path / "tx.txt"
    tx_file.write_text("".join(map(str, bits)))

    dataset_dir = tmp_path / "cli_dataset"
    dist_dir = dataset_dir / "2km"
    dist_dir.mkdir(parents=True)

    sig_symbols = modulate_qpsk(bits)
    sig_file = dist_dir / "rof_0dBm_2km_osnr35p0dB_650mhz_2mbps_snr10p0dB.complex64"
    sig_symbols.astype(np.complex64).tofile(sig_file)

    # Test CLI validate
    monkeypatch.setattr(
        sys, "argv", ["cli.py", "validate", "--dataset-dir", str(dataset_dir)]
    )
    cli_main()

    # Test CLI compress
    monkeypatch.setattr(
        sys, "argv", ["cli.py", "compress", "--dataset-dir", str(dataset_dir)]
    )
    cli_main()
    assert (dist_dir / "usrp_rx_gui_cli_dataset_2km.npz").exists()

    # Test CLI run
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--tx-ref",
            str(tx_file),
        ],
    )
    cli_main()
    csv_res = dataset_dir / "results_cli_dataset.csv"
    assert csv_res.exists()

    # Test CLI plot
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "plot",
            "--csv-path",
            str(csv_res),
            "--metric",
            "all",
            "--snr-bin-width",
            "1.0",
        ],
    )
    cli_main()
    plots_dir = dataset_dir / "plots"
    assert (plots_dir / "ber_vs_snr_mean.png").exists()
    assert (plots_dir / "evm_vs_snr_mean.png").exists()

    # Test CLI plot with --include-diagnostics
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "plot",
            "--csv-path",
            str(csv_res),
            "--include-diagnostics",
            "--diagnostics-subfolder",
            "diagnostics",
        ],
    )
    cli_main()
    assert (plots_dir / "diagnostics" / "ber_vs_evm_theoretical.png").exists()

    # Test CLI diagnostics subcommand on single signal
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "diagnostics",
            "--rx",
            str(sig_file),
            "--tx-ref",
            str(tx_file),
            "--output-dir",
            str(dataset_dir / "plots"),
            "--subfolder",
            "diagnostics",
        ],
    )
    cli_main()
    assert (plots_dir / "diagnostics" / "polar_evm_breakdown.png").exists()
    assert (plots_dir / "diagnostics" / "error_vector_spectrum.png").exists()
    assert (plots_dir / "diagnostics" / "constellation_density.png").exists()

    # Test CLI constellation
    const_png = dataset_dir / "test_const.png"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "constellation",
            "--rx",
            str(sig_file),
            "--tx-ref",
            str(tx_file),
            "--output",
            str(const_png),
            "--skip-initial-symbols",
            "10",
            "--best-window-symbols",
            "30",
        ],
    )
    cli_main()
    assert const_png.exists()
    assert const_png.stat().st_size > 0


def test_run_pipeline_with_evm_options(tmp_path: Path):
    """Verify that run_pipeline records best-window EVM metrics when options are set."""
    bits = np.tile([0, 0, 0, 1, 1, 0, 1, 1], 50)
    tx_file = tmp_path / "tx.txt"
    tx_file.write_text("".join(map(str, bits)))

    dataset_dir = tmp_path / "test_dataset_evm"
    dist_dir = dataset_dir / "0km"
    dist_dir.mkdir(parents=True)

    sig_symbols = modulate_qpsk(bits)
    sig_file = dist_dir / "rof_0dBm_0km_osnr32p82dB_650mhz_2mbps_snr5p50dB.complex64"
    sig_symbols.astype(np.complex64).tofile(sig_file)

    output_csv = run_pipeline(
        dataset_dir,
        tx_file,
        skip_initial_symbols=20,
        best_window_symbols=40,
    )

    with open(output_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    row = rows[0]
    assert "evm_best_rms_pct" in row
    assert "evm_best_db" in row
    assert "evm_delta_rms_pct" in row
    assert float(row["evm_best_rms_pct"]) < 1e-3
    assert float(row["evm_delta_rms_pct"]) >= 0.0


def test_qpsk_and_16qam_pipelines_reject_raw_iq_folder_and_archive(tmp_path: Path):
    """Both QPSK and 16-QAM pipelines must reject raw I/Q folders and archives without duplicating NPZs."""
    qam16_pipeline = importlib.import_module("16qam_src.pipeline")

    bits = np.tile([0, 0, 0, 1, 1, 0, 1, 1], 32)
    tx_file = tmp_path / "tx.txt"
    tx_file.write_text("".join(map(str, bits)), encoding="utf-8")
    raw_samples = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j] * 16, dtype=np.complex64)

    # Case 1: Folder containing usrp_rx_raw_*.npz (plus loose .complex64)
    raw_archive_dataset = tmp_path / "raw_archive_dataset"
    raw_archive_dist = raw_archive_dataset / "0km"
    raw_archive_dist.mkdir(parents=True)
    raw_file = raw_archive_dist / "rof_0dBm_0km_osnr30p00dB_650mhz_30p72mbps_rep001.complex64"
    raw_samples.tofile(raw_file)
    raw_npz = compress_distance_folder(raw_archive_dist, capture_mode="usrp_rx_raw")
    assert raw_npz is not None and raw_npz.name.startswith("usrp_rx_raw_")

    for runner in (run_pipeline, qam16_pipeline.run_pipeline):
        with pytest.raises(ValueError, match="raw I/Q"):
            runner(raw_archive_dataset, tx_file)
        assert list(raw_archive_dist.glob("usrp_rx_gui_*.npz")) == []

    # Also verify archive-only folder (no loose .complex64, only usrp_rx_raw_*.npz without manifest)
    archive_only_dataset = tmp_path / "archive_only_raw_dataset"
    archive_only_dist = archive_only_dataset / "2km"
    archive_only_dist.mkdir(parents=True)
    raw_only_npz = archive_only_dist / "usrp_rx_raw_archive_only_raw_dataset_2km.npz"
    np.savez(raw_only_npz, sample=raw_samples)

    for runner in (run_pipeline, qam16_pipeline.run_pipeline):
        with pytest.raises(ValueError, match="raw I/Q"):
            runner(archive_only_dataset, tx_file)
        assert list(archive_only_dist.glob("usrp_rx_gui_*.npz")) == []

    # Case 2: Folder containing loose .complex64 + raw .meta.json (no .npz yet)
    raw_meta_dataset = tmp_path / "raw_meta_dataset"
    raw_meta_dist = raw_meta_dataset / "5km"
    raw_meta_dist.mkdir(parents=True)
    loose_file = raw_meta_dist / "rof_0dBm_5km_osnr29p00dB_650mhz_30p72mbps_rep001.complex64"
    raw_samples.tofile(loose_file)
    loose_meta = raw_meta_dist / f"{loose_file.stem}.meta.json"
    loose_meta.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "capture_mode": "usrp_rx_raw",
                "signal_domain": "raw_iq",
                "sps": 4,
            }
        ),
        encoding="utf-8",
    )

    for runner in (run_pipeline, qam16_pipeline.run_pipeline):
        with pytest.raises(ValueError, match="raw I/Q"):
            runner(raw_meta_dataset, tx_file)
        assert list(raw_meta_dist.glob("*.npz")) == []
        assert list(raw_meta_dist.glob("usrp_rx_gui_*.npz")) == []

