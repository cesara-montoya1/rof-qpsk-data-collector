"""Tests for CLI compress command with --upload flag across common, QPSK, and 16-QAM CLIs."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest

from common.cli import main as common_main
from qpsk_src.cli import main as qpsk_main


def test_common_cli_compress_with_upload_dry_run(tmp_path: Path, capsys):
    dataset_dir = tmp_path / "rof_qpsk" / "uspl" / "test_exp"
    dist_dir = dataset_dir / "0km"
    dist_dir.mkdir(parents=True)

    raw_file = dist_dir / "signal.complex64"
    np.array([1 + 1j, -1 - 1j], dtype=np.complex64).tofile(raw_file)

    key_file = tmp_path / "id_test"
    key_file.write_text("dummy\n", encoding="utf-8")

    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        common_main(
            [
                "compress",
                "-d",
                str(dataset_dir),
                "--capture-mode",
                "usrp_rx_raw",
                "--upload",
                "-i",
                str(key_file),
                "--dry-run",
            ]
        )

    captured = capsys.readouterr().out
    expected_npz = dist_dir / "usrp_rx_raw_rof_qpsk_uspl_test_exp_0km.npz"
    assert expected_npz.exists()
    assert "DRY RUN" in captured
    assert "rof_qpsk/uspl/test_exp" in captured
    assert "--exclude=*.complex64" in captured
    assert "--exclude=*.meta.json" in captured
    assert "--skip-compress=npz/complex64/h5" in captured
    assert "-avz" not in captured
    assert "--progress" not in captured


def test_common_cli_compress_upload_include_raw_opt_in(tmp_path: Path, capsys):
    dataset_dir = tmp_path / "rof_qpsk" / "uspl" / "test_exp_raw"
    dist_dir = dataset_dir / "0km"
    dist_dir.mkdir(parents=True)

    raw_file = dist_dir / "signal.complex64"
    np.array([1 + 1j, -1 - 1j], dtype=np.complex64).tofile(raw_file)

    key_file = tmp_path / "id_test"
    key_file.write_text("dummy\n", encoding="utf-8")

    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        common_main(
            [
                "compress",
                "-d",
                str(dataset_dir),
                "--upload",
                "--include-raw",
                "-i",
                str(key_file),
                "--dry-run",
            ]
        )

    captured = capsys.readouterr().out
    assert "DRY RUN" in captured
    assert "--exclude=*.complex64" not in captured
    assert "--exclude=*.meta.json" not in captured


def test_common_cli_upload_npz_only_and_exclude_raw_aliases(tmp_path: Path, capsys):
    dataset_dir = tmp_path / "rof_qpsk" / "uspl" / "test_exp_alias"
    dist_dir = dataset_dir / "0km"
    dist_dir.mkdir(parents=True)

    raw_file = dist_dir / "signal.complex64"
    np.array([1 + 1j, -1 - 1j], dtype=np.complex64).tofile(raw_file)

    key_file = tmp_path / "id_test"
    key_file.write_text("dummy\n", encoding="utf-8")

    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        common_main(
            [
                "compress",
                "-d",
                str(dataset_dir),
                "--upload",
                "--npz-only",
                "-i",
                str(key_file),
                "--dry-run",
            ]
        )
        captured_npz_only = capsys.readouterr().out
        assert "DRY RUN" in captured_npz_only
        assert "--exclude=*.complex64" in captured_npz_only
        assert "--exclude=*.meta.json" in captured_npz_only

        common_main(
            [
                "upload",
                "-d",
                str(dataset_dir),
                "--exclude-raw",
                "-i",
                str(key_file),
                "--dry-run",
            ]
        )
        captured_exclude = capsys.readouterr().out
        assert "DRY RUN" in captured_exclude
        assert "--exclude=*.complex64" in captured_exclude
        assert "--exclude=*.meta.json" in captured_exclude

        common_main(
            [
                "upload",
                "-d",
                str(dataset_dir),
                "--npz-only",
                "-i",
                str(key_file),
                "--dry-run",
            ]
        )
        captured_upload_alias = capsys.readouterr().out
        assert "DRY RUN" in captured_upload_alias
        assert "--exclude=*.complex64" in captured_upload_alias

    for conflicting_pair in (
        ["--include-raw", "--exclude-raw"],
        ["--include-raw", "--npz-only"],
        ["--exclude-raw", "--npz-only"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            common_main(
                [
                    "upload",
                    "-d",
                    str(dataset_dir),
                    *conflicting_pair,
                    "-i",
                    str(key_file),
                    "--dry-run",
                ]
            )
        assert exc_info.value.code == 2


def test_common_cli_upload_requires_identity_file(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OPTNET_GITA_KEY", raising=False)
    dataset_dir = tmp_path / "exp_no_key"
    (dataset_dir / "0km").mkdir(parents=True)

    with pytest.raises(SystemExit) as exc_info:
        common_main(["upload", "-d", str(dataset_dir), "--dry-run"])
    assert exc_info.value.code == 1


def test_qpsk_cli_compress_delegates_to_common(tmp_path: Path, monkeypatch, capsys):
    dataset_dir = tmp_path / "rof_qpsk" / "dfb" / "exp_cli"
    dist_dir = dataset_dir / "0km"
    dist_dir.mkdir(parents=True)

    raw_file = dist_dir / "signal.complex64"
    np.array([1 + 1j], dtype=np.complex64).tofile(raw_file)

    key_file = tmp_path / "id_test"
    key_file.write_text("dummy\n", encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        ["cli.py", "compress", "-d", str(dataset_dir), "--upload", "-i", str(key_file), "--dry-run"],
    )

    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        qpsk_main()

    captured = capsys.readouterr().out
    assert "usrp_rx_gui_rof_qpsk_dfb_exp_cli_0km.npz" in captured
    assert "DRY RUN" in captured
    assert "--exclude=*.complex64" in captured


def test_common_cli_infers_capture_mode_from_experiment_toml(tmp_path: Path, capsys):
    dataset_dir = tmp_path / "rof_qpsk" / "uspl" / "20261215"
    dist_dir = dataset_dir / "20km"
    dist_dir.mkdir(parents=True)
    (dataset_dir / "experiment.toml").write_text(
        '[experiment]\ncapture_mode = "usrp_rx_raw"\n',
        encoding="utf-8",
    )
    np.array([1 + 1j, -1 - 1j], dtype=np.complex64).tofile(dist_dir / "signal.complex64")

    common_main(["compress", "-d", str(dist_dir)])
    capsys.readouterr()

    assert (dist_dir / "usrp_rx_raw_rof_qpsk_uspl_20261215_20km.npz").is_file()
    assert not (dist_dir / "usrp_rx_gui_rof_qpsk_uspl_20261215_20km.npz").exists()
