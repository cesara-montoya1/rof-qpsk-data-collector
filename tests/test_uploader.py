"""Tests for GITA rsync-over-SSH uploader, Wi-Fi guard, and mandatory per-user SSH identity."""

import json
from pathlib import Path
import subprocess
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from common.compressor import compress_distance_folder, manifest_path_for_npz
from common.uploader import (
    build_ssh_transport_args,
    check_gita_network_access,
    infer_remote_relative_path,
    resolve_identity_file,
    resolve_ssh_user,
    upload_dataset_to_gita,
    validate_dataset_upload_path,
    verify_archive_coverage,
)


def _make_dummy_key(tmp_path: Path, name: str = "id_ed25519_test") -> Path:
    key = tmp_path / name
    key.write_text("dummy-key-placeholder\n", encoding="utf-8")
    return key


def test_validate_dataset_upload_path_valid(tmp_path: Path):
    exp_dir = tmp_path / "rof_qpsk" / "uspl" / "exp1"
    exp_dir.mkdir(parents=True)
    assert validate_dataset_upload_path(exp_dir) == exp_dir.resolve()


def test_validate_dataset_upload_path_nonexistent(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        validate_dataset_upload_path(tmp_path / "missing")


def test_validate_dataset_upload_path_file_rejected(tmp_path: Path):
    f = tmp_path / "dummy.txt"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_dataset_upload_path(f)


def test_resolve_identity_file_required_and_validated(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OPTNET_GITA_KEY", raising=False)
    with pytest.raises(ValueError, match="identidad SSH"):
        resolve_identity_file(None)

    with pytest.raises(FileNotFoundError):
        resolve_identity_file(tmp_path / "nonexistent_key")

    key = _make_dummy_key(tmp_path)
    assert resolve_identity_file(key) == key.resolve()

    monkeypatch.setenv("OPTNET_GITA_KEY", str(key))
    assert resolve_identity_file(None) == key.resolve()


def test_infer_remote_relative_path():
    p1 = Path("/tmp/local_staging/rof_qpsk/uspl/nlna_step0p5db_650mhz_ch24")
    assert infer_remote_relative_path(p1) == "rof_qpsk/uspl/nlna_step0p5db_650mhz_ch24"
    assert (
        infer_remote_relative_path(Path("/tmp/my_exp"), tech_subdir="rof_16qam/dfb")
        == "rof_16qam/dfb/my_exp"
    )


def test_build_ssh_transport_args_with_identity():
    cmd = build_ssh_transport_args(identity_file="~/.ssh/id_ed25519_hanna")
    assert "-i" in cmd
    assert "IdentitiesOnly=yes" in cmd


@pytest.mark.parametrize("ssid", ["VisitanteUdeA", "SoyUdeA", "soyudea"])
def test_blocked_wifi_without_ethernet_aborts(ssid: str):
    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value=ssid),
        patch("common.uploader.has_active_ethernet", return_value=False),
    ):
        can_proceed, warning = check_gita_network_access()
        assert can_proceed is False
        assert warning is not None
        assert "cable Ethernet" in warning
        assert "VisitanteUdeA" in warning and "SoyUdeA" in warning
        assert "22666" not in warning


def test_blocked_wifi_with_ethernet_warns_but_allows():
    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value="SoyUdeA"),
        patch("common.uploader.has_active_ethernet", return_value=True),
    ):
        can_proceed, warning = check_gita_network_access()
        assert can_proceed is True
        assert warning is not None


def test_upload_dataset_to_gita_rejects_missing_identity(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OPTNET_GITA_KEY", raising=False)
    exp_dir = tmp_path / "exp1"
    exp_dir.mkdir()
    ok, msg = upload_dataset_to_gita(exp_dir, dry_run=True)
    assert ok is False
    assert "identidad SSH" in msg


def test_upload_dataset_to_gita_dry_run(tmp_path: Path):
    exp_dir = tmp_path / "rof_qpsk" / "dfb" / "baseline_650mhz"
    exp_dir.mkdir(parents=True)
    key = _make_dummy_key(tmp_path, "id_hanna")

    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value="HomeWiFi"),
        patch("common.uploader.resolve_ssh_user", return_value="hanna.colorado"),
    ):
        ok, msg = upload_dataset_to_gita(
            exp_dir,
            ssh_host="gita",
            ssh_user="hanna.colorado",
            identity_file=key,
            dry_run=True,
        )
        assert ok is True
        assert "DRY RUN" in msg
        assert "hanna.colorado@gita:/export2/camontoya/sofa_datasets/rof_qpsk/dfb/baseline_650mhz/" in msg
        assert "--chmod=Dg+s,ug+rwX,o-rwx" in msg
        assert str(key.resolve()) in msg


def test_upload_dataset_to_gita_aborts_on_blocked_wifi(tmp_path: Path):
    exp_dir = tmp_path / "exp1"
    exp_dir.mkdir()
    key = _make_dummy_key(tmp_path)
    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value="VisitanteUdeA"),
        patch("common.uploader.has_active_ethernet", return_value=False),
    ):
        ok, msg = upload_dataset_to_gita(exp_dir, identity_file=key, dry_run=False)
        assert ok is False
        assert "VisitanteUdeA" in msg
        assert "cable Ethernet" in msg


def test_upload_dataset_to_gita_success_with_audit_log(tmp_path: Path):
    exp_dir = tmp_path / "rof_qpsk" / "uspl" / "demo_exp"
    dist_dir = exp_dir / "0km"
    dist_dir.mkdir(parents=True)
    raw_file = dist_dir / "sample.complex64"
    np.array([1 + 1j, -1 - 1j], dtype=np.complex64).tofile(raw_file)
    meta_file = dist_dir / "sample.meta.json"
    meta_file.write_text(json.dumps({"sps": 4}), encoding="utf-8")

    npz_path = compress_distance_folder(dist_dir)
    assert npz_path is not None
    manifest_path = manifest_path_for_npz(npz_path)
    assert manifest_path.is_file()
    key = _make_dummy_key(tmp_path)

    with (
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout="", stderr=""),  # mkdir -p
            MagicMock(returncode=0, stdout="ok", stderr=""),  # rsync
            MagicMock(returncode=0, stdout="", stderr=""),  # append upload_log.jsonl
        ]
        ok, msg = upload_dataset_to_gita(exp_dir, identity_file=key, dry_run=False)
        assert ok is True
        assert "camontoya" in msg
        assert "1 .npz" in msg
        assert "0 .complex64" in msg
        assert mock_run.call_count == 3

        rsync_call_args = mock_run.call_args_list[1][0][0]
        rsync_call_kwargs = mock_run.call_args_list[1][1]
        assert "-rlv" in rsync_call_args
        assert "--human-readable" in rsync_call_args
        assert "--info=progress2" in rsync_call_args
        assert "--omit-dir-times" in rsync_call_args
        assert "--protect-args" in rsync_call_args
        assert "-avz" not in rsync_call_args
        assert "--progress" not in rsync_call_args
        assert "--skip-compress=npz/complex64/h5" in rsync_call_args
        assert rsync_call_kwargs.get("stdout") is None
        assert rsync_call_kwargs.get("stderr") == subprocess.PIPE
        assert not rsync_call_kwargs.get("capture_output")
        assert "--exclude=*.complex64" in rsync_call_args
        assert "--exclude=*.COMPLEX64" in rsync_call_args
        assert "--exclude=*.meta.json" in rsync_call_args
        assert "--exclude=*.manifest.json" not in rsync_call_args

        log_remote_cmd = mock_run.call_args_list[2][0][0][-1]
        assert "flock -x 200" in log_remote_cmd
        assert "upload_log.jsonl.lock" in log_remote_cmd
        assert '"manifest_count": 1' in log_remote_cmd
        assert '"include_raw": false' in log_remote_cmd
        expected_bytes = npz_path.stat().st_size + manifest_path.stat().st_size
        assert f'"total_bytes": {expected_bytes}' in log_remote_cmd


def test_upload_dataset_to_gita_include_raw_opt_in(tmp_path: Path):
    exp_dir = tmp_path / "rof_qpsk" / "uspl" / "demo_raw"
    dist_dir = exp_dir / "0km"
    dist_dir.mkdir(parents=True)
    raw_file = dist_dir / "sample.complex64"
    np.array([1 + 1j, -1 - 1j], dtype=np.complex64).tofile(raw_file)
    meta_file = dist_dir / "sample.meta.json"
    meta_file.write_text(json.dumps({"sps": 4}), encoding="utf-8")

    npz_path = compress_distance_folder(dist_dir)
    assert npz_path is not None
    manifest_path = manifest_path_for_npz(npz_path)
    key = _make_dummy_key(tmp_path)

    with (
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout="", stderr=""),  # mkdir -p
            MagicMock(returncode=0, stdout="ok", stderr=""),  # rsync
            MagicMock(returncode=0, stdout="", stderr=""),  # append upload_log.jsonl
        ]
        ok, msg = upload_dataset_to_gita(
            exp_dir,
            identity_file=key,
            include_raw=True,
            dry_run=False,
        )
        assert ok is True
        assert "1 .npz" in msg
        assert "1 .complex64" in msg
        assert mock_run.call_count == 3

        rsync_call_args = mock_run.call_args_list[1][0][0]
        rsync_call_kwargs = mock_run.call_args_list[1][1]
        assert "-rlv" in rsync_call_args
        assert "--human-readable" in rsync_call_args
        assert "--info=progress2" in rsync_call_args
        assert "--omit-dir-times" in rsync_call_args
        assert "--protect-args" in rsync_call_args
        assert "-avz" not in rsync_call_args
        assert "--progress" not in rsync_call_args
        assert "--skip-compress=npz/complex64/h5" in rsync_call_args
        assert rsync_call_kwargs.get("stdout") is None
        assert rsync_call_kwargs.get("stderr") == subprocess.PIPE
        assert not rsync_call_kwargs.get("capture_output")
        assert "--exclude=*.complex64" not in rsync_call_args
        assert "--exclude=*.COMPLEX64" not in rsync_call_args
        assert "--exclude=*.meta.json" not in rsync_call_args

        log_remote_cmd = mock_run.call_args_list[2][0][0][-1]
        assert '"include_raw": true' in log_remote_cmd
        assert '"manifest_count": 1' in log_remote_cmd
        expected_bytes = (
            npz_path.stat().st_size
            + manifest_path.stat().st_size
            + raw_file.stat().st_size
            + meta_file.stat().st_size
        )
        assert f'"total_bytes": {expected_bytes}' in log_remote_cmd


def test_upload_dataset_to_gita_aborts_on_unarchived_complex64(tmp_path: Path):
    key = _make_dummy_key(tmp_path)

    # Case 1: .complex64 with no sibling .npz or .manifest.json
    exp_unarchived = tmp_path / "rof_qpsk" / "uspl" / "unarchived_exp"
    dist_unarchived = exp_unarchived / "0km"
    dist_unarchived.mkdir(parents=True)
    raw_file = dist_unarchived / "sample.complex64"
    np.array([1 + 0j, 0 + 1j], dtype=np.complex64).tofile(raw_file)

    with (
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        for dry_run in (False, True):
            ok, msg = upload_dataset_to_gita(
                exp_unarchived,
                identity_file=key,
                dry_run=dry_run,
            )
            assert ok is False
            assert "Unarchived or out-of-date .complex64 files" in msg
            assert "0km" in msg
            assert "sample.complex64" in msg
            assert "--include-raw" in msg
        mock_run.assert_not_called()

    # Case 2: .npz present but missing sibling .manifest.json
    (dist_unarchived / "legacy.npz").write_bytes(b"npz")
    with (
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        for dry_run in (False, True):
            ok, msg = upload_dataset_to_gita(
                exp_unarchived,
                identity_file=key,
                dry_run=dry_run,
            )
            assert ok is False
            assert "sample.complex64" in msg
        mock_run.assert_not_called()

    # Case 3: Compressed archive exists, but .complex64 later changes size (out-of-date)
    exp_stale = tmp_path / "rof_qpsk" / "uspl" / "stale_exp"
    dist_stale = exp_stale / "10km"
    dist_stale.mkdir(parents=True)
    stale_raw = dist_stale / "burst.complex64"
    np.array([1 + 1j, -1 - 1j], dtype=np.complex64).tofile(stale_raw)
    npz_path = compress_distance_folder(dist_stale)
    assert npz_path is not None

    # Mutate file size after compression
    np.array([1 + 1j, -1 - 1j, 1 - 1j], dtype=np.complex64).tofile(stale_raw)
    with (
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        for dry_run in (False, True):
            ok, msg = upload_dataset_to_gita(
                exp_stale,
                identity_file=key,
                dry_run=dry_run,
            )
            assert ok is False
            assert "Unarchived or out-of-date .complex64 files" in msg
            assert "10km" in msg
            assert "burst.complex64" in msg
        mock_run.assert_not_called()

    # Case 4: Corrupt manifest JSON and uppercase .COMPLEX64
    manifest_path_for_npz(npz_path).write_text("{bad json", encoding="utf-8")
    cov_ok, cov_msg = verify_archive_coverage(exp_stale, require_npz=True)
    assert cov_ok is False
    assert "burst.complex64" in cov_msg

    exp_upper = tmp_path / "upper_exp"
    (exp_upper / "0km").mkdir(parents=True)
    (exp_upper / "0km" / "UPPER.COMPLEX64").write_bytes(b"\x00" * 16)
    cov_ok, cov_msg = verify_archive_coverage(exp_upper, require_npz=False)
    assert cov_ok is False
    assert "UPPER.COMPLEX64" in cov_msg


@patch("common.uploader.subprocess.run")
def test_upload_dataset_to_gita_aborts_when_no_npz_found(
    mock_run: MagicMock, tmp_path: Path
):
    exp_dir = tmp_path / "rof_qpsk" / "dfb" / "empty_exp"
    (exp_dir / "0km").mkdir(parents=True)
    (exp_dir / "README.md").write_text("# Empty staging\n", encoding="utf-8")
    key = _make_dummy_key(tmp_path)

    cov_ok, cov_msg = verify_archive_coverage(exp_dir, require_npz=True)
    assert cov_ok is False
    assert "No .npz archive found" in cov_msg

    dry_cov_ok, dry_cov_msg = verify_archive_coverage(exp_dir, require_npz=False)
    assert dry_cov_ok is True
    assert dry_cov_msg == "OK"

    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        ok, msg = upload_dataset_to_gita(exp_dir, identity_file=key, dry_run=False)
        assert ok is False
        assert "No .npz archive found" in msg
        assert "--include-raw" in msg

    mock_run.assert_not_called()


@pytest.mark.parametrize(
    "bad_subdir",
    ["../etc", "rof_qpsk/../../escape", "..", "rof_qpsk\\..\\escape"],
)
def test_infer_remote_relative_path_rejects_traversal(bad_subdir: str):
    with pytest.raises(ValueError, match="traversal"):
        infer_remote_relative_path(Path("/tmp/my_exp"), tech_subdir=bad_subdir)


def test_resolve_ssh_user_hardening(monkeypatch):
    monkeypatch.delenv("OPTNET_GITA_USER", raising=False)

    with (
        patch("common.uploader.shutil.which", return_value="/usr/bin/ssh"),
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.getpass.getuser", return_value="localuser"),
    ):
        assert resolve_ssh_user("-oProxyCommand=evil") == "localuser"
        mock_run.assert_not_called()

        mock_run.return_value = MagicMock(returncode=0, stdout="user gitauser\n", stderr="")
        assert resolve_ssh_user("gita") == "gitauser"
        mock_run.assert_called_once()
        assert mock_run.call_args[0][0] == ["/usr/bin/ssh", "-G", "--", "gita"]

    monkeypatch.setenv("OPTNET_GITA_USER", "envuser")
    assert resolve_ssh_user("gita", ssh_user="   ") == "envuser"


def test_upload_dataset_to_gita_uses_optnet_gita_user_and_handles_blank_ssh_user(
    tmp_path: Path, monkeypatch
):
    exp_dir = tmp_path / "rof_qpsk" / "dfb" / "user_target_exp"
    exp_dir.mkdir(parents=True)
    key = _make_dummy_key(tmp_path)

    monkeypatch.setenv("OPTNET_GITA_USER", "hanna.colorado")
    with patch("common.uploader.detect_active_wifi_ssid", return_value=None):
        ok, msg = upload_dataset_to_gita(
            exp_dir,
            ssh_host="gita",
            ssh_user=None,
            identity_file=key,
            dry_run=True,
        )
        assert ok is True
        assert "hanna.colorado@gita:/export2/camontoya/sofa_datasets/rof_qpsk/dfb/user_target_exp/" in msg
        assert "--protect-args" in msg

    monkeypatch.delenv("OPTNET_GITA_USER", raising=False)
    with (
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        ok, msg = upload_dataset_to_gita(
            exp_dir,
            ssh_host="gita",
            ssh_user="   ",
            identity_file=key,
            dry_run=True,
        )
        assert ok is True
        assert "@gita:" not in msg
        assert "gita:/export2/camontoya/sofa_datasets/rof_qpsk/dfb/user_target_exp/" in msg


def test_upload_dataset_to_gita_handles_subprocess_timeouts_gracefully(tmp_path: Path):
    exp_dir = tmp_path / "rof_qpsk" / "uspl" / "timeout_exp"
    dist_dir = exp_dir / "0km"
    dist_dir.mkdir(parents=True)
    np.array([1 + 1j, -1 - 1j], dtype=np.complex64).tofile(dist_dir / "sample.complex64")
    npz_path = compress_distance_folder(dist_dir)
    assert npz_path is not None
    key = _make_dummy_key(tmp_path)

    # Case 1: Timeout during _append_remote_upload_log warns without failing successful rsync
    with (
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout="", stderr=""),  # mkdir -p
            MagicMock(returncode=0, stdout="ok", stderr=""),  # rsync
            subprocess.TimeoutExpired(cmd="ssh", timeout=30),  # append upload_log.jsonl
        ]
        ok, msg = upload_dataset_to_gita(exp_dir, identity_file=key, dry_run=False)
        assert ok is True
        assert "⚠️" in msg
        assert "No se pudo actualizar upload_log.jsonl" in msg

    # Case 2: Timeout during mkdir -p returns clean error tuple
    with (
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ssh", timeout=30)
        ok, msg = upload_dataset_to_gita(exp_dir, identity_file=key, dry_run=False)
        assert ok is False
        assert "Error conectando con GITA" in msg
        assert "cable Ethernet" in msg

    # Case 3: Timeout during rsync returns clean error tuple
    with (
        patch("common.uploader.subprocess.run") as mock_run,
        patch("common.uploader.detect_active_wifi_ssid", return_value=None),
        patch("common.uploader.shutil.which", return_value="/usr/bin/rsync"),
        patch("common.uploader.resolve_ssh_user", return_value="camontoya"),
    ):
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout="", stderr=""),  # mkdir -p
            subprocess.TimeoutExpired(cmd="rsync", timeout=3600),  # rsync
        ]
        ok, msg = upload_dataset_to_gita(exp_dir, identity_file=key, dry_run=False)
        assert ok is False
        assert "Error ejecutando rsync hacia GITA" in msg
        assert "cable Ethernet" in msg
