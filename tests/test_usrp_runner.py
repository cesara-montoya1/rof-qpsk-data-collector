"""Unit tests for USRP runner teardown, error recovery, and auto-retry."""

import importlib
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# Ensure repo root is in sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from common.runner import (
    EXIT_CLI_ERROR,
    EXIT_OK,
    EXIT_QC_FAILED,
    EXIT_UHD_ERROR,
    CaptureRunResult,
    extract_serial_from_usrp_args,
    run_capture_subprocess,
)
from qpsk_src.src.runner import (
    reset_usrp_usb,
    run_grc_capture,
    run_grc_capture_with_retry,
)


def _create_fake_usb_device(
    root: Path,
    port_name: str,
    *,
    vendor: str = "2500",
    busnum: int = 1,
    devnum: int = 2,
    serial: str | None = None,
) -> Path:
    """Create a synthetic sysfs USB device directory and return its idVendor path."""
    dev_dir = root / port_name
    dev_dir.mkdir(parents=True, exist_ok=True)
    vendor_path = dev_dir / "idVendor"
    vendor_path.write_text(f"{vendor}\n", encoding="utf-8")
    (dev_dir / "busnum").write_text(f"{busnum}\n", encoding="utf-8")
    (dev_dir / "devnum").write_text(f"{devnum}\n", encoding="utf-8")
    if serial is not None:
        (dev_dir / "serial").write_text(f"{serial}\n", encoding="utf-8")
    return vendor_path


def test_reset_usrp_usb_safe_when_no_usrp():
    """When no USRP is connected, reset_usrp_usb should return False without raising errors."""
    with patch("glob.glob", return_value=[]):
        res = reset_usrp_usb()
        assert res is False


def test_reset_usrp_usb_triggers_ioctl_when_device_present(tmp_path):
    """When a device with vendor 2500 is found, ioctl USBDEVFS_RESET should be called."""
    mock_vendor = tmp_path / "idVendor"
    mock_vendor.write_text("2500\n")
    mock_bus = tmp_path / "busnum"
    mock_bus.write_text("1\n")
    mock_dev = tmp_path / "devnum"
    mock_dev.write_text("2\n")

    fake_usb_node = tmp_path / "fake_usb"
    fake_usb_node.write_bytes(b"")

    orig_open = open

    def side_effect_open(path, *args, **kwargs):
        if str(path).startswith("/dev/bus/usb"):
            return orig_open(fake_usb_node, *args, **kwargs)
        return orig_open(path, *args, **kwargs)

    with (
        patch("glob.glob", return_value=[str(mock_vendor)]),
        patch("os.path.exists", return_value=True),
        patch("builtins.open", side_effect=side_effect_open),
        patch("fcntl.ioctl") as mock_ioctl,
    ):
        res = reset_usrp_usb()
        assert res is True
        assert mock_ioctl.called


def test_run_grc_capture_synchronous_teardown():
    """Ensure process is completely waited on during teardown, leaving no zombie/unreleased state."""
    # Run a simple python one-liner that emits 2 SNR messages then sleeps
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys, time; "
            "print('message_debug :info: Message: 15.5', flush=True); "
            "print('message_debug :info: Message: 16.0', flush=True); "
            "time.sleep(10)"
        ),
    ]
    samples, device_error = run_grc_capture(cmd, num_samples=2, inactivity_timeout=0.2)
    assert len(samples) == 2
    assert samples == [15.5, 16.0]
    assert device_error is False


def test_run_grc_capture_detects_usrp_lookup_error():
    """When GRC exits with 'No devices found', it should detect the device error."""
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "print('RuntimeError: LookupError: KeyError: No devices found for -----> Empty Device Address', flush=True); "
            "sys.exit(1)"
        ),
    ]
    samples, device_error = run_grc_capture(cmd, num_samples=5, inactivity_timeout=0.2)
    assert len(samples) == 0
    assert device_error is True


def test_run_grc_capture_with_retry_recovers():
    """When attempt 1 encounters a device error, it resets USB and succeeds on attempt 2."""
    attempt = 0

    def mock_capture(command, num_samples, **kwargs):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return [], True  # Failed with device error
        return [18.2, 18.5], False  # Succeeded

    with (
        patch("qpsk_src.src.runner.run_grc_capture", side_effect=mock_capture),
        patch("qpsk_src.src.runner.reset_usrp_usb", return_value=True),
        patch("time.sleep", return_value=None),
    ):
        samples = run_grc_capture_with_retry(
            command=["dummy"],
            num_samples=2,
            max_retries=3,
            cooldown_seconds=0.01,
        )
        assert len(samples) == 2
        assert samples == [18.2, 18.5]
        assert attempt == 2


# ---------------------------------------------------------------------------
# Phase 1 Hardened Runner Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("usrp_args", "expected"),
    [
        ("serial=3187ABC", "3187ABC"),
        ("type=b200, serial=003187ABC , num_recv_frames=1024", "003187ABC"),
        ("SERIAL=abc123", "abc123"),
        ("type=b200,num_recv_frames=512", None),
        ("serial=", None),
        ("", None),
    ],
)
def test_extract_serial_from_usrp_args(usrp_args: str, expected: str | None) -> None:
    assert extract_serial_from_usrp_args(usrp_args) == expected


def test_reset_usrp_usb_refuses_broadcast_when_multiple_usrps_connected(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Hard safety invariant: never broadcast-reset multiple USRPs without selector."""
    v1 = _create_fake_usb_device(
        tmp_path, "1-1", vendor="2500", busnum=1, devnum=2, serial="TX0001"
    )
    v2 = _create_fake_usb_device(
        tmp_path, "1-2", vendor="3923", busnum=1, devnum=3, serial="RX0002"
    )

    with (
        caplog.at_level(logging.ERROR),
        patch("glob.glob", return_value=[str(v1), str(v2)]),
        patch("fcntl.ioctl") as mock_ioctl,
    ):
        res = reset_usrp_usb()

    assert res is False
    assert not mock_ioctl.called
    assert "refusing broadcast reset" in caplog.text.lower()


def test_reset_usrp_usb_targets_specific_serial_with_normalization(
    tmp_path: Path,
) -> None:
    """Targeted serial reset only touches the matching USRP and normalizes leading zeros/case."""
    v1 = _create_fake_usb_device(
        tmp_path, "1-1", vendor="2500", busnum=1, devnum=2, serial="0003187ABC"
    )
    v2 = _create_fake_usb_device(
        tmp_path, "1-2", vendor="2500", busnum=1, devnum=3, serial="9999XYZ"
    )

    fake_usb_node = tmp_path / "fake_usb"
    fake_usb_node.write_bytes(b"")
    opened_usb_paths: list[str] = []
    orig_open = open
    orig_exists = os.path.exists

    def side_effect_open(path, *args, **kwargs):
        path_str = str(path)
        if path_str.startswith("/dev/bus/usb/"):
            opened_usb_paths.append(path_str)
            return orig_open(fake_usb_node, *args, **kwargs)
        return orig_open(path, *args, **kwargs)

    def side_effect_exists(path):
        if str(path).startswith("/dev/bus/usb/"):
            return True
        return orig_exists(path)

    with (
        patch("glob.glob", return_value=[str(v1), str(v2)]),
        patch("os.path.exists", side_effect=side_effect_exists),
        patch("builtins.open", side_effect=side_effect_open),
        patch("fcntl.ioctl") as mock_ioctl,
    ):
        res = reset_usrp_usb(target_serial="3187abc")

    assert res is True
    assert mock_ioctl.call_count == 1
    assert opened_usb_paths == ["/dev/bus/usb/001/002"]


def test_reset_usrp_usb_targets_specific_usb_port_and_allow_reset_all(
    tmp_path: Path,
) -> None:
    """Targeted USB port resets only that port; allow_reset_all resets all USRPs."""
    v1 = _create_fake_usb_device(
        tmp_path, "1-4.1", vendor="2500", busnum=1, devnum=4, serial="TX111"
    )
    v2 = _create_fake_usb_device(
        tmp_path, "1-4.2", vendor="2500", busnum=1, devnum=5, serial="RX222"
    )

    fake_usb_node = tmp_path / "fake_usb"
    fake_usb_node.write_bytes(b"")
    opened_usb_paths: list[str] = []
    orig_open = open
    orig_exists = os.path.exists

    def side_effect_open(path, *args, **kwargs):
        path_str = str(path)
        if path_str.startswith("/dev/bus/usb/"):
            opened_usb_paths.append(path_str)
            return orig_open(fake_usb_node, *args, **kwargs)
        return orig_open(path, *args, **kwargs)

    def side_effect_exists(path):
        if str(path).startswith("/dev/bus/usb/"):
            return True
        return orig_exists(path)

    with (
        patch("glob.glob", return_value=[str(v1), str(v2)]),
        patch("os.path.exists", side_effect=side_effect_exists),
        patch("builtins.open", side_effect=side_effect_open),
        patch("fcntl.ioctl") as mock_ioctl,
    ):
        res_port = reset_usrp_usb(target_usb_port="1-4.2", target_serial="TX111")
        assert res_port is True
        assert mock_ioctl.call_count == 1
        assert opened_usb_paths == ["/dev/bus/usb/001/005"]

        opened_usb_paths.clear()
        mock_ioctl.reset_mock()

        res_all = reset_usrp_usb(allow_reset_all=True)
        assert res_all is True
        assert mock_ioctl.call_count == 2
        assert opened_usb_paths == ["/dev/bus/usb/001/004", "/dev/bus/usb/001/005"]


def test_run_capture_subprocess_startup_timeout_prevents_hang() -> None:
    """startup_timeout terminates silent hanging subprocesses cleanly."""
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]

    t0 = time.monotonic()
    result = run_capture_subprocess(
        cmd,
        mode="finite_burst",
        startup_timeout=0.2,
        wall_timeout=5.0,
    )
    elapsed = time.monotonic() - t0

    assert isinstance(result, CaptureRunResult)
    assert result.timed_out is True
    assert result.device_error_detected is True
    assert result.returncode != 0
    assert elapsed < 3.0


def test_run_capture_subprocess_snr_heartbeat_startup_timeout_without_samples() -> None:
    """In snr_heartbeat mode, banner logs without SNR samples still trip startup_timeout."""
    cmd = [
        sys.executable,
        "-c",
        "import time; print('[INFO] [UHD] booting...', flush=True); time.sleep(10)",
    ]

    t0 = time.monotonic()
    result = run_capture_subprocess(
        cmd,
        mode="snr_heartbeat",
        num_samples=5,
        startup_timeout=0.25,
        wall_timeout=5.0,
    )
    elapsed = time.monotonic() - t0

    assert result.timed_out is True
    assert result.snr_samples == []
    assert result.device_error_detected is True
    assert elapsed < 3.0


def test_run_capture_subprocess_counts_uhd_overflow_markers_accurately() -> None:
    """Count bare/standalone UHD O/D/U/L markers without false positives on normal words."""
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "print('Normal Output Line OK DONE', flush=True); "
            "print('O', flush=True); "
            "print('UL', flush=True); "
            "print('OD[INFO] [UHD] rx complete', flush=True); "
            "sys.stderr.write('OOOD'); "
            "sys.stderr.flush()"
        ),
    ]

    result = run_capture_subprocess(
        cmd,
        mode="finite_burst",
        startup_timeout=5.0,
        wall_timeout=10.0,
    )

    assert result.returncode == EXIT_OK
    assert result.timed_out is False
    assert result.device_error_detected is False
    # 1 ('O') + 2 ('UL') + 2 ('OD[INFO]...') + 4 ('OOOD') = 9
    assert result.uhd_overflow_markers == 9


@pytest.mark.parametrize(
    ("exit_code", "stderr_msg", "expected_device_error"),
    [
        (EXIT_OK, "capture complete", False),
        (EXIT_CLI_ERROR, "RuntimeError: UHD invalid CLI flag", False),
        (EXIT_UHD_ERROR, "uhd worker failed", True),
        (EXIT_QC_FAILED, "RuntimeError: UHD burst overflow QC failed", False),
    ],
)
def test_run_capture_subprocess_typed_exit_code_classification(
    exit_code: int,
    stderr_msg: str,
    expected_device_error: bool,
) -> None:
    """Typed exit codes classify CLI/QC/UHD outcomes unambiguously."""
    cmd = [
        sys.executable,
        "-c",
        f"import sys; print({stderr_msg!r}, file=sys.stderr, flush=True); sys.exit({exit_code})",
    ]
    result = run_capture_subprocess(
        cmd,
        mode="finite_burst",
        startup_timeout=5.0,
        wall_timeout=10.0,
    )

    assert result.returncode == exit_code
    assert result.timed_out is False
    assert result.device_error_detected is expected_device_error
    assert stderr_msg in result.output_tail


def test_run_grc_capture_with_retry_forwards_reset_target_and_cooldown() -> None:
    """Retry loop forwards target_serial/port and sleeps max(cooldown, reset_cooldown)."""
    calls = {"capture": 0}
    sleep_args: list[float] = []

    def fake_capture(command, num_samples, **kwargs):
        calls["capture"] += 1
        if calls["capture"] == 1:
            return [], True
        return [21.0], False

    fake_reset = MagicMock(return_value=True)

    with patch("time.sleep", side_effect=lambda s: sleep_args.append(s)):
        samples = run_grc_capture_with_retry(
            command=["dummy"],
            num_samples=1,
            max_retries=2,
            cooldown_seconds=1.0,
            reset_cooldown_seconds=5.0,
            target_serial="3187ABC",
            target_usb_port="1-4.2",
            allow_reset_all=False,
            capture_fn=fake_capture,
            reset_fn=fake_reset,
        )

    assert samples == [21.0]
    fake_reset.assert_called_once_with(
        target_serial="3187ABC",
        target_usb_port="1-4.2",
        allow_reset_all=False,
    )
    assert sleep_args == [5.0]


def test_legacy_main_modules_have_no_import_side_effects_and_check_move_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing legacy main wrappers must not create ./logs, and capture_single checks move failure."""
    monkeypatch.chdir(tmp_path)
    qpsk_main = importlib.reload(importlib.import_module("qpsk_src.src.main"))
    qam16_main = importlib.reload(importlib.import_module("16qam_src.src.main"))

    assert not (tmp_path / "logs").exists()

    recorded_cmds: list[list[str]] = []

    def fake_retry(command, **kwargs):
        recorded_cmds.append(list(command))
        return [18.5]

    args = SimpleNamespace(
        file_rx=str(tmp_path / "missing.complex64"),
        samp_rate_div=1,
        samp_sym=4,
        zmq_addr="tcp://0.0.0.0:18305",
        usrp_args="serial=3187ABC",
        max_sample_rate=15.0,
        gain=42.0,
        freq=650.0,
        power=-2.5,
        distance=2.5,
        osnr=20.0,
        samples=5,
        retries=1,
        cooldown=0.1,
        move=str(tmp_path / "dest"),
        grc_script="16qam_src/grc/16qam_rx_burst.py",
    )

    monkeypatch.setattr(qam16_main, "run_grc_capture_with_retry", fake_retry)
    ok = qam16_main.capture_single(args, 650e6, args.grc_script)
    # Source file does not exist -> move_output_file fails -> must return False!
    assert ok is False
    assert "--max-sample-rate" in recorded_cmds[0]
    assert "15000000.0" in recorded_cmds[0]
    assert "--gain" in recorded_cmds[0]
    assert "42.0" in recorded_cmds[0]

    recorded_cmds.clear()
    monkeypatch.setattr(qpsk_main, "run_grc_capture_with_retry", fake_retry)
    args_qpsk = SimpleNamespace(**vars(args))
    args_qpsk.grc_script = "qpsk_src/grc/qpsk_rx_burst.py"
    ok_qpsk = qpsk_main.capture_single(args_qpsk, 650e6, args_qpsk.grc_script)
    assert ok_qpsk is False
    assert "--max-sample-rate" in recorded_cmds[0]
    assert "--gain" in recorded_cmds[0]
