"""Unit tests for the unified acquisition CLI (common.acquisition.cli)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from common.acquisition import cli
from common.acquisition.campaign import (
    AUTO_INVENTORY_END,
    AUTO_INVENTORY_START,
    DEFAULT_CAMPAIGN_FILENAME,
    append_capture_jsonl,
    load_campaign_config,
)
from common.runner import (
    EXIT_CLI_ERROR,
    EXIT_OK,
    EXIT_QC_FAILED,
    EXIT_UHD_ERROR,
    CaptureRunResult,
)


def _flag_value(cmd: List[str], flag: str) -> str:
    """Extract the value immediately following ``flag`` in a CLI argv list."""
    idx = cmd.index(flag)
    return cmd[idx + 1]


def _write_fake_worker_outputs(
    cmd: List[str],
    *,
    rms_dbfs: float = -18.5,
    clipping_fraction: float = 0.0005,
    uhd_overflows_burst: int = 0,
    lo_locked: bool = True,
) -> tuple[Path, Path]:
    """Simulate a successful uhd_worker.py run by writing .complex64 and .meta.json."""
    iq_path = Path(_flag_value(cmd, "--output-iq"))
    meta_path = Path(_flag_value(cmd, "--telemetry-out"))
    n_save = int(_flag_value(cmd, "--n-save-samples"))
    freq_hz = float(_flag_value(cmd, "--freq-hz"))
    samp_rate_hz = float(_flag_value(cmd, "--samp-rate-hz"))

    iq_path.parent.mkdir(parents=True, exist_ok=True)
    # Write a tiny valid complex64 payload to keep tests fast
    sample_payload = np.full(min(n_save, 16), 0.1 + 0.1j, dtype="<c8")
    iq_path.write_bytes(sample_payload.tobytes())

    telemetry: Dict[str, Any] = {
        "schema_version": 1,
        "datatype": "cf32_le",
        "sample_rate": samp_rate_hz,
        "frequency": freq_hz,
        "datetime": "2026-11-22T02:00:00Z",
        "hw": "USRP B210 serial=3187ABC",
        "capture_mode": _flag_value(cmd, "--capture-mode"),
        "signal_domain": "raw_iq",
        "sps": int(_flag_value(cmd, "--sps")),
        "clock_sync": _flag_value(cmd, "--clock-sync"),
        "uhd_backend": "uhd",
        "usrp_serial": "3187ABC",
        "lo_locked": lo_locked,
        "uhd_overflows_warmup": 0,
        "uhd_overflows_burst": uhd_overflows_burst,
        "qc": {
            "num_samples": n_save,
            "size_bytes": n_save * 8,
            "burst_sha256": "deadbeef" * 8,
            "rms_linear": 0.12,
            "rms_dbfs": rms_dbfs,
            "dc_offset_i": 0.0,
            "dc_offset_q": 0.0,
            "peak_abs": 0.2,
            "clipping_fraction": clipping_fraction,
            "is_finite": True,
        },
        "qc_passed": True,
        "qc_reasons": [],
        "output_iq_written": True,
        "status": "ok",
    }
    meta_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    return iq_path, meta_path


def test_init_campaign_creates_valid_toml_and_supports_overwrite(
    tmp_path: Path,
) -> None:
    campaign_dir = tmp_path / "exp_uspl_16qam"
    cli.main(
        [
            "init-campaign",
            "-d",
            str(campaign_dir),
            "--technology",
            "rof_16qam",
            "--optical-source",
            "uspl",
            "--operator",
            "cesar",
            "--objective",
            "USPL 16-QAM sweep",
        ]
    )

    toml_path = campaign_dir / DEFAULT_CAMPAIGN_FILENAME
    assert toml_path.is_file()
    cfg = load_campaign_config(toml_path)
    assert cfg.experiment.technology == "rof_16qam"
    assert cfg.experiment.optical_source == "uspl"
    assert cfg.experiment.optical_noise_metric == "otnr"
    assert cfg.experiment.operator == "cesar"
    assert cfg.experiment.objective == "USPL 16-QAM sweep"
    assert cfg.tx_reference.path == "16qam_src/data/tx.txt"

    with pytest.raises(FileExistsError):
        cli.main(["init-campaign", "-d", str(campaign_dir)])

    cli.main(
        [
            "init-campaign",
            "-d",
            str(campaign_dir),
            "--technology",
            "rof_qpsk",
            "--optical-source",
            "dfb",
            "--tx-ref",
            "custom_tx.txt",
            "--overwrite",
        ]
    )
    cfg2 = load_campaign_config(toml_path)
    assert cfg2.experiment.technology == "rof_qpsk"
    assert cfg2.experiment.optical_source == "dfb"
    assert cfg2.experiment.optical_noise_metric == "osnr"
    assert cfg2.tx_reference.path == "custom_tx.txt"


def test_capture_raw_with_experiment_toml_defaults_enriches_meta_logs_jsonl_and_syncs_readme(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    campaign_dir = tmp_path / "campaign_toml"
    campaign_dir.mkdir()

    tx_ref = campaign_dir / "tx_ref.txt"
    tx_ref.write_text("01011001\n", encoding="utf-8")
    expected_tx_sha = hashlib.sha256(tx_ref.read_bytes()).hexdigest()

    (campaign_dir / DEFAULT_CAMPAIGN_FILENAME).write_text(
        (
            "schema_version = 1\n\n"
            "[experiment]\n"
            'name = "campaign_toml"\n'
            'technology = "rof_16qam"\n'
            'optical_source = "uspl"\n'
            'capture_mode = "usrp_rx_raw"\n'
            'optical_noise_metric = "otnr"\n'
            'operator = "cesar"\n\n'
            "[rf_usrp]\n"
            'rx_usrp_serial = "3187ABC"\n'
            'rx_usb_port = "1-4.2"\n'
            "center_freq_mhz = 700.0\n"
            "max_sample_rate_mhz = 61.44\n"
            "samp_rate_div = 2\n"
            "samp_sym = 4\n"
            "rx_gain_db = 42.5\n"
            'antenna = "RX2"\n'
            'clock_sync = "10mhz_pps"\n\n'
            "[tx_reference]\n"
            'path = "tx_ref.txt"\n'
            'sequence_type = "prbs17"\n\n'
            "[notes]\n"
            "power_dbm = -1.5\n"
        ),
        encoding="utf-8",
    )

    recorded_cmds: List[List[str]] = []

    def fake_run_capture(command, *, mode, startup_timeout, wall_timeout):
        assert mode == "finite_burst"
        cmd_list = list(command)
        recorded_cmds.append(cmd_list)
        _write_fake_worker_outputs(cmd_list, rms_dbfs=-19.25, clipping_fraction=0.0002)
        return CaptureRunResult(
            returncode=EXIT_OK,
            snr_samples=[],
            device_error_detected=False,
            timed_out=False,
            uhd_overflow_markers=1,
            output_tail="",
        )

    monkeypatch.setattr(cli, "run_capture_subprocess", fake_run_capture)
    monkeypatch.setattr(
        cli,
        "get_git_provenance",
        lambda: {"git_commit": "abc123456789", "git_dirty": False},
    )

    cli.main(
        [
            "capture-raw",
            "-c",
            str(campaign_dir),
            "--distance",
            "2.5",
            "--osnr",
            "19.25",
            "--uhd-python",
            sys.executable,
            "--sync-readme",
        ]
    )

    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert cmd[0] == sys.executable
    assert cmd[1].endswith("uhd_worker.py")
    assert float(_flag_value(cmd, "--freq-hz")) == pytest.approx(700e6)
    assert float(_flag_value(cmd, "--samp-rate-hz")) == pytest.approx(30.72e6)
    assert float(_flag_value(cmd, "--gain-db")) == pytest.approx(42.5)
    assert _flag_value(cmd, "--antenna") == "RX2"
    assert _flag_value(cmd, "--usrp-args") == "serial=3187ABC"
    assert _flag_value(cmd, "--clock-sync") == "10mhz_pps"
    assert int(_flag_value(cmd, "--n-skip-samples")) == 655360 * 4
    assert int(_flag_value(cmd, "--n-save-samples")) == 327680 * 4
    assert int(_flag_value(cmd, "--sps")) == 4

    dist_dir = campaign_dir / "2p5km"
    iq_files = list(dist_dir.glob("*.complex64"))
    assert len(iq_files) == 1
    iq_file = iq_files[0]
    assert "rof_-1p5dBm_2p5km_otnr19p25dB_700mhz_30p72mbps_rep001_" in iq_file.name

    meta_file = iq_file.with_suffix(".meta.json")
    assert meta_file.is_file()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["setpoint"] == {
        "distance_km": 2.5,
        "optical_noise_db": 19.25,
        "optical_noise_metric": "otnr",
        "power_dbm": -1.5,
        "technology": "rof_16qam",
    }
    assert meta["retries"] == 0
    assert meta["usb_reset_used"] is False
    assert meta["runner_stderr_overflows"] == 1
    assert meta["tx_ref_sha256"] == expected_tx_sha
    assert meta["git_commit"] == "abc123456789"
    assert meta["lo_locked"] is True

    jsonl_path = dist_dir / "captures.jsonl"
    assert jsonl_path.is_file()
    lines = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 1
    assert lines[0]["filename"] == iq_file.name
    assert lines[0]["optical_noise_db"] == pytest.approx(19.25)
    assert lines[0]["rms_dbfs"] == pytest.approx(-19.25)
    assert lines[0]["runner_stderr_overflows"] == 1
    assert lines[0]["tx_ref_sha256"] == expected_tx_sha
    assert lines[0]["git_commit"] == "abc123456789"

    assert (campaign_dir / ".campaign_snapshot.json").is_file()
    readme_path = campaign_dir / "README.md"
    assert readme_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "2p5km" in readme_text
    assert "19.25" in readme_text

    stdout = capsys.readouterr().out
    assert "[OK]" in stdout
    assert "RMS=-19.25 dBFS" in stdout
    assert "LO=LOCKED" in stdout


def test_capture_raw_zero_config_adhoc_output_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "adhoc_out"
    recorded_cmds: List[List[str]] = []

    def fake_run_capture(command, *, mode, startup_timeout, wall_timeout):
        cmd_list = list(command)
        recorded_cmds.append(cmd_list)
        _write_fake_worker_outputs(cmd_list)
        return CaptureRunResult(
            returncode=EXIT_OK,
            snr_samples=[],
            device_error_detected=False,
            timed_out=False,
            uhd_overflow_markers=0,
            output_tail="",
        )

    monkeypatch.setattr(cli, "run_capture_subprocess", fake_run_capture)

    cli.main(
        [
            "capture-raw",
            "-o",
            str(out_dir),
            "--distance",
            "0",
            "--optical-noise",
            "24.5",
            "--power",
            "-3.5",
            "--bandwidth",
            "40.0",
            "--n-skip-symbols",
            "100",
            "--n-save-symbols",
            "256",
            "--repeat",
            "2",
            "--cooldown",
            "0.0",
            "--uhd-python",
            sys.executable,
        ]
    )

    assert len(recorded_cmds) == 2
    assert float(_flag_value(recorded_cmds[0], "--bandwidth-hz")) == pytest.approx(40e6)
    assert int(_flag_value(recorded_cmds[0], "--n-skip-samples")) == 400
    assert int(_flag_value(recorded_cmds[0], "--n-save-samples")) == 1024

    iq_files = sorted(out_dir.glob("*.complex64"))
    assert len(iq_files) == 2
    assert "_rep001_" in iq_files[0].name
    assert "_rep002_" in iq_files[1].name
    assert not (out_dir / DEFAULT_CAMPAIGN_FILENAME).exists()

    jsonl_lines = [
        json.loads(line)
        for line in (out_dir / "captures.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_lines) == 2


def test_capture_raw_exit_2_aborts_immediately_without_retry_or_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"run": 0}

    def fake_run_capture(command, *, mode, startup_timeout, wall_timeout):
        calls["run"] += 1
        return CaptureRunResult(
            returncode=EXIT_CLI_ERROR,
            snr_samples=[],
            device_error_detected=False,
            timed_out=False,
            uhd_overflow_markers=0,
            output_tail="uhd_worker: invalid CLI arguments",
        )

    mock_reset = MagicMock(return_value=True)
    monkeypatch.setattr(cli, "run_capture_subprocess", fake_run_capture)
    monkeypatch.setattr(cli, "reset_usrp_usb", mock_reset)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "capture-raw",
                "-o",
                str(tmp_path / "out"),
                "--distance",
                "0",
                "--osnr",
                "20",
                "--retries",
                "3",
                "--cooldown",
                "0",
                "--uhd-python",
                sys.executable,
            ]
        )

    assert exc_info.value.code == EXIT_CLI_ERROR
    assert calls["run"] == 1
    assert not mock_reset.called


def test_capture_raw_exit_11_retries_without_usb_reset_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "qc_retry"
    calls = {"run": 0}
    sleeps: List[float] = []

    def fake_run_capture(command, *, mode, startup_timeout, wall_timeout):
        calls["run"] += 1
        cmd_list = list(command)
        if calls["run"] == 1:
            meta_path = Path(_flag_value(cmd_list, "--telemetry-out"))
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(
                json.dumps(
                    {
                        "status": "qc_failed",
                        "qc_passed": False,
                        "qc_reasons": ["UHD overflows in burst (1 > 0)"],
                    }
                ),
                encoding="utf-8",
            )
            return CaptureRunResult(
                returncode=EXIT_QC_FAILED,
                snr_samples=[],
                device_error_detected=False,
                timed_out=False,
                uhd_overflow_markers=1,
                output_tail="",
            )
        _write_fake_worker_outputs(cmd_list)
        return CaptureRunResult(
            returncode=EXIT_OK,
            snr_samples=[],
            device_error_detected=False,
            timed_out=False,
            uhd_overflow_markers=0,
            output_tail="",
        )

    mock_reset = MagicMock(return_value=True)
    monkeypatch.setattr(cli, "run_capture_subprocess", fake_run_capture)
    monkeypatch.setattr(cli, "reset_usrp_usb", mock_reset)
    monkeypatch.setattr(cli.time, "sleep", lambda s: sleeps.append(s))

    cli.main(
        [
            "capture-raw",
            "-o",
            str(out_dir),
            "--distance",
            "0",
            "--osnr",
            "18",
            "--retries",
            "3",
            "--cooldown",
            "0.25",
            "--reset-cooldown",
            "5.0",
            "--uhd-python",
            sys.executable,
        ]
    )

    assert calls["run"] == 2
    assert not mock_reset.called
    assert sleeps == [0.25]

    meta_files = list(out_dir.glob("*.meta.json"))
    assert len(meta_files) == 1
    meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert meta["retries"] == 1
    assert meta["usb_reset_used"] is False


def test_capture_raw_exit_10_retries_with_scoped_usb_reset_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "uhd_retry"
    calls = {"run": 0}
    sleeps: List[float] = []

    def fake_run_capture(command, *, mode, startup_timeout, wall_timeout):
        calls["run"] += 1
        cmd_list = list(command)
        if calls["run"] == 1:
            return CaptureRunResult(
                returncode=EXIT_UHD_ERROR,
                snr_samples=[],
                device_error_detected=True,
                timed_out=False,
                uhd_overflow_markers=0,
                output_tail="LookupError: No devices found",
            )
        _write_fake_worker_outputs(cmd_list)
        return CaptureRunResult(
            returncode=EXIT_OK,
            snr_samples=[],
            device_error_detected=False,
            timed_out=False,
            uhd_overflow_markers=0,
            output_tail="",
        )

    mock_reset = MagicMock(return_value=True)
    monkeypatch.setattr(cli, "run_capture_subprocess", fake_run_capture)
    monkeypatch.setattr(cli, "reset_usrp_usb", mock_reset)
    monkeypatch.setattr(cli.time, "sleep", lambda s: sleeps.append(s))

    cli.main(
        [
            "capture-raw",
            "-o",
            str(out_dir),
            "--distance",
            "10",
            "--osnr",
            "21.0",
            "--usrp-args",
            "type=b200,serial=3187RX",
            "--rx-usb-port",
            "1-4.2",
            "--retries",
            "3",
            "--cooldown",
            "0.5",
            "--reset-cooldown",
            "4.5",
            "--uhd-python",
            sys.executable,
        ]
    )

    assert calls["run"] == 2
    mock_reset.assert_called_once_with(
        target_serial="3187RX",
        target_usb_port="1-4.2",
        allow_reset_all=False,
    )
    assert sleeps == [4.5]

    meta_files = list(out_dir.glob("*.meta.json"))
    assert len(meta_files) == 1
    meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert meta["retries"] == 1
    assert meta["usb_reset_used"] is True


def test_capture_raw_exits_nonzero_when_all_retries_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "exhausted"
    calls = {"run": 0}

    def fake_run_capture(command, *, mode, startup_timeout, wall_timeout):
        calls["run"] += 1
        return CaptureRunResult(
            returncode=EXIT_QC_FAILED,
            snr_samples=[],
            device_error_detected=False,
            timed_out=False,
            uhd_overflow_markers=2,
            output_tail="",
        )

    mock_reset = MagicMock(return_value=True)
    monkeypatch.setattr(cli, "run_capture_subprocess", fake_run_capture)
    monkeypatch.setattr(cli, "reset_usrp_usb", mock_reset)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "capture-raw",
                "-o",
                str(out_dir),
                "--distance",
                "0",
                "--osnr",
                "15",
                "--retries",
                "2",
                "--cooldown",
                "0.0",
                "--uhd-python",
                sys.executable,
            ]
        )

    assert exc_info.value.code == 1
    assert calls["run"] == 2
    assert not mock_reset.called
    assert not (out_dir / "captures.jsonl").exists()


def test_sync_readme_subcommand_preserves_manual_notes(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "readme_sync_test"
    cli.main(["init-campaign", "-d", str(campaign_dir)])

    readme_path = campaign_dir / "README.md"
    readme_path.write_text("# Custom Title\n\nManual bench observations.\n", encoding="utf-8")

    append_capture_jsonl(
        campaign_dir / "0km" / "captures.jsonl",
        {
            "filename": "rof_0dBm_0km_osnr22p00dB_650mhz_30p72mbps_rep001_20261122T020000Z.complex64",
            "optical_noise_db": 22.0,
            "uhd_overflows_burst": 0,
            "lo_locked": True,
            "clipping_fraction": 0.0,
            "rms_dbfs": -20.5,
        },
    )

    cli.main(["sync-readme", "-d", str(campaign_dir)])

    content = readme_path.read_text(encoding="utf-8")
    assert "Manual bench observations." in content
    assert AUTO_INVENTORY_START in content
    assert AUTO_INVENTORY_END in content
    assert "`0km`" in content
    assert "22.00" in content
    assert "-20.50" in content


def test_resolve_uhd_python_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTNET_UHD_PYTHON", "/env/python3")
    assert cli.resolve_uhd_python(explicit="/explicit/python3") == "/explicit/python3"
    assert cli.resolve_uhd_python(explicit=None) == "/env/python3"

    monkeypatch.delenv("OPTNET_UHD_PYTHON", raising=False)
    monkeypatch.setattr(
        cli,
        "_probe_python_for_backend",
        lambda py, backend: py == "/usr/bin/python3",
    )
    monkeypatch.setattr(cli.os.path, "exists", lambda p: p == "/usr/bin/python3")
    if sys.executable != "/usr/bin/python3":
        assert cli.resolve_uhd_python(explicit=None, backend="auto") == "/usr/bin/python3"

    monkeypatch.setattr(cli, "_probe_python_for_backend", lambda py, backend: False)
    assert cli.resolve_uhd_python(explicit=None, backend="auto") == sys.executable
