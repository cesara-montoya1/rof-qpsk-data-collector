"""Unit tests for the subprocess-isolated dual-backend raw USRP capture worker."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import subprocess
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

optnet_ml_dir = Path(__file__).resolve().parent.parent
if str(optnet_ml_dir) not in sys.path:
    sys.path.insert(0, str(optnet_ml_dir))

from common.acquisition import uhd_worker
from common.acquisition.uhd_worker import (
    EXIT_CLI_ERROR,
    EXIT_OK,
    EXIT_QC_FAILED,
    EXIT_UHD_ERROR,
    build_usrp_device_args,
    capture_burst,
    detect_available_backend,
    run_worker_from_args,
)


def _make_clean_burst(num_samples: int = 1024, amplitude: float = 0.25) -> np.ndarray:
    """Create a deterministic, finite, unclipped complex64 QPSK-like burst."""
    rng = np.random.default_rng(12345)
    phases = rng.integers(0, 4, size=num_samples) * (np.pi / 2.0) + (np.pi / 4.0)
    return (amplitude * np.exp(1j * phases)).astype(np.complex64)


def _make_meta(
    *,
    lo_locked: bool = True,
    uhd_overflows_warmup: int = 0,
    uhd_overflows_burst: int = 0,
    uhd_backend: str = "uhd",
    usrp_serial: str = "3187ABC",
    freq_hz: float = 650.0e6,
    samp_rate_hz: float = 61.44e6,
    gain_db: float = 40.0,
    bandwidth_hz: float = 56.0e6,
    antenna: str = "TX/RX",
) -> Dict[str, Any]:
    return {
        "uhd_backend": uhd_backend,
        "usrp_serial": usrp_serial,
        "hw": f"USRP B210 serial={usrp_serial}",
        "lo_locked": lo_locked,
        "uhd_overflows_warmup": uhd_overflows_warmup,
        "uhd_overflows_burst": uhd_overflows_burst,
        "coerced_rf": {
            "freq_hz": freq_hz,
            "samp_rate_hz": samp_rate_hz,
            "gain_db": gain_db,
            "bandwidth_hz": bandwidth_hz,
            "antenna": antenna,
        },
    }


def _base_cli_args(
    iq_path: Path,
    telemetry_path: Path,
    *,
    n_save_samples: int = 1024,
    extra: Optional[List[str]] = None,
) -> List[str]:
    argv = [
        "--freq-hz",
        "650000000",
        "--samp-rate-hz",
        "61440000",
        "--gain-db",
        "40.0",
        "--antenna",
        "TX/RX",
        "--n-skip-samples",
        "256",
        "--n-save-samples",
        str(n_save_samples),
        "--sps",
        "4",
        "--usrp-args",
        "serial=3187ABC",
        "--output-iq",
        str(iq_path),
        "--telemetry-out",
        str(telemetry_path),
    ]
    if extra:
        argv.extend(extra)
    return argv


# ---------------------------------------------------------------------------
# build_usrp_device_args
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_args", "num_recv_frames", "expected"),
    [
        ("", 1024, "num_recv_frames=1024"),
        ("   , ,  ", 1024, "num_recv_frames=1024"),
        ("serial=3187ABC", 1024, "serial=3187ABC,num_recv_frames=1024"),
        (
            "serial=3187ABC,num_recv_frames=512",
            1024,
            "serial=3187ABC,num_recv_frames=512",
        ),
        (
            " , serial=3187ABC , , type=b200 , ",
            1024,
            "serial=3187ABC,type=b200,num_recv_frames=1024",
        ),
        ("num_recv_frames=2048,", 1024, "num_recv_frames=2048"),
        ("serial=XYZ", 256, "serial=XYZ,num_recv_frames=256"),
    ],
)
def test_build_usrp_device_args(
    raw_args: str,
    num_recv_frames: int,
    expected: str,
) -> None:
    result = build_usrp_device_args(raw_args, num_recv_frames=num_recv_frames)
    assert result == expected
    assert not result.startswith(",")
    assert not result.endswith(",")
    assert ",," not in result


@pytest.mark.parametrize("bad_frames", [0, -10, True, 1.5])
def test_build_usrp_device_args_rejects_invalid_frame_count(bad_frames: Any) -> None:
    with pytest.raises(ValueError, match="num_recv_frames"):
        build_usrp_device_args("serial=3187ABC", num_recv_frames=bad_frames)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"freq_hz": True},
        {"samp_rate_hz": True},
        {"gain_db": False},
        {"bandwidth_hz": True},
        {"lo_lock_timeout_s": True},
        {"n_skip_samples": True},
        {"n_skip_samples": 1.5},
        {"n_save_samples": True},
        {"n_save_samples": 10.5},
    ],
)
def test_capture_burst_rejects_booleans_and_non_integer_sample_counts(
    bad_kwargs: Dict[str, Any],
) -> None:
    params: Dict[str, Any] = {
        "freq_hz": 650e6,
        "samp_rate_hz": 61.44e6,
        "gain_db": 40.0,
        "antenna": "TX/RX",
        "bandwidth_hz": None,
        "n_skip_samples": 0,
        "n_save_samples": 1024,
        "clock_sync": "independent",
        "backend": "auto",
        "lo_lock_timeout_s": 1.0,
    }
    params.update(bad_kwargs)
    with pytest.raises(ValueError):
        capture_burst(**params)


# ---------------------------------------------------------------------------
# detect_available_backend
# ---------------------------------------------------------------------------


def test_detect_available_backend_invalid_preference() -> None:
    with pytest.raises(ValueError, match="Invalid backend"):
        detect_available_backend("soapysdr")


def test_detect_available_backend_handles_broken_uhd_stub_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate uhd/__init__.py swallowing ImportError: `import uhd` works,
    # but `from uhd.usrp import MultiUSRP` fails.
    broken_uhd = types.ModuleType("uhd")
    fake_gr = types.ModuleType("gnuradio")
    fake_gr.blocks = types.ModuleType("gnuradio.blocks")  # type: ignore[attr-defined]
    fake_gr.gr = types.ModuleType("gnuradio.gr")  # type: ignore[attr-defined]
    fake_gr.uhd = types.ModuleType("gnuradio.uhd")  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "uhd", broken_uhd)
    monkeypatch.setitem(sys.modules, "uhd.usrp", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "gnuradio", fake_gr)
    monkeypatch.setitem(sys.modules, "gnuradio.blocks", fake_gr.blocks)
    monkeypatch.setitem(sys.modules, "gnuradio.gr", fake_gr.gr)
    monkeypatch.setitem(sys.modules, "gnuradio.uhd", fake_gr.uhd)

    assert detect_available_backend("auto") == "gr_uhd"
    assert detect_available_backend("gr_uhd") == "gr_uhd"
    with pytest.raises(RuntimeError, match="uhd"):
        detect_available_backend("uhd")


def test_detect_available_backend_prefers_python_uhd_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_uhd = types.ModuleType("uhd")
    fake_uhd_usrp = types.ModuleType("uhd.usrp")
    fake_uhd_usrp.MultiUSRP = object  # type: ignore[attr-defined]
    fake_uhd.usrp = fake_uhd_usrp  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "uhd", fake_uhd)
    monkeypatch.setitem(sys.modules, "uhd.usrp", fake_uhd_usrp)
    monkeypatch.setitem(sys.modules, "gnuradio", None)  # type: ignore[arg-type]

    assert detect_available_backend("auto") == "uhd"
    assert detect_available_backend("uhd") == "uhd"
    with pytest.raises(RuntimeError, match="gr_uhd"):
        detect_available_backend("gr_uhd")


def test_detect_available_backend_raises_when_none_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "uhd", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "uhd.usrp", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "gnuradio", None)  # type: ignore[arg-type]

    for pref in ("auto", "uhd", "gr_uhd"):
        with pytest.raises(RuntimeError):
            detect_available_backend(pref)


# ---------------------------------------------------------------------------
# run_worker_from_args with monkeypatched capture_burst
# ---------------------------------------------------------------------------


def test_worker_clean_burst_writes_atomic_iq_and_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    burst = _make_clean_burst(1024)
    meta = _make_meta(uhd_overflows_warmup=1, uhd_overflows_burst=0, lo_locked=True)
    monkeypatch.setattr(uhd_worker, "capture_burst", lambda **_: (burst, meta))

    iq_path = tmp_path / "burst.complex64"
    telemetry_path = tmp_path / "burst.meta.json"

    rc = run_worker_from_args(_base_cli_args(iq_path, telemetry_path, n_save_samples=1024))

    assert rc == EXIT_OK
    assert iq_path.is_file()
    assert iq_path.stat().st_size == 1024 * 8
    reloaded = np.fromfile(iq_path, dtype="<c8")
    assert np.array_equal(reloaded, burst)

    assert telemetry_path.is_file()
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry["schema_version"] == 1
    assert telemetry["datatype"] == "cf32_le"
    assert telemetry["signal_domain"] == "raw_iq"
    assert telemetry["capture_mode"] == "usrp_rx_raw"
    assert telemetry["sps"] == 4
    assert telemetry["clock_sync"] == "independent"
    assert telemetry["uhd_backend"] == "uhd"
    assert telemetry["usrp_serial"] == "3187ABC"
    assert telemetry["lo_locked"] is True
    assert telemetry["uhd_overflows_warmup"] == 1
    assert telemetry["uhd_overflows_burst"] == 0
    assert telemetry["qc_passed"] is True
    assert telemetry["qc_reasons"] == []
    assert telemetry["qc"]["num_samples"] == 1024
    assert telemetry["qc"]["size_bytes"] == 8192
    assert telemetry["output_iq_written"] is True
    assert telemetry["status"] == "ok"
    assert telemetry["sample_rate"] == pytest.approx(61.44e6)
    assert telemetry["frequency"] == pytest.approx(650.0e6)
    assert telemetry["datetime"].endswith("Z")
    assert telemetry["requested_rf"]["n_save_samples"] == 1024
    assert telemetry["coerced_rf"]["antenna"] == "TX/RX"

    leftover_tmps = list(tmp_path.glob("*.tmp"))
    assert leftover_tmps == []


def test_worker_burst_overflow_returns_qc_failed_without_iq(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    burst = _make_clean_burst(1024)
    meta = _make_meta(uhd_overflows_burst=2, lo_locked=True)
    monkeypatch.setattr(uhd_worker, "capture_burst", lambda **_: (burst, meta))

    iq_path = tmp_path / "overflow.complex64"
    telemetry_path = tmp_path / "overflow.meta.json"

    rc = run_worker_from_args(_base_cli_args(iq_path, telemetry_path, n_save_samples=1024))

    assert rc == EXIT_QC_FAILED
    assert not iq_path.exists()
    assert telemetry_path.is_file()

    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry["qc_passed"] is False
    assert telemetry["output_iq_written"] is False
    assert telemetry["status"] == "qc_failed"
    assert telemetry["uhd_overflows_burst"] == 2
    assert any("overflow" in reason.lower() for reason in telemetry["qc_reasons"])
    assert list(tmp_path.glob("*.tmp")) == []


def test_worker_truncated_burst_returns_qc_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short_burst = _make_clean_burst(512)
    meta = _make_meta(lo_locked=True, uhd_overflows_burst=0)
    monkeypatch.setattr(uhd_worker, "capture_burst", lambda **_: (short_burst, meta))

    iq_path = tmp_path / "truncated.complex64"
    telemetry_path = tmp_path / "truncated.meta.json"

    rc = run_worker_from_args(_base_cli_args(iq_path, telemetry_path, n_save_samples=1024))

    assert rc == EXIT_QC_FAILED
    assert not iq_path.exists()
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry["qc_passed"] is False
    assert telemetry["output_iq_written"] is False
    assert telemetry["qc"]["num_samples"] == 512
    assert any("512 != 1024" in reason for reason in telemetry["qc_reasons"])


def test_worker_clipped_burst_returns_qc_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clipped_burst = np.full(1024, 1.0 + 0.0j, dtype=np.complex64)
    meta = _make_meta(lo_locked=True, uhd_overflows_burst=0)
    monkeypatch.setattr(uhd_worker, "capture_burst", lambda **_: (clipped_burst, meta))

    iq_path = tmp_path / "clipped.complex64"
    telemetry_path = tmp_path / "clipped.meta.json"

    rc = run_worker_from_args(_base_cli_args(iq_path, telemetry_path, n_save_samples=1024))

    assert rc == EXIT_QC_FAILED
    assert not iq_path.exists()
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry["qc_passed"] is False
    assert telemetry["output_iq_written"] is False
    assert any("clipping" in reason.lower() for reason in telemetry["qc_reasons"])


def test_worker_lo_unlocked_returns_qc_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    burst = _make_clean_burst(1024)
    meta = _make_meta(lo_locked=False, uhd_overflows_burst=0)
    monkeypatch.setattr(uhd_worker, "capture_burst", lambda **_: (burst, meta))

    iq_path = tmp_path / "unlocked.complex64"
    telemetry_path = tmp_path / "unlocked.meta.json"

    rc = run_worker_from_args(_base_cli_args(iq_path, telemetry_path, n_save_samples=1024))

    assert rc == EXIT_QC_FAILED
    assert not iq_path.exists()
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry["qc_passed"] is False
    assert telemetry["lo_locked"] is False
    assert telemetry["output_iq_written"] is False
    assert "LO unlocked" in telemetry["qc_reasons"]


def test_worker_low_rms_returns_qc_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weak_burst = np.full(1024, 1e-5 + 0.0j, dtype=np.complex64)
    meta = _make_meta(lo_locked=True, uhd_overflows_burst=0)
    monkeypatch.setattr(uhd_worker, "capture_burst", lambda **_: (weak_burst, meta))

    iq_path = tmp_path / "weak.complex64"
    telemetry_path = tmp_path / "weak.meta.json"

    rc = run_worker_from_args(_base_cli_args(iq_path, telemetry_path, n_save_samples=1024))

    assert rc == EXIT_QC_FAILED
    assert not iq_path.exists()
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry["qc_passed"] is False
    assert telemetry["output_iq_written"] is False
    assert any("rms" in reason.lower() for reason in telemetry["qc_reasons"])


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("LookupError: No devices found"),
        LookupError("No USRP devices found"),
        ValueError("uhd::value_error: Invalid RX antenna 'BAD_PORT'"),
    ],
)
def test_worker_uhd_error_writes_error_telemetry_and_returns_10(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    def _raise_uhd(**_: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise exc

    monkeypatch.setattr(uhd_worker, "capture_burst", _raise_uhd)

    iq_path = tmp_path / "failed.complex64"
    telemetry_path = tmp_path / "failed.meta.json"

    rc = run_worker_from_args(_base_cli_args(iq_path, telemetry_path, n_save_samples=1024))

    assert rc == EXIT_UHD_ERROR
    assert not iq_path.exists()
    assert telemetry_path.is_file()

    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry["status"] == "uhd_error"
    assert telemetry["error"] == str(exc)
    assert telemetry["qc"] is None
    assert telemetry["qc_passed"] is False
    assert telemetry["output_iq_written"] is False
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    "bad_argv_factory",
    [
        lambda iq, tel: [],
        lambda iq, tel: [
            "--freq-hz",
            "-1",
            "--samp-rate-hz",
            "61440000",
            "--n-save-samples",
            "1024",
            "--output-iq",
            str(iq),
            "--telemetry-out",
            str(tel),
        ],
        lambda iq, tel: [
            "--freq-hz",
            "650000000",
            "--samp-rate-hz",
            "0",
            "--n-save-samples",
            "1024",
            "--output-iq",
            str(iq),
            "--telemetry-out",
            str(tel),
        ],
        lambda iq, tel: [
            "--freq-hz",
            "650000000",
            "--samp-rate-hz",
            "61440000",
            "--n-save-samples",
            "0",
            "--output-iq",
            str(iq),
            "--telemetry-out",
            str(tel),
        ],
        lambda iq, tel: [
            "--freq-hz",
            "650000000",
            "--samp-rate-hz",
            "61440000",
            "--n-skip-samples",
            "-5",
            "--n-save-samples",
            "1024",
            "--output-iq",
            str(iq),
            "--telemetry-out",
            str(tel),
        ],
        lambda iq, tel: [
            "--freq-hz",
            "650000000",
            "--samp-rate-hz",
            "61440000",
            "--n-save-samples",
            "1024",
            "--max-clipping-ratio",
            "1.5",
            "--output-iq",
            str(iq),
            "--telemetry-out",
            str(tel),
        ],
    ],
)
def test_worker_invalid_cli_args_return_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_argv_factory: Any,
) -> None:
    called = False

    def _should_not_run(**_: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        nonlocal called
        called = True
        return _make_clean_burst(16), _make_meta()

    monkeypatch.setattr(uhd_worker, "capture_burst", _should_not_run)

    iq_path = tmp_path / "cli_err.complex64"
    telemetry_path = tmp_path / "cli_err.meta.json"
    rc = run_worker_from_args(bad_argv_factory(iq_path, telemetry_path))

    assert rc == EXIT_CLI_ERROR
    assert called is False
    assert not iq_path.exists()
    assert not telemetry_path.exists()


# ---------------------------------------------------------------------------
# Fake-module tests for python-uhd and gr-uhd backends
# ---------------------------------------------------------------------------


def _install_fake_python_uhd(
    monkeypatch: pytest.MonkeyPatch,
    chunks: List[Tuple[np.ndarray, str]],
    *,
    lo_locked_seq: Optional[List[bool]] = None,
) -> Dict[str, Any]:
    """Install a lightweight in-memory fake ``uhd`` package and record calls."""
    recorded: Dict[str, Any] = {
        "dev_args": None,
        "set_time_now_called": False,
        "set_time_unknown_pps_called": False,
        "clock_source": None,
        "time_source": None,
        "stream_cmds": [],
    }
    lock_iter = iter(lo_locked_seq if lo_locked_seq is not None else [True])

    class _SensorValue:
        def __init__(self, val: bool) -> None:
            self._val = val

        def to_bool(self) -> bool:
            return self._val

    class _ErrorCode:
        none = "none"
        timeout = "timeout"
        overflow = "overflow"

    class _StreamMode:
        start_cont = "start_cont"
        stop_cont = "stop_cont"

    class _StreamCMD:
        def __init__(self, mode: str) -> None:
            self.stream_mode = mode
            self.stream_now = False

    class _RXMetadata:
        def __init__(self) -> None:
            self.error_code = _ErrorCode.none

    class _StreamArgs:
        def __init__(self, cpu: str, otw: str) -> None:
            self.cpu = cpu
            self.otw = otw
            self.channels: List[int] = []

    class _FakeStreamer:
        def __init__(self) -> None:
            self._idx = 0

        def issue_stream_cmd(self, cmd: _StreamCMD) -> None:
            recorded["stream_cmds"].append(cmd.stream_mode)

        def recv(self, buf: np.ndarray, md: _RXMetadata, timeout: float) -> int:
            assert buf.ndim == 2 and buf.shape[0] == 1
            assert buf.dtype == np.complex64
            assert timeout > 0.0
            data, err = chunks[self._idx]
            self._idx += 1
            md.error_code = err
            n = len(data)
            if n > 0:
                buf[0, :n] = data
            return n

    class _FakeMultiUSRP:
        def __init__(self, dev_args: str) -> None:
            recorded["dev_args"] = dev_args
            self._rate = 0.0
            self._freq = 0.0
            self._gain = 0.0
            self._bw = 56.0e6
            self._antenna = "TX/RX"

        def set_rx_rate(self, rate: float, ch: int) -> None:
            self._rate = rate

        def set_rx_freq(self, tune_req: Any, ch: int) -> None:
            self._freq = float(tune_req)

        def set_rx_gain(self, gain: float, ch: int) -> None:
            self._gain = gain

        def set_rx_antenna(self, ant: str, ch: int) -> None:
            self._antenna = ant

        def set_rx_bandwidth(self, bw: float, ch: int) -> None:
            self._bw = bw

        def set_time_now(self, ts: Any) -> None:
            recorded["set_time_now_called"] = True

        def set_clock_source(self, src: str) -> None:
            recorded["clock_source"] = src

        def set_time_source(self, src: str) -> None:
            recorded["time_source"] = src

        def set_time_unknown_pps(self, ts: Any) -> None:
            recorded["set_time_unknown_pps_called"] = True

        def get_rx_sensor_names(self, ch: int) -> List[str]:
            return ["lo_locked", "temp"]

        def get_rx_sensor(self, name: str, ch: int) -> _SensorValue:
            return _SensorValue(next(lock_iter, True))

        def get_rx_rate(self, ch: int) -> float:
            return self._rate

        def get_rx_freq(self, ch: int) -> float:
            return self._freq

        def get_rx_gain(self, ch: int) -> float:
            return self._gain

        def get_rx_bandwidth(self, ch: int) -> float:
            return self._bw

        def get_rx_antenna(self, ch: int) -> str:
            return self._antenna

        def get_usrp_rx_info(self, ch: int) -> Dict[str, str]:
            return {"mboard_id": "B210", "mboard_serial": "3187ABC", "rx_id": "FE-RX2"}

        def get_rx_stream(self, st_args: _StreamArgs) -> _FakeStreamer:
            assert st_args.cpu == "fc32"
            assert st_args.otw == "sc16"
            assert st_args.channels == [0]
            return _FakeStreamer()

    fake_uhd = types.ModuleType("uhd")
    fake_usrp_mod = types.ModuleType("uhd.usrp")
    fake_types_mod = types.ModuleType("uhd.types")

    fake_usrp_mod.MultiUSRP = _FakeMultiUSRP  # type: ignore[attr-defined]
    fake_usrp_mod.StreamArgs = _StreamArgs  # type: ignore[attr-defined]
    fake_types_mod.TuneRequest = float  # type: ignore[attr-defined]
    fake_types_mod.TimeSpec = float  # type: ignore[attr-defined]
    fake_types_mod.RXMetadata = _RXMetadata  # type: ignore[attr-defined]
    fake_types_mod.RXMetadataErrorCode = _ErrorCode  # type: ignore[attr-defined]
    fake_types_mod.StreamMode = _StreamMode  # type: ignore[attr-defined]
    fake_types_mod.StreamCMD = _StreamCMD  # type: ignore[attr-defined]

    fake_uhd.usrp = fake_usrp_mod  # type: ignore[attr-defined]
    fake_uhd.types = fake_types_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "uhd", fake_uhd)
    monkeypatch.setitem(sys.modules, "uhd.usrp", fake_usrp_mod)
    monkeypatch.setitem(sys.modules, "uhd.types", fake_types_mod)
    return recorded


def test_capture_via_python_uhd_skip_copy_and_overflow_accounting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream_data = (np.arange(150, dtype=np.float32) * 1e-3 + 0.1j).astype(np.complex64)
    chunks = [
        (stream_data[:40], "overflow"),  # purely in warmup (skip=60)
        (stream_data[40:100], "none"),  # straddles warmup (20) + burst (40)
        (stream_data[100:150], "overflow"),  # purely in burst (50)
    ]
    recorded = _install_fake_python_uhd(monkeypatch, chunks, lo_locked_seq=[False, True])

    burst, meta = capture_burst(
        freq_hz=650e6,
        samp_rate_hz=61.44e6,
        gain_db=38.0,
        antenna="RX2",
        bandwidth_hz=50e6,
        n_skip_samples=60,
        n_save_samples=90,
        usrp_args="serial=3187ABC",
        clock_sync="independent",
        backend="uhd",
        lo_lock_timeout_s=0.5,
    )

    assert recorded["dev_args"] == "serial=3187ABC,num_recv_frames=1024"
    assert recorded["set_time_now_called"] is True
    assert recorded["set_time_unknown_pps_called"] is False
    assert recorded["stream_cmds"] == ["start_cont", "stop_cont"]

    assert np.array_equal(burst, stream_data[60:150])
    assert meta["uhd_backend"] == "uhd"
    assert meta["usrp_serial"] == "3187ABC"
    assert meta["lo_locked"] is True
    assert meta["uhd_overflows_warmup"] == 1
    assert meta["uhd_overflows_burst"] == 1
    assert meta["coerced_rf"]["antenna"] == "RX2"
    assert meta["coerced_rf"]["bandwidth_hz"] == pytest.approx(50e6)


def test_capture_via_python_uhd_10mhz_pps_and_timeout_stops_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = np.empty(0, dtype=np.complex64)
    chunks = [(empty, "timeout"), (empty, "timeout"), (empty, "timeout")]
    recorded = _install_fake_python_uhd(monkeypatch, chunks)

    with pytest.raises(RuntimeError, match="timed out"):
        capture_burst(
            freq_hz=650e6,
            samp_rate_hz=61.44e6,
            n_skip_samples=0,
            n_save_samples=64,
            clock_sync="10mhz_pps",
            backend="uhd",
        )

    assert recorded["clock_source"] == "external"
    assert recorded["time_source"] == "external"
    assert recorded["set_time_unknown_pps_called"] is True
    assert recorded["stream_cmds"] == ["start_cont", "stop_cont"]


@pytest.mark.parametrize(
    ("n_skip_samples", "tag_keys", "expected_overflows"),
    [
        (0, ["rx_time", "rx_rate", "rx_time", "rx_time"], 2),
        (0, ["rx_time", "rx_rate"], 0),
        (32, ["rx_rate", "rx_time"], 1),
        (32, ["rx_rate"], 0),
    ],
)
def test_capture_via_gr_uhd_rx_time_tags_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
    n_skip_samples: int,
    tag_keys: List[str],
    expected_overflows: int,
) -> None:
    expected_burst = _make_clean_burst(128)
    recorded: Dict[str, Any] = {"connected": False, "ran": False}

    class _SensorValue:
        def to_bool(self) -> bool:
            return True

    class _Tag:
        def __init__(self, key: str) -> None:
            self.key = key

    class _FakeUsrpSource:
        def __init__(self, dev_args: str, stream_args: Any) -> None:
            recorded["dev_args"] = dev_args
            self._rate = 0.0
            self._freq = 0.0
            self._gain = 0.0
            self._bw = 56.0e6
            self._ant = "TX/RX"

        def set_samp_rate(self, r: float) -> None:
            self._rate = r

        def set_center_freq(self, f: float, ch: int) -> None:
            self._freq = f

        def set_gain(self, g: float, ch: int) -> None:
            self._gain = g

        def set_antenna(self, a: str, ch: int) -> None:
            self._ant = a

        def set_bandwidth(self, bw: float, ch: int) -> None:
            self._bw = bw

        def set_time_now(self, ts: Any) -> None:
            recorded["set_time_now"] = True

        def get_sensor_names(self, ch: int) -> List[str]:
            return ["lo_locked"]

        def get_sensor(self, name: str, ch: int) -> _SensorValue:
            return _SensorValue()

        def get_samp_rate(self) -> float:
            return self._rate

        def get_center_freq(self, ch: int) -> float:
            return self._freq

        def get_gain(self, ch: int) -> float:
            return self._gain

        def get_bandwidth(self, ch: int) -> float:
            return self._bw

        def get_antenna(self, ch: int) -> str:
            return self._ant

        def get_usrp_info(self, ch: int) -> Dict[str, str]:
            return {"mboard_id": "B210", "mboard_serial": "GR9999"}

    class _FakeVectorSink:
        def __init__(self, vlen: int, reserve: int) -> None:
            assert vlen == 1
            assert reserve == 128

        def data(self) -> List[complex]:
            return expected_burst.tolist()

        def tags(self) -> List[_Tag]:
            return [_Tag(key) for key in tag_keys]

    class _FakeTopBlock:
        def __init__(self, name: str) -> None:
            self.name = name

        def connect(self, *nodes: Any) -> None:
            assert len(nodes) == 4
            recorded["connected"] = True

        def run(self) -> None:
            recorded["ran"] = True

    fake_gr_pkg = types.ModuleType("gnuradio")
    fake_gr = types.ModuleType("gnuradio.gr")
    fake_blocks = types.ModuleType("gnuradio.blocks")
    fake_gr_uhd = types.ModuleType("gnuradio.uhd")

    fake_gr.sizeof_gr_complex = 8  # type: ignore[attr-defined]
    fake_gr.top_block = _FakeTopBlock  # type: ignore[attr-defined]
    fake_blocks.skiphead = lambda itemsize, n: ("skiphead", itemsize, n)  # type: ignore[attr-defined]
    fake_blocks.head = lambda itemsize, n: ("head", itemsize, n)  # type: ignore[attr-defined]
    fake_blocks.vector_sink_c = _FakeVectorSink  # type: ignore[attr-defined]
    fake_gr_uhd.usrp_source = _FakeUsrpSource  # type: ignore[attr-defined]
    fake_gr_uhd.stream_args = lambda **kw: kw  # type: ignore[attr-defined]
    fake_gr_uhd.time_spec = float  # type: ignore[attr-defined]

    fake_gr_pkg.gr = fake_gr  # type: ignore[attr-defined]
    fake_gr_pkg.blocks = fake_blocks  # type: ignore[attr-defined]
    fake_gr_pkg.uhd = fake_gr_uhd  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "uhd", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "gnuradio", fake_gr_pkg)
    monkeypatch.setitem(sys.modules, "gnuradio.gr", fake_gr)
    monkeypatch.setitem(sys.modules, "gnuradio.blocks", fake_blocks)
    monkeypatch.setitem(sys.modules, "gnuradio.uhd", fake_gr_uhd)

    burst, meta = capture_burst(
        freq_hz=900e6,
        samp_rate_hz=15.36e6,
        gain_db=35.0,
        n_skip_samples=n_skip_samples,
        n_save_samples=128,
        backend="auto",
    )

    assert recorded["connected"] is True
    assert recorded["ran"] is True
    assert recorded["set_time_now"] is True
    assert recorded["dev_args"] == "num_recv_frames=1024"
    assert np.allclose(burst, expected_burst)
    assert meta["uhd_backend"] == "gr_uhd"
    assert meta["usrp_serial"] == "GR9999"
    assert meta["lo_locked"] is True
    assert meta["uhd_overflows_burst"] == expected_overflows
    assert meta["overflow_tag_check_skipped"] is False
    assert meta["coerced_rf"]["freq_hz"] == pytest.approx(900e6)


def test_capture_via_gr_uhd_large_burst_uses_temp_file_sink_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    expected_burst = _make_clean_burst(32)
    created_paths: List[Path] = []

    class _SensorValue:
        def to_bool(self) -> bool:
            return True

    class _FakeUsrpSource:
        def __init__(self, dev_args: str, stream_args: Any) -> None:
            self._rate = 0.0
            self._freq = 0.0
            self._gain = 0.0

        def set_samp_rate(self, r: float) -> None:
            self._rate = r

        def set_center_freq(self, f: float, ch: int) -> None:
            self._freq = f

        def set_gain(self, g: float, ch: int) -> None:
            self._gain = g

        def set_antenna(self, a: str, ch: int) -> None:
            pass

        def set_time_now(self, ts: Any) -> None:
            pass

        def get_sensor_names(self, ch: int) -> List[str]:
            return ["lo_locked"]

        def get_sensor(self, name: str, ch: int) -> _SensorValue:
            return _SensorValue()

        def get_samp_rate(self) -> float:
            return self._rate

        def get_center_freq(self, ch: int) -> float:
            return self._freq

        def get_gain(self, ch: int) -> float:
            return self._gain

        def get_bandwidth(self, ch: int) -> float:
            return 56.0e6

        def get_antenna(self, ch: int) -> str:
            return "TX/RX"

        def get_usrp_info(self, ch: int) -> Dict[str, str]:
            return {"mboard_id": "B210", "mboard_serial": "GRFILE"}

    class _FakeFileSink:
        def __init__(self, itemsize: int, filename: str, append: bool) -> None:
            assert itemsize == 8
            assert append is False
            self.path = Path(filename)
            created_paths.append(self.path)
            self.closed = False

        def set_unbuffered(self, unbuffered: bool) -> None:
            assert unbuffered is False

        def close(self) -> None:
            self.closed = True

    class _FakeTopBlock:
        def __init__(self, name: str) -> None:
            self._snk: Optional[_FakeFileSink] = None

        def connect(self, *nodes: Any) -> None:
            self._snk = nodes[-1]

        def run(self) -> None:
            assert self._snk is not None
            self._snk.path.write_bytes(expected_burst.tobytes())

    fake_gr_pkg = types.ModuleType("gnuradio")
    fake_gr = types.ModuleType("gnuradio.gr")
    fake_blocks = types.ModuleType("gnuradio.blocks")
    fake_gr_uhd = types.ModuleType("gnuradio.uhd")

    fake_gr.sizeof_gr_complex = 8  # type: ignore[attr-defined]
    fake_gr.top_block = _FakeTopBlock  # type: ignore[attr-defined]
    fake_blocks.skiphead = lambda itemsize, n: ("skiphead", itemsize, n)  # type: ignore[attr-defined]
    fake_blocks.head = lambda itemsize, n: ("head", itemsize, n)  # type: ignore[attr-defined]
    fake_blocks.file_sink = _FakeFileSink  # type: ignore[attr-defined]
    fake_gr_uhd.usrp_source = _FakeUsrpSource  # type: ignore[attr-defined]
    fake_gr_uhd.stream_args = lambda **kw: kw  # type: ignore[attr-defined]
    fake_gr_uhd.time_spec = float  # type: ignore[attr-defined]

    fake_gr_pkg.gr = fake_gr  # type: ignore[attr-defined]
    fake_gr_pkg.blocks = fake_blocks  # type: ignore[attr-defined]
    fake_gr_pkg.uhd = fake_gr_uhd  # type: ignore[attr-defined]

    monkeypatch.setattr(uhd_worker, "_GR_UHD_MAX_RAM_BYTES", 64)
    monkeypatch.setitem(sys.modules, "uhd", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "gnuradio", fake_gr_pkg)
    monkeypatch.setitem(sys.modules, "gnuradio.gr", fake_gr)
    monkeypatch.setitem(sys.modules, "gnuradio.blocks", fake_blocks)
    monkeypatch.setitem(sys.modules, "gnuradio.uhd", fake_gr_uhd)

    with caplog.at_level(logging.WARNING, logger=uhd_worker.logger.name):
        burst, meta = capture_burst(
            freq_hz=650e6,
            samp_rate_hz=15.36e6,
            n_skip_samples=0,
            n_save_samples=32,
            backend="gr_uhd",
        )

    assert np.array_equal(burst, expected_burst)
    assert meta["uhd_backend"] == "gr_uhd"
    assert meta["usrp_serial"] == "GRFILE"
    assert meta["overflow_tag_check_skipped"] is True
    assert any(
        "overflow tag check skipped" in record.message
        and "runner.py" in record.message
        for record in caplog.records
    )
    assert len(created_paths) == 1
    assert not created_paths[0].exists()


# ---------------------------------------------------------------------------
# Subprocess invocation parity: direct script vs python -m
# ---------------------------------------------------------------------------


def test_worker_direct_script_and_module_cli_invocation(tmp_path: Path) -> None:
    worker_script = optnet_ml_dir / "common" / "acquisition" / "uhd_worker.py"

    # Direct script invocation from an unrelated working directory
    direct_help = subprocess.run(
        [sys.executable, str(worker_script), "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert direct_help.returncode == EXIT_OK
    assert "--freq-hz" in direct_help.stdout

    # Direct script invocation with invalid CLI argument returns EXIT_CLI_ERROR (2)
    direct_bad = subprocess.run(
        [
            sys.executable,
            str(worker_script),
            "--freq-hz",
            "-1",
            "--samp-rate-hz",
            "61440000",
            "--n-save-samples",
            "1024",
            "--output-iq",
            str(tmp_path / "x.complex64"),
            "--telemetry-out",
            str(tmp_path / "x.meta.json"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert direct_bad.returncode == EXIT_CLI_ERROR

    # Module invocation from repository root
    module_help = subprocess.run(
        [sys.executable, "-m", "common.acquisition.uhd_worker", "--help"],
        cwd=str(optnet_ml_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert module_help.returncode == EXIT_OK
    assert "--telemetry-out" in module_help.stdout
