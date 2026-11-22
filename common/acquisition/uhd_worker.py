"""Subprocess-isolated dual-backend raw USRP I/Q capture worker.

Designed to be invoked either as a module (``python3 -m common.acquisition.uhd_worker``)
or directly as a standalone script (``python3 /path/to/common/acquisition/uhd_worker.py``)
under a system Python interpreter providing ``uhd`` and/or ``gnuradio.uhd``.
All UHD and GNU Radio imports are strictly lazy so this module imports cleanly
in environments without SDR bindings installed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from common.acquisition.qc import compute_burst_qc, evaluate_qc_thresholds
else:
    from .qc import compute_burst_qc, evaluate_qc_thresholds

logger = logging.getLogger(__name__)

# Typed worker exit codes for orchestrator retry/recovery dispatch.
EXIT_OK = 0
EXIT_CLI_ERROR = 2
EXIT_UHD_ERROR = 10
EXIT_QC_FAILED = 11

TELEMETRY_SCHEMA_VERSION = 1
_DEFAULT_NUM_RECV_FRAMES = 1024
_UHD_CHUNK_SAMPLES = 262144
_GR_UHD_MAX_RAM_BYTES = 256 * 1024 * 1024  # 256 MiB
_MAX_CONSECUTIVE_TIMEOUTS = 3
_MAX_CONSECUTIVE_EMPTY_READS = 10
_VALID_BACKENDS = ("auto", "uhd", "gr_uhd")
_VALID_CLOCK_SYNCS = ("independent", "10mhz_pps")


def build_usrp_device_args(
    usrp_args: str,
    num_recv_frames: int = _DEFAULT_NUM_RECV_FRAMES,
) -> str:
    """Normalize USRP device argument strings and ensure ``num_recv_frames`` is set.

    Splits ``usrp_args`` on commas, strips surrounding whitespace and empty tokens
    (never emitting leading, trailing, or consecutive commas), and appends
    ``num_recv_frames=<num_recv_frames>`` only when no token already starts with
    ``"num_recv_frames="``.

    Args:
        usrp_args: Comma-separated UHD device argument string (may be empty).
        num_recv_frames: Default USB/network receive ring buffer frame count.

    Returns:
        Normalized comma-separated UHD device argument string.

    Raises:
        ValueError: If ``num_recv_frames`` is not a positive integer.
    """
    if (
        isinstance(num_recv_frames, bool)
        or not isinstance(num_recv_frames, int)
        or num_recv_frames <= 0
    ):
        raise ValueError(
            f"num_recv_frames must be a positive integer, got {num_recv_frames!r}"
        )

    tokens = [tok.strip() for tok in (usrp_args or "").split(",") if tok.strip()]
    if not any(tok.startswith("num_recv_frames=") for tok in tokens):
        tokens.append(f"num_recv_frames={num_recv_frames}")
    return ",".join(tokens)


def detect_available_backend(preferred: str = "auto") -> str:
    """Detect and validate an importable USRP capture backend.

    Args:
        preferred: Requested backend (``"auto"``, ``"uhd"``, or ``"gr_uhd"``).

    Returns:
        Resolved backend name (``"uhd"`` or ``"gr_uhd"``).

    Raises:
        ValueError: If ``preferred`` is not one of ``("auto", "uhd", "gr_uhd")``.
        RuntimeError: If no requested backend can be imported cleanly.
    """
    if preferred not in _VALID_BACKENDS:
        raise ValueError(
            f"Invalid backend {preferred!r}; expected one of {_VALID_BACKENDS}"
        )

    errors: List[str] = []

    if preferred in ("auto", "uhd"):
        try:
            from uhd.usrp import MultiUSRP  # type: ignore[import-not-found]

            if MultiUSRP is not None:
                return "uhd"
            errors.append("uhd: uhd.usrp.MultiUSRP is None")
        except (ImportError, AttributeError, OSError) as exc:
            errors.append(f"uhd: {exc}")
            if preferred == "uhd":
                raise RuntimeError(
                    f"Requested backend 'uhd' is unavailable: {exc}"
                ) from exc

    if preferred in ("auto", "gr_uhd"):
        try:
            from gnuradio import blocks, gr, uhd  # type: ignore[import-not-found]

            if blocks is not None and gr is not None and uhd is not None:
                return "gr_uhd"
            errors.append("gr_uhd: gnuradio.blocks/gr/uhd imported as None")
        except (ImportError, AttributeError, OSError) as exc:
            errors.append(f"gr_uhd: {exc}")
            if preferred == "gr_uhd":
                raise RuntimeError(
                    f"Requested backend 'gr_uhd' is unavailable: {exc}"
                ) from exc

    raise RuntimeError(
        f"No USRP capture backend is importable for preferred={preferred!r} "
        f"({'; '.join(errors)})"
    )


def _sensor_to_bool(sensor_value: Any) -> bool:
    """Extract boolean value from a UHD ``SensorValue`` or boolean-like object."""
    if hasattr(sensor_value, "to_bool"):
        return bool(sensor_value.to_bool())
    return bool(sensor_value)


def _poll_lo_locked(
    get_sensor_names: Callable[[], Sequence[str]],
    read_lo_sensor: Callable[[], Any],
    timeout_s: float,
) -> bool:
    """Poll the RX ``lo_locked`` sensor until locked or timeout expires."""
    sensor_names = [str(name) for name in get_sensor_names()]
    if "lo_locked" not in sensor_names:
        return True

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        if _sensor_to_bool(read_lo_sensor()):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        time.sleep(min(0.01, remaining))


def _format_hw_description(usrp_info: Mapping[str, Any]) -> str:
    """Format a concise SigMF ``hw`` description from UHD RX info."""
    parts: List[str] = []
    mboard_id = str(usrp_info.get("mboard_id", "")).strip()
    rx_id = str(usrp_info.get("rx_id", "")).strip()
    mboard_serial = str(usrp_info.get("mboard_serial", "")).strip()
    if mboard_id:
        parts.append(f"USRP {mboard_id}")
    if rx_id:
        parts.append(f"RX={rx_id}")
    if mboard_serial:
        parts.append(f"serial={mboard_serial}")
    return " ".join(parts) if parts else "USRP"


def _tag_key_name(tag_key: Any) -> str:
    """Convert a GNU Radio PMT tag key (or plain string) to its string name."""
    if isinstance(tag_key, str):
        return tag_key
    try:
        import pmt  # type: ignore[import-not-found]

        return str(pmt.symbol_to_string(tag_key))
    except Exception:
        return str(tag_key)


def _is_real_number(value: Any) -> bool:
    """Return True if ``value`` is an int or float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_capture_params(
    freq_hz: float,
    samp_rate_hz: float,
    gain_db: float,
    antenna: str,
    bandwidth_hz: Optional[float],
    n_skip_samples: int,
    n_save_samples: int,
    clock_sync: str,
    backend: str,
    lo_lock_timeout_s: float,
) -> None:
    """Validate numerical and enum arguments passed to ``capture_burst``."""
    if not (_is_real_number(freq_hz) and math.isfinite(freq_hz) and freq_hz > 0.0):
        raise ValueError(f"freq_hz must be finite and > 0, got {freq_hz!r}")
    if not (
        _is_real_number(samp_rate_hz)
        and math.isfinite(samp_rate_hz)
        and samp_rate_hz > 0.0
    ):
        raise ValueError(f"samp_rate_hz must be finite and > 0, got {samp_rate_hz!r}")
    if not (_is_real_number(gain_db) and math.isfinite(gain_db)):
        raise ValueError(f"gain_db must be finite, got {gain_db!r}")
    if not isinstance(antenna, str) or not antenna.strip():
        raise ValueError(f"antenna must be a non-empty string, got {antenna!r}")
    if bandwidth_hz is not None and not (
        _is_real_number(bandwidth_hz)
        and math.isfinite(bandwidth_hz)
        and bandwidth_hz > 0.0
    ):
        raise ValueError(
            f"bandwidth_hz must be finite and > 0 when set, got {bandwidth_hz!r}"
        )
    if (
        isinstance(n_skip_samples, bool)
        or not isinstance(n_skip_samples, int)
        or n_skip_samples < 0
    ):
        raise ValueError(
            f"n_skip_samples must be an integer >= 0, got {n_skip_samples!r}"
        )
    if (
        isinstance(n_save_samples, bool)
        or not isinstance(n_save_samples, int)
        or n_save_samples <= 0
    ):
        raise ValueError(
            f"n_save_samples must be an integer > 0, got {n_save_samples!r}"
        )
    if clock_sync not in _VALID_CLOCK_SYNCS:
        raise ValueError(
            f"Invalid clock_sync {clock_sync!r}; expected one of {_VALID_CLOCK_SYNCS}"
        )
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"Invalid backend {backend!r}; expected one of {_VALID_BACKENDS}"
        )
    if not (
        _is_real_number(lo_lock_timeout_s)
        and math.isfinite(lo_lock_timeout_s)
        and lo_lock_timeout_s >= 0.0
    ):
        raise ValueError(
            f"lo_lock_timeout_s must be finite and >= 0, got {lo_lock_timeout_s!r}"
        )


def _capture_via_python_uhd(
    freq_hz: float,
    samp_rate_hz: float,
    gain_db: float,
    antenna: str,
    bandwidth_hz: Optional[float],
    n_skip_samples: int,
    n_save_samples: int,
    usrp_args: str,
    clock_sync: str,
    lo_lock_timeout_s: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Capture a raw complex64 burst directly via the ``python-uhd`` streaming API."""
    import uhd  # type: ignore[import-not-found]
    from uhd.usrp import MultiUSRP  # type: ignore[import-not-found]

    dev_args = build_usrp_device_args(usrp_args)
    usrp = MultiUSRP(dev_args)

    usrp.set_rx_rate(float(samp_rate_hz), 0)

    tune_req_cls = getattr(getattr(uhd, "types", None), "TuneRequest", None)
    if tune_req_cls is not None:
        tune_req = tune_req_cls(float(freq_hz))
    else:
        tune_req = uhd.libpyuhd.types.tune_request(float(freq_hz))
    usrp.set_rx_freq(tune_req, 0)

    usrp.set_rx_gain(float(gain_db), 0)
    usrp.set_rx_antenna(antenna, 0)
    if bandwidth_hz is not None:
        usrp.set_rx_bandwidth(float(bandwidth_hz), 0)

    if clock_sync == "independent":
        usrp.set_time_now(uhd.types.TimeSpec(0.0))
    elif clock_sync == "10mhz_pps":
        usrp.set_clock_source("external")
        usrp.set_time_source("external")
        usrp.set_time_unknown_pps(uhd.types.TimeSpec(0.0))

    lo_locked = _poll_lo_locked(
        get_sensor_names=lambda: usrp.get_rx_sensor_names(0),
        read_lo_sensor=lambda: usrp.get_rx_sensor("lo_locked", 0),
        timeout_s=lo_lock_timeout_s,
    )

    actual_samp_rate = float(usrp.get_rx_rate(0))
    actual_freq = float(usrp.get_rx_freq(0))
    actual_gain = float(usrp.get_rx_gain(0))
    actual_bw = float(usrp.get_rx_bandwidth(0))
    actual_antenna = str(usrp.get_rx_antenna(0))
    raw_info = usrp.get_usrp_rx_info(0)
    usrp_info = dict(raw_info) if raw_info is not None else {}
    usrp_serial = str(usrp_info.get("mboard_serial", ""))

    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    st_args.channels = [0]
    rx_stream = usrp.get_rx_stream(st_args)

    chunk_buf = np.empty((1, _UHD_CHUNK_SAMPLES), dtype=np.complex64)
    chunk_view = chunk_buf[0]
    burst_buf = np.empty(n_save_samples, dtype=np.complex64)
    rx_md = uhd.types.RXMetadata()

    err_none = uhd.types.RXMetadataErrorCode.none
    err_timeout = uhd.types.RXMetadataErrorCode.timeout
    recv_timeout_s = max(
        1.0,
        (_UHD_CHUNK_SAMPLES / max(actual_samp_rate, 1.0)) * 3.0 + 0.5,
    )

    skipped = 0
    saved = 0
    uhd_overflows_warmup = 0
    uhd_overflows_burst = 0
    consecutive_timeouts = 0
    consecutive_empty = 0
    stream_started = False

    try:
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        rx_stream.issue_stream_cmd(stream_cmd)
        stream_started = True

        while saved < n_save_samples:
            n_recvd = int(rx_stream.recv(chunk_buf, rx_md, recv_timeout_s))
            err_code = rx_md.error_code

            if err_code == err_timeout:
                consecutive_timeouts += 1
                if consecutive_timeouts >= _MAX_CONSECUTIVE_TIMEOUTS:
                    raise RuntimeError(
                        f"UHD RX stream timed out {consecutive_timeouts} consecutive "
                        f"times (saved {saved}/{n_save_samples} samples)"
                    )
                if n_recvd <= 0:
                    continue
            else:
                consecutive_timeouts = 0
                if err_code != err_none:
                    if skipped < n_skip_samples and skipped + n_recvd <= n_skip_samples:
                        uhd_overflows_warmup += 1
                    else:
                        uhd_overflows_burst += 1

            if n_recvd <= 0:
                consecutive_empty += 1
                if consecutive_empty >= _MAX_CONSECUTIVE_EMPTY_READS:
                    raise RuntimeError(
                        f"UHD RX stream returned 0 samples {consecutive_empty} "
                        f"consecutive times (last error_code={err_code!r})"
                    )
                continue
            consecutive_empty = 0

            start = 0
            if skipped < n_skip_samples:
                to_skip = min(n_recvd, n_skip_samples - skipped)
                skipped += to_skip
                start = to_skip

            remaining_chunk = n_recvd - start
            if remaining_chunk > 0 and saved < n_save_samples:
                to_copy = min(remaining_chunk, n_save_samples - saved)
                burst_buf[saved : saved + to_copy] = chunk_view[start : start + to_copy]
                saved += to_copy
    finally:
        if stream_started:
            try:
                stop_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
                rx_stream.issue_stream_cmd(stop_cmd)
            except Exception:
                logger.warning(
                    "Failed to issue UHD stop_cont stream command.",
                    exc_info=True,
                )

    capture_meta: Dict[str, Any] = {
        "uhd_backend": "uhd",
        "usrp_serial": usrp_serial,
        "hw": _format_hw_description(usrp_info),
        "lo_locked": lo_locked,
        "uhd_overflows_warmup": uhd_overflows_warmup,
        "uhd_overflows_burst": uhd_overflows_burst,
        "coerced_rf": {
            "freq_hz": actual_freq,
            "samp_rate_hz": actual_samp_rate,
            "gain_db": actual_gain,
            "bandwidth_hz": actual_bw,
            "antenna": actual_antenna,
        },
        "usrp_info": {str(k): str(v) for k, v in usrp_info.items()},
    }
    return burst_buf[:saved], capture_meta


def _capture_via_gr_uhd(
    freq_hz: float,
    samp_rate_hz: float,
    gain_db: float,
    antenna: str,
    bandwidth_hz: Optional[float],
    n_skip_samples: int,
    n_save_samples: int,
    usrp_args: str,
    clock_sync: str,
    lo_lock_timeout_s: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Capture a raw complex64 burst via the ``gnuradio.uhd`` fallback flowgraph."""
    from gnuradio import blocks, gr, uhd as gr_uhd  # type: ignore[import-not-found]

    dev_args = build_usrp_device_args(usrp_args)
    src = gr_uhd.usrp_source(
        dev_args,
        gr_uhd.stream_args(cpu_format="fc32", args="", channels=[0]),
    )
    src.set_samp_rate(float(samp_rate_hz))
    src.set_center_freq(float(freq_hz), 0)
    src.set_gain(float(gain_db), 0)
    src.set_antenna(antenna, 0)
    if bandwidth_hz is not None:
        src.set_bandwidth(float(bandwidth_hz), 0)

    if clock_sync == "independent":
        src.set_time_now(gr_uhd.time_spec(0.0))
    elif clock_sync == "10mhz_pps":
        src.set_clock_source("external")
        src.set_time_source("external")
        src.set_time_unknown_pps(gr_uhd.time_spec(0.0))

    lo_locked = _poll_lo_locked(
        get_sensor_names=lambda: src.get_sensor_names(0),
        read_lo_sensor=lambda: src.get_sensor("lo_locked", 0),
        timeout_s=lo_lock_timeout_s,
    )

    actual_samp_rate = float(src.get_samp_rate())
    actual_freq = float(src.get_center_freq(0))
    actual_gain = float(src.get_gain(0))
    actual_bw = float(src.get_bandwidth(0))
    actual_antenna = str(src.get_antenna(0))
    raw_info = src.get_usrp_info(0)
    usrp_info = dict(raw_info) if raw_info is not None else {}
    usrp_serial = str(usrp_info.get("mboard_serial", ""))

    tb = gr.top_block("uhd_worker_raw_capture")
    itemsize = gr.sizeof_gr_complex
    skip = blocks.skiphead(itemsize, int(n_skip_samples))
    head = blocks.head(itemsize, int(n_save_samples))

    uhd_overflows_warmup = 0
    uhd_overflows_burst = 0
    overflow_tag_check_skipped = False

    if n_save_samples * 8 <= _GR_UHD_MAX_RAM_BYTES:
        snk = blocks.vector_sink_c(1, int(n_save_samples))
        tb.connect(src, skip, head, snk)
        tb.run()

        burst = np.ascontiguousarray(snk.data(), dtype=np.complex64)
        n_rx_time_tags = sum(
            1
            for tag in snk.tags()
            if _tag_key_name(getattr(tag, "key", "")) == "rx_time"
        )
        # When n_skip_samples > 0, blocks.skiphead discards the initial sample-0
        # stream-start rx_time tag during warmup, so every rx_time tag arriving in
        # the saved burst represents an in-window discontinuity/overflow.
        if n_skip_samples == 0:
            uhd_overflows_burst = max(0, n_rx_time_tags - 1)
        else:
            uhd_overflows_burst = n_rx_time_tags
    else:
        overflow_tag_check_skipped = True
        logger.warning(
            "gr_uhd file_sink fallback active for burst > %d bytes (%d samples); "
            "in-band rx_time overflow tag check skipped (parent runner.py stderr "
            "O/D monitoring applies).",
            _GR_UHD_MAX_RAM_BYTES,
            n_save_samples,
        )
        tmp_path: Optional[Path] = None
        try:
            with NamedTemporaryFile(
                prefix="uhd_worker_gr_",
                suffix=".complex64",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)

            snk = blocks.file_sink(itemsize, str(tmp_path), False)
            if hasattr(snk, "set_unbuffered"):
                snk.set_unbuffered(False)
            tb.connect(src, skip, head, snk)
            tb.run()
            if hasattr(snk, "close"):
                snk.close()
            burst = np.ascontiguousarray(
                np.fromfile(tmp_path, dtype=np.complex64),
                dtype=np.complex64,
            )
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    capture_meta: Dict[str, Any] = {
        "uhd_backend": "gr_uhd",
        "usrp_serial": usrp_serial,
        "hw": _format_hw_description(usrp_info),
        "lo_locked": lo_locked,
        "uhd_overflows_warmup": uhd_overflows_warmup,
        "uhd_overflows_burst": uhd_overflows_burst,
        "overflow_tag_check_skipped": overflow_tag_check_skipped,
        "coerced_rf": {
            "freq_hz": actual_freq,
            "samp_rate_hz": actual_samp_rate,
            "gain_db": actual_gain,
            "bandwidth_hz": actual_bw,
            "antenna": actual_antenna,
        },
        "usrp_info": {str(k): str(v) for k, v in usrp_info.items()},
    }
    return burst, capture_meta


def capture_burst(
    freq_hz: float,
    samp_rate_hz: float,
    gain_db: float = 40.0,
    antenna: str = "TX/RX",
    bandwidth_hz: Optional[float] = None,
    n_skip_samples: int = 0,
    n_save_samples: int = 1310720,
    usrp_args: str = "",
    clock_sync: str = "independent",
    backend: str = "auto",
    lo_lock_timeout_s: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Capture a single raw complex64 burst using the selected UHD backend.

    Args:
        freq_hz: Requested RF center frequency in Hz.
        samp_rate_hz: Requested baseband sample rate in S/s.
        gain_db: Requested RX gain in dB.
        antenna: RX antenna port name (e.g. ``"TX/RX"`` or ``"RX2"``).
        bandwidth_hz: Optional analog RX front-end bandwidth in Hz.
        n_skip_samples: Number of initial warmup samples to discard before saving.
        n_save_samples: Exact number of complex64 samples to capture.
        usrp_args: Optional comma-separated UHD device args (e.g. ``"serial=..."``).
        clock_sync: Clock/time discipline (``"independent"`` or ``"10mhz_pps"``).
        backend: Backend preference (``"auto"``, ``"uhd"``, or ``"gr_uhd"``).
        lo_lock_timeout_s: Timeout in seconds when polling ``lo_locked``.

    Returns:
        Tuple of ``(samples, capture_meta)`` where ``samples`` is a 1D contiguous
        ``np.complex64`` array and ``capture_meta`` contains coerced RF parameters,
        overflow counters, hardware info, and LO lock status.
    """
    _validate_capture_params(
        freq_hz=freq_hz,
        samp_rate_hz=samp_rate_hz,
        gain_db=gain_db,
        antenna=antenna,
        bandwidth_hz=bandwidth_hz,
        n_skip_samples=n_skip_samples,
        n_save_samples=n_save_samples,
        clock_sync=clock_sync,
        backend=backend,
        lo_lock_timeout_s=lo_lock_timeout_s,
    )

    selected_backend = detect_available_backend(backend)
    if selected_backend == "uhd":
        return _capture_via_python_uhd(
            freq_hz=freq_hz,
            samp_rate_hz=samp_rate_hz,
            gain_db=gain_db,
            antenna=antenna,
            bandwidth_hz=bandwidth_hz,
            n_skip_samples=n_skip_samples,
            n_save_samples=n_save_samples,
            usrp_args=usrp_args,
            clock_sync=clock_sync,
            lo_lock_timeout_s=lo_lock_timeout_s,
        )

    return _capture_via_gr_uhd(
        freq_hz=freq_hz,
        samp_rate_hz=samp_rate_hz,
        gain_db=gain_db,
        antenna=antenna,
        bandwidth_hz=bandwidth_hz,
        n_skip_samples=n_skip_samples,
        n_save_samples=n_save_samples,
        usrp_args=usrp_args,
        clock_sync=clock_sync,
        lo_lock_timeout_s=lo_lock_timeout_s,
    )


def _sanitize_for_json(value: Any) -> Any:
    """Recursively convert non-finite floats to ``None`` for strict RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    return value


def _atomic_write_bytes(target: Path, payload: bytes) -> Path:
    """Atomically write raw bytes to ``target`` via temp file, fsync, and ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write strict UTF-8 JSON to ``target`` via fsync and ``os.replace``."""
    encoded = (
        json.dumps(
            _sanitize_for_json(payload),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    return _atomic_write_bytes(target, encoded)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construct the worker CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="uhd_worker",
        description="Subprocess-isolated raw USRP complex64 burst capture worker.",
    )
    parser.add_argument(
        "--freq-hz",
        type=float,
        required=True,
        help="Center frequency in Hz (must be > 0).",
    )
    parser.add_argument(
        "--samp-rate-hz",
        type=float,
        required=True,
        help="Baseband sample rate in S/s (must be > 0).",
    )
    parser.add_argument(
        "--gain-db",
        type=float,
        default=40.0,
        help="RX gain in dB (default: 40.0).",
    )
    parser.add_argument(
        "--antenna",
        type=str,
        default="TX/RX",
        help="RX antenna port name (default: 'TX/RX').",
    )
    parser.add_argument(
        "--bandwidth-hz",
        type=float,
        default=None,
        help="Optional RX analog bandwidth in Hz.",
    )
    parser.add_argument(
        "--n-skip-samples",
        type=int,
        default=0,
        help="Initial warmup samples to discard before saving (default: 0).",
    )
    parser.add_argument(
        "--n-save-samples",
        type=int,
        required=True,
        help="Number of complex64 samples to save (must be > 0).",
    )
    parser.add_argument(
        "--sps",
        type=int,
        default=None,
        help="Optional samples-per-symbol recorded in telemetry metadata.",
    )
    parser.add_argument(
        "--usrp-args",
        type=str,
        default="",
        help="Optional UHD device argument string (e.g. 'serial=3187ABC').",
    )
    parser.add_argument(
        "--clock-sync",
        type=str,
        choices=_VALID_CLOCK_SYNCS,
        default="independent",
        help="Clock/time discipline mode (default: 'independent').",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=_VALID_BACKENDS,
        default="auto",
        help="UHD capture backend preference (default: 'auto').",
    )
    parser.add_argument(
        "--output-iq",
        type=str,
        required=True,
        help="Destination path for atomic raw cf32_le (.complex64) IQ output.",
    )
    parser.add_argument(
        "--telemetry-out",
        type=str,
        required=True,
        help="Destination path for atomic SigMF-aligned telemetry JSON.",
    )
    parser.add_argument(
        "--max-burst-overflows",
        type=int,
        default=0,
        help="Maximum tolerated overflows within the saved burst (default: 0).",
    )
    parser.add_argument(
        "--max-clipping-ratio",
        type=float,
        default=0.01,
        help="Maximum tolerated I/Q clipping fraction in [0, 1] (default: 0.01).",
    )
    parser.add_argument(
        "--min-rms-dbfs",
        type=float,
        default=-70.0,
        help="Minimum required burst RMS level in dBFS (default: -70.0).",
    )
    parser.add_argument(
        "--capture-mode",
        type=str,
        default="usrp_rx_raw",
        help="Capture mode label recorded in telemetry (default: 'usrp_rx_raw').",
    )
    return parser


def _validate_cli_args(args: argparse.Namespace) -> None:
    """Validate parsed CLI argument values; raise ``ValueError`` on invalid config."""
    if not (math.isfinite(args.freq_hz) and args.freq_hz > 0.0):
        raise ValueError(f"--freq-hz must be finite and > 0, got {args.freq_hz!r}")
    if not (math.isfinite(args.samp_rate_hz) and args.samp_rate_hz > 0.0):
        raise ValueError(
            f"--samp-rate-hz must be finite and > 0, got {args.samp_rate_hz!r}"
        )
    if not math.isfinite(args.gain_db):
        raise ValueError(f"--gain-db must be finite, got {args.gain_db!r}")
    if not args.antenna.strip():
        raise ValueError("--antenna must be a non-empty string")
    if args.bandwidth_hz is not None and not (
        math.isfinite(args.bandwidth_hz) and args.bandwidth_hz > 0.0
    ):
        raise ValueError(
            f"--bandwidth-hz must be finite and > 0, got {args.bandwidth_hz!r}"
        )
    if args.n_skip_samples < 0:
        raise ValueError(
            f"--n-skip-samples must be >= 0, got {args.n_skip_samples!r}"
        )
    if args.n_save_samples <= 0:
        raise ValueError(f"--n-save-samples must be > 0, got {args.n_save_samples!r}")
    if args.sps is not None and args.sps <= 0:
        raise ValueError(f"--sps must be > 0 when set, got {args.sps!r}")
    if args.max_burst_overflows < 0:
        raise ValueError(
            f"--max-burst-overflows must be >= 0, got {args.max_burst_overflows!r}"
        )
    if not (
        math.isfinite(args.max_clipping_ratio)
        and 0.0 <= args.max_clipping_ratio <= 1.0
    ):
        raise ValueError(
            f"--max-clipping-ratio must be finite and in [0, 1], "
            f"got {args.max_clipping_ratio!r}"
        )
    if not math.isfinite(args.min_rms_dbfs):
        raise ValueError(f"--min-rms-dbfs must be finite, got {args.min_rms_dbfs!r}")
    if not args.capture_mode.strip():
        raise ValueError("--capture-mode must be a non-empty string")
    if not args.output_iq.strip():
        raise ValueError("--output-iq must be a non-empty path")
    if not args.telemetry_out.strip():
        raise ValueError("--telemetry-out must be a non-empty path")


def run_worker_from_args(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments, execute a raw USRP burst capture, run QC, and emit outputs.

    Args:
        argv: Optional sequence of CLI argument tokens (defaults to ``sys.argv[1:]``).

    Returns:
        Typed exit code: ``EXIT_OK`` (0), ``EXIT_CLI_ERROR`` (2),
        ``EXIT_UHD_ERROR`` (10), or ``EXIT_QC_FAILED`` (11).
    """
    parser = _build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return EXIT_OK
        if isinstance(code, int):
            return code
        return EXIT_CLI_ERROR

    try:
        _validate_cli_args(args)
    except ValueError as exc:
        print(f"uhd_worker: invalid CLI arguments: {exc}", file=sys.stderr)
        return EXIT_CLI_ERROR

    output_iq_path = Path(args.output_iq)
    telemetry_path = Path(args.telemetry_out)
    capture_dt = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    requested_rf: Dict[str, Any] = {
        "freq_hz": float(args.freq_hz),
        "samp_rate_hz": float(args.samp_rate_hz),
        "gain_db": float(args.gain_db),
        "antenna": args.antenna,
        "bandwidth_hz": (
            float(args.bandwidth_hz) if args.bandwidth_hz is not None else None
        ),
        "n_skip_samples": int(args.n_skip_samples),
        "n_save_samples": int(args.n_save_samples),
        "usrp_args": args.usrp_args,
    }

    try:
        burst, meta = capture_burst(
            freq_hz=float(args.freq_hz),
            samp_rate_hz=float(args.samp_rate_hz),
            gain_db=float(args.gain_db),
            antenna=args.antenna,
            bandwidth_hz=(
                float(args.bandwidth_hz) if args.bandwidth_hz is not None else None
            ),
            n_skip_samples=int(args.n_skip_samples),
            n_save_samples=int(args.n_save_samples),
            usrp_args=args.usrp_args,
            clock_sync=args.clock_sync,
            backend=args.backend,
        )
    except (RuntimeError, LookupError, ValueError, OSError) as exc:
        error_telemetry: Dict[str, Any] = {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "datatype": "cf32_le",
            "sample_rate": float(args.samp_rate_hz),
            "frequency": float(args.freq_hz),
            "datetime": capture_dt,
            "hw": "USRP",
            "capture_mode": args.capture_mode,
            "signal_domain": "raw_iq",
            "sps": args.sps,
            "clock_sync": args.clock_sync,
            "uhd_backend": args.backend,
            "usrp_serial": "",
            "lo_locked": False,
            "requested_rf": requested_rf,
            "coerced_rf": {},
            "uhd_overflows_warmup": 0,
            "uhd_overflows_burst": 0,
            "qc": None,
            "qc_passed": False,
            "qc_reasons": [],
            "output_iq_written": False,
            "status": "uhd_error",
            "error": str(exc),
        }
        try:
            _atomic_write_json(telemetry_path, error_telemetry)
        except OSError:
            logger.error(
                "Failed to write UHD error telemetry to %s",
                telemetry_path,
                exc_info=True,
            )
        return EXIT_UHD_ERROR

    burst_arr = np.ascontiguousarray(burst, dtype=np.complex64).reshape(-1)
    coerced_in = meta.get("coerced_rf") or {}
    actual_freq = float(coerced_in.get("freq_hz", args.freq_hz))
    actual_samp_rate = float(coerced_in.get("samp_rate_hz", args.samp_rate_hz))
    actual_gain = float(coerced_in.get("gain_db", args.gain_db))
    raw_bw = coerced_in.get("bandwidth_hz", args.bandwidth_hz)
    actual_bw = float(raw_bw) if raw_bw is not None else None
    actual_antenna = str(coerced_in.get("antenna", args.antenna))

    coerced_rf: Dict[str, Any] = {
        "freq_hz": actual_freq,
        "samp_rate_hz": actual_samp_rate,
        "gain_db": actual_gain,
        "bandwidth_hz": actual_bw,
        "antenna": actual_antenna,
    }

    lo_locked = bool(meta.get("lo_locked", False))
    uhd_overflows_warmup = int(meta.get("uhd_overflows_warmup", 0))
    uhd_overflows_burst = int(meta.get("uhd_overflows_burst", 0))
    uhd_backend = str(meta.get("uhd_backend", args.backend))
    usrp_serial = str(meta.get("usrp_serial", ""))
    hw = str(meta.get("hw", "USRP"))

    qc = compute_burst_qc(burst_arr)
    qc_passed, qc_reasons = evaluate_qc_thresholds(
        qc=qc,
        uhd_overflows_burst=uhd_overflows_burst,
        lo_locked=lo_locked,
        max_burst_overflows=int(args.max_burst_overflows),
        max_clipping_ratio=float(args.max_clipping_ratio),
        min_rms_dbfs=float(args.min_rms_dbfs),
    )

    if len(burst_arr) != int(args.n_save_samples):
        qc_passed = False
        qc_reasons = list(qc_reasons)
        qc_reasons.append(
            f"Truncated or mismatched burst length ({len(burst_arr)} != {args.n_save_samples})"
        )

    output_iq_written = False
    if qc_passed:
        iq_bytes = np.ascontiguousarray(burst_arr, dtype="<c8").tobytes()
        _atomic_write_bytes(output_iq_path, iq_bytes)
        output_iq_written = True
        status = "ok"
    else:
        status = "qc_failed"

    telemetry: Dict[str, Any] = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "datatype": "cf32_le",
        "sample_rate": actual_samp_rate,
        "frequency": actual_freq,
        "datetime": capture_dt,
        "hw": hw,
        "capture_mode": args.capture_mode,
        "signal_domain": "raw_iq",
        "sps": args.sps,
        "clock_sync": args.clock_sync,
        "uhd_backend": uhd_backend,
        "usrp_serial": usrp_serial,
        "lo_locked": lo_locked,
        "requested_rf": requested_rf,
        "coerced_rf": coerced_rf,
        "uhd_overflows_warmup": uhd_overflows_warmup,
        "uhd_overflows_burst": uhd_overflows_burst,
        "overflow_tag_check_skipped": bool(
            meta.get("overflow_tag_check_skipped", False)
        ),
        "qc": qc,
        "qc_passed": qc_passed,
        "qc_reasons": qc_reasons,
        "output_iq_written": output_iq_written,
        "status": status,
    }
    _atomic_write_json(telemetry_path, telemetry)
    return EXIT_OK if qc_passed else EXIT_QC_FAILED


if __name__ == "__main__":
    sys.exit(run_worker_from_args())
