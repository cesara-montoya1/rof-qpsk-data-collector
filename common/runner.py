"""Shared GRC and UHD Subprocess Runner with Hardened USRP Recovery."""

from __future__ import annotations

import codecs
from collections import deque
from dataclasses import dataclass
import fcntl
import glob
import inspect
import logging
import math
import os
import re
import selectors
import signal
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Linux ioctl code for USB device reset (equivalent to unplugging and replugging)
USBDEVFS_RESET = ord("U") << 8 | 20  # 21780

# Known USRP Vendor IDs (hex strings):
# 2500 = Ettus Research (B200, B210, B200mini, etc.)
# 3923 = National Instruments (NI USRP series)
USRP_VENDOR_IDS = ("2500", "3923")

# Typed subprocess exit codes (aligned with common.acquisition.uhd_worker)
EXIT_OK = 0
EXIT_CLI_ERROR = 2
EXIT_UHD_ERROR = 10
EXIT_QC_FAILED = 11

_VALID_CAPTURE_MODES = ("finite_burst", "snr_heartbeat")
_SNR_PATTERN = re.compile(r"message_debug :info: Message: ([-+]?\d*\.\d+|\d+)")
_DEVICE_ERROR_PATTERN = re.compile(
    r"(LookupError|No devices found|KeyError.*Device|RuntimeError.*UHD)",
    re.IGNORECASE,
)
_RAW_UHD_MARKER_PATTERN = re.compile(r"^[ODUL]+$")
_LINE_UHD_MARKER_PATTERN = re.compile(
    r"^([ODUL]+)(?:$|(?=\s*(?:\[(?:INFO|WARNING|ERROR|DEBUG)\]|message_debug|gr::log)))"
)
_OUTPUT_TAIL_MAX_LINES = 50
_OUTPUT_TAIL_MAX_CHARS = 4096


@dataclass(frozen=True)
class CaptureRunResult:
    """Structured outcome of a managed capture subprocess execution."""

    returncode: int
    snr_samples: List[float]
    device_error_detected: bool
    timed_out: bool
    uhd_overflow_markers: int
    output_tail: str


def _normalize_serial(serial: str) -> str:
    """Normalize a USRP USB serial string for case/leading-zero-insensitive matching."""
    return serial.strip().lstrip("0").lower()


def extract_serial_from_usrp_args(usrp_args: str) -> Optional[str]:
    """Extract the ``serial`` value from a comma-separated UHD device args string.

    Args:
        usrp_args: UHD device args string (e.g., ``"type=b200,serial=3187ABC"``).

    Returns:
        Stripped serial value if present and non-empty, otherwise ``None``.
    """
    if not usrp_args:
        return None
    for token in usrp_args.split(","):
        cleaned = token.strip()
        if not cleaned or "=" not in cleaned:
            continue
        key, value = cleaned.split("=", 1)
        if key.strip().lower() == "serial":
            serial_val = value.strip()
            if serial_val:
                return serial_val
    return None


def reset_usrp_usb(
    target_serial: Optional[str] = None,
    target_usb_port: Optional[str] = None,
    allow_reset_all: bool = False,
) -> bool:
    """Perform a software-driven USB port reset on a targeted Ettus/NI USRP device.

    Emulates physically unplugging and replugging the USB cable while protecting
    co-located TX USRPs on multi-USRP hosts. When multiple Ettus/NI USRP USB
    devices are connected and neither ``target_serial`` nor ``target_usb_port``
    is provided, broadcast reset is refused unless ``allow_reset_all=True``.

    Args:
        target_serial: Optional USRP serial number to target.
        target_usb_port: Optional Linux sysfs USB port identifier (e.g., ``"1-4.2"``).
            Takes precedence over ``target_serial`` when both are provided.
        allow_reset_all: Explicitly permit resetting all detected USRP USB devices
            when multiple devices are connected without a target selector.

    Returns:
        ``True`` if at least one targeted USRP USB port was successfully reset,
        ``False`` otherwise.
    """
    candidates: List[Dict[str, Any]] = []

    for vendor_file in sorted(glob.glob("/sys/bus/usb/devices/*/idVendor")):
        try:
            with open(vendor_file, "r", encoding="utf-8") as vf:
                vendor = vf.read().strip().lower()

            if vendor not in USRP_VENDOR_IDS:
                continue

            dev_dir = os.path.dirname(vendor_file)
            bus_file = os.path.join(dev_dir, "busnum")
            dev_file = os.path.join(dev_dir, "devnum")
            if not (os.path.exists(bus_file) and os.path.exists(dev_file)):
                continue

            with open(bus_file, "r", encoding="utf-8") as bf:
                bus = int(bf.read().strip())
            with open(dev_file, "r", encoding="utf-8") as df:
                dev = int(df.read().strip())

            serial_raw = ""
            serial_file = os.path.join(dev_dir, "serial")
            try:
                with open(serial_file, "r", encoding="utf-8") as sf:
                    serial_raw = sf.read().strip()
            except OSError:
                serial_raw = ""

            candidates.append(
                {
                    "vendor_file": vendor_file,
                    "usb_port": os.path.basename(dev_dir),
                    "bus": bus,
                    "dev": dev,
                    "usb_path": f"/dev/bus/usb/{bus:03d}/{dev:03d}",
                    "serial": serial_raw,
                    "serial_norm": _normalize_serial(serial_raw),
                }
            )
        except Exception as exc:
            logger.warning("Could not inspect USB device at %s: %s", vendor_file, exc)

    if not candidates:
        logger.info("No connected USRP USB devices detected for reset.")
        return False

    wanted_port = (target_usb_port or "").strip()
    wanted_serial_raw = (target_serial or "").strip()

    if wanted_port:
        selected = [c for c in candidates if c["usb_port"] == wanted_port]
        if not selected:
            logger.warning(
                "No USRP USB device matched target_usb_port=%r (detected ports: %s).",
                wanted_port,
                [c["usb_port"] for c in candidates],
            )
            return False
    elif wanted_serial_raw:
        wanted_serial = _normalize_serial(wanted_serial_raw)
        if not wanted_serial:
            logger.warning(
                "Invalid empty target_serial=%r after normalization; refusing reset.",
                target_serial,
            )
            return False
        selected = [
            c
            for c in candidates
            if c["serial_norm"] and c["serial_norm"] == wanted_serial
        ]
        if not selected:
            logger.warning(
                "No USRP USB device matched target_serial=%r (detected serials: %s).",
                wanted_serial_raw,
                [c["serial"] or "<none>" for c in candidates],
            )
            return False
    elif len(candidates) > 1 and not allow_reset_all:
        logger.error(
            "Multiple Ettus/NI USRP USB devices detected; refusing broadcast reset to "
            "protect active TX USRP. Pass target_serial or target_usb_port, or set "
            "allow_reset_all=True. (Detected: %s)",
            [
                f"port={c['usb_port']},serial={c['serial'] or '<none>'}"
                for c in candidates
            ],
        )
        return False
    else:
        selected = candidates

    reset_performed = False
    for candidate in selected:
        usb_path = candidate["usb_path"]
        try:
            if not os.path.exists(usb_path):
                logger.warning("USB device node does not exist: %s", usb_path)
                continue
            logger.info(
                "Found USRP USB device at %s (port=%s, serial=%s). "
                "Initiating software port reset...",
                usb_path,
                candidate["usb_port"],
                candidate["serial"] or "<unknown>",
            )
            with open(usb_path, "wb") as dev_fh:
                fcntl.ioctl(dev_fh, USBDEVFS_RESET, 0)
            logger.info("USRP USB port %s successfully reset by software.", usb_path)
            reset_performed = True
        except Exception as exc:
            logger.warning(
                "Could not reset USB device at %s (%s): %s",
                usb_path,
                candidate["vendor_file"],
                exc,
            )

    return reset_performed


def _count_line_uhd_markers(line: str) -> int:
    """Count standalone UHD overflow/drop/underflow/late markers (O/D/U/L) on a line."""
    stripped = line.strip()
    if not stripped:
        return 0
    match = _LINE_UHD_MARKER_PATTERN.match(stripped)
    if match:
        return len(match.group(1))
    return 0


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    """Synchronously terminate a subprocess and its process group (SIGTERM -> SIGKILL)."""
    if process.poll() is not None:
        return

    use_pg = process.pid != os.getpgrp()
    try:
        if use_pg:
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass

    try:
        process.wait(timeout=3.0)
        logger.info("Capture subprocess cleanly terminated.")
        return
    except subprocess.TimeoutExpired:
        logger.warning("Capture subprocess did not exit within 3s; sending SIGKILL...")

    try:
        if use_pg:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError, OSError):
        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass

    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        logger.error("Capture subprocess failed to exit after SIGKILL.")


def run_capture_subprocess(
    command: Sequence[str],
    *,
    mode: str = "finite_burst",
    num_samples: int = 30,
    inactivity_timeout: float = 0.5,
    startup_timeout: float = 20.0,
    wall_timeout: float = 120.0,
) -> CaptureRunResult:
    """Execute a capture subprocess with selector-based I/O, timeouts, and teardown.

    Args:
        command: Subprocess argv sequence.
        mode: Either ``"finite_burst"`` (run until worker exits) or
            ``"snr_heartbeat"`` (collect ``num_samples`` SNR messages or break on
            inactivity after the first sample).
        num_samples: Target SNR sample count in ``"snr_heartbeat"`` mode.
        inactivity_timeout: Maximum silence after first SNR sample in
            ``"snr_heartbeat"`` mode (seconds).
        startup_timeout: Maximum wait for initial output (or first SNR sample in
            ``"snr_heartbeat"`` mode) before timing out (seconds).
        wall_timeout: Hard upper bound on total subprocess runtime (seconds).

    Returns:
        ``CaptureRunResult`` with exit code, parsed SNR samples, device-error and
        timeout flags, UHD O/D/U/L marker count, and bounded output tail.
    """
    if mode not in _VALID_CAPTURE_MODES:
        raise ValueError(
            f"Invalid capture mode {mode!r}; expected one of {_VALID_CAPTURE_MODES}"
        )
    if not (math.isfinite(startup_timeout) and startup_timeout > 0.0):
        raise ValueError(
            f"startup_timeout must be finite and > 0, got {startup_timeout!r}"
        )
    if not (math.isfinite(wall_timeout) and wall_timeout > 0.0):
        raise ValueError(f"wall_timeout must be finite and > 0, got {wall_timeout!r}")
    if not (math.isfinite(inactivity_timeout) and inactivity_timeout > 0.0):
        raise ValueError(
            f"inactivity_timeout must be finite and > 0, got {inactivity_timeout!r}"
        )

    snr_samples: List[float] = []
    device_error_pattern_matched = False
    timed_out = False
    uhd_overflow_markers = 0
    output_lines: deque[str] = deque(maxlen=_OUTPUT_TAIL_MAX_LINES)

    process = subprocess.Popen(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        start_new_session=True,
    )
    assert process.stdout is not None
    fd = process.stdout.fileno()

    selector = selectors.DefaultSelector()
    selector.register(fd, selectors.EVENT_READ)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    line_buffer = ""

    start_t = time.monotonic()
    last_output_t = start_t
    first_output_seen = False
    first_sample_received = False
    eof_reached = False

    def _process_complete_line(raw_line: str) -> None:
        nonlocal device_error_pattern_matched
        nonlocal first_sample_received
        nonlocal uhd_overflow_markers

        clean_line = raw_line.strip()
        if not clean_line:
            return

        output_lines.append(clean_line)
        logger.info("[CAPTURE] %s", clean_line)

        uhd_overflow_markers += _count_line_uhd_markers(clean_line)

        if _DEVICE_ERROR_PATTERN.search(clean_line):
            device_error_pattern_matched = True

        if mode == "snr_heartbeat" and len(snr_samples) < num_samples:
            match = _SNR_PATTERN.search(raw_line)
            if match:
                val = float(match.group(1))
                snr_samples.append(val)
                if not first_sample_received:
                    logger.info("First SNR sample captured. Heartbeat monitor active.")
                    first_sample_received = True

    try:
        while True:
            if mode == "snr_heartbeat" and len(snr_samples) >= num_samples:
                break

            now = time.monotonic()
            wall_remaining = wall_timeout - (now - start_t)
            if wall_remaining <= 0.0:
                logger.warning("Capture wall timeout (%ss) reached.", wall_timeout)
                timed_out = True
                break

            deadlines: List[float] = [wall_remaining]

            if mode == "finite_burst":
                if not first_output_seen:
                    startup_remaining = startup_timeout - (now - start_t)
                    if startup_remaining <= 0.0:
                        logger.warning(
                            "Capture startup timeout (%ss) reached without output.",
                            startup_timeout,
                        )
                        timed_out = True
                        break
                    deadlines.append(startup_remaining)
            else:
                if not first_sample_received:
                    startup_remaining = startup_timeout - (now - start_t)
                    if startup_remaining <= 0.0:
                        logger.warning(
                            "Capture startup timeout (%ss) reached without SNR samples.",
                            startup_timeout,
                        )
                        timed_out = True
                        break
                    deadlines.append(startup_remaining)
                else:
                    inactivity_remaining = inactivity_timeout - (now - last_output_t)
                    if inactivity_remaining <= 0.0:
                        logger.warning(
                            "Inactivity timeout (%ss) reached.", inactivity_timeout
                        )
                        break
                    deadlines.append(inactivity_remaining)

            select_timeout = min(min(deadlines), 0.1)
            events = selector.select(timeout=select_timeout)
            if not events:
                continue

            try:
                chunk = os.read(fd, 4096)
            except OSError:
                eof_reached = True
                break

            if not chunk:
                eof_reached = True
                break

            first_output_seen = True
            last_output_t = time.monotonic()
            text = decoder.decode(chunk, final=False)

            if (
                text
                and not line_buffer
                and "\n" not in text
                and "\r" not in text
                and _RAW_UHD_MARKER_PATTERN.fullmatch(text)
            ):
                uhd_overflow_markers += len(text)
                output_lines.append(text)
                continue

            line_buffer += text
            while "\n" in line_buffer:
                line, line_buffer = line_buffer.split("\n", 1)
                _process_complete_line(line)
                if mode == "snr_heartbeat" and len(snr_samples) >= num_samples:
                    break

        # Flush any trailing decoded bytes and incomplete final line unless
        # snr_heartbeat already reached its exact sample quota.
        if not (mode == "snr_heartbeat" and len(snr_samples) >= num_samples):
            trailing = decoder.decode(b"", final=True)
            if trailing:
                line_buffer += trailing
            if line_buffer:
                for tail_line in line_buffer.split("\n"):
                    _process_complete_line(tail_line)
                line_buffer = ""

    finally:
        try:
            selector.unregister(fd)
        except (KeyError, ValueError, OSError):
            pass
        selector.close()

        if eof_reached and not timed_out and process.poll() is None:
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass

        if process.poll() is None:
            _terminate_process_group(process)

        try:
            process.stdout.close()
        except OSError:
            pass

    returncode = process.returncode if process.returncode is not None else -1

    device_error_detected = False
    if returncode == EXIT_CLI_ERROR:
        device_error_detected = False
    elif returncode == EXIT_QC_FAILED:
        device_error_detected = False
    elif returncode == EXIT_UHD_ERROR:
        device_error_detected = True
    elif mode == "snr_heartbeat":
        if device_error_pattern_matched or (
            returncode != 0 and not first_sample_received
        ):
            device_error_detected = True
    else:
        if returncode != 0 and (device_error_pattern_matched or timed_out):
            device_error_detected = True

    output_tail = "\n".join(output_lines)
    if len(output_tail) > _OUTPUT_TAIL_MAX_CHARS:
        output_tail = output_tail[-_OUTPUT_TAIL_MAX_CHARS:]

    return CaptureRunResult(
        returncode=returncode,
        snr_samples=snr_samples,
        device_error_detected=device_error_detected,
        timed_out=timed_out,
        uhd_overflow_markers=uhd_overflow_markers,
        output_tail=output_tail,
    )


def run_grc_capture(
    command: Sequence[str],
    num_samples: int,
    inactivity_timeout: float = 0.5,
    startup_timeout: float = 20.0,
    wall_timeout: float = 120.0,
) -> Tuple[List[float], bool]:
    """Execute a GRC script, log terminal output, and collect SNR heartbeat samples.

    Performs synchronous process-group termination to ensure USB/UHD locks are freed.

    Returns:
        Tuple of ``(snr_buffer, device_error_detected)``.
    """
    result = run_capture_subprocess(
        command=command,
        mode="snr_heartbeat",
        num_samples=num_samples,
        inactivity_timeout=inactivity_timeout,
        startup_timeout=startup_timeout,
        wall_timeout=wall_timeout,
    )
    return result.snr_samples, result.device_error_detected


def _invoke_with_supported_kwargs(
    fn: Callable[..., Any],
    required_kwargs: Dict[str, Any],
    optional_kwargs: Dict[str, Any],
) -> Any:
    """Invoke ``fn`` passing only optional kwargs accepted by its signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**required_kwargs, **optional_kwargs)

    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    call_kwargs = dict(required_kwargs)
    for key, value in optional_kwargs.items():
        if accepts_var_kw or key in params:
            call_kwargs[key] = value
    return fn(**call_kwargs)


def run_grc_capture_with_retry(
    command: Sequence[str],
    num_samples: int,
    max_retries: int = 3,
    cooldown_seconds: float = 2.0,
    inactivity_timeout: float = 0.5,
    *,
    startup_timeout: float = 20.0,
    wall_timeout: float = 120.0,
    reset_cooldown_seconds: float = 5.0,
    target_serial: Optional[str] = None,
    target_usb_port: Optional[str] = None,
    allow_reset_all: bool = False,
    capture_fn: Optional[Callable[..., Tuple[List[float], bool]]] = None,
    reset_fn: Optional[Callable[..., bool]] = None,
) -> List[float]:
    """Run GRC capture with automatic retry and scoped USB reset on device errors."""
    active_capture = capture_fn if capture_fn is not None else run_grc_capture
    active_reset = reset_fn if reset_fn is not None else reset_usrp_usb

    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            logger.info(
                "Retrying GRC capture: attempt %d of %d...", attempt, max_retries
            )

        snr_buffer, device_error = _invoke_with_supported_kwargs(
            active_capture,
            {
                "command": command,
                "num_samples": num_samples,
            },
            {
                "inactivity_timeout": inactivity_timeout,
                "startup_timeout": startup_timeout,
                "wall_timeout": wall_timeout,
            },
        )

        if snr_buffer:
            if attempt > 1:
                logger.info("Capture recovered successfully on attempt %d.", attempt)
            return snr_buffer

        if device_error and attempt < max_retries:
            logger.warning(
                "USRP device error detected on attempt %d/%d. Triggering software USB reset...",
                attempt,
                max_retries,
            )
            reset_ok = _invoke_with_supported_kwargs(
                active_reset,
                {},
                {
                    "target_serial": target_serial,
                    "target_usb_port": target_usb_port,
                    "allow_reset_all": allow_reset_all,
                },
            )
            sleep_s = (
                max(cooldown_seconds, reset_cooldown_seconds)
                if reset_ok
                else cooldown_seconds
            )
            time.sleep(sleep_s)
        elif attempt < max_retries:
            logger.warning(
                "Capture produced no samples on attempt %d/%d. Cooling down %ss...",
                attempt,
                max_retries,
                cooldown_seconds,
            )
            time.sleep(cooldown_seconds)

    logger.error("All %d capture attempts failed.", max_retries)
    return []
