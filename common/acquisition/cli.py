"""Unified Acquisition CLI for campaign initialization, raw USRP capture, and README sync."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..runner import (
    EXIT_CLI_ERROR,
    EXIT_OK,
    EXIT_QC_FAILED,
    EXIT_UHD_ERROR,
    CaptureRunResult,
    extract_serial_from_usrp_args,
    reset_usrp_usb,
    run_capture_subprocess,
)
from .campaign import (
    DEFAULT_CAMPAIGN_FILENAME,
    CampaignConfig,
    append_capture_jsonl,
    compute_file_sha256,
    get_git_provenance,
    init_campaign_toml,
    load_campaign_config,
    sync_campaign_readme,
    write_campaign_snapshot,
)
from .naming import build_capture_filepath, format_p_float

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_WORKER_SCRIPT = Path(__file__).resolve().with_name("uhd_worker.py")

_BITS_PER_SYMBOL: Dict[str, int] = {
    "rof_qpsk": 2,
    "rof_16qam": 4,
}

_DEFAULT_TX_REF_PATHS: Dict[str, str] = {
    "rof_qpsk": "qpsk_src/data/tx.txt",
    "rof_16qam": "16qam_src/data/tx.txt",
}

_SYSTEM_PYTHON_CANDIDATE = "/usr/bin/python3"


def _configure_logging() -> None:
    """Configure console logging for interactive CLI runs without clobbering existing handlers."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )


def _sanitize_for_json(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` for strict RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    return value


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write strict UTF-8 JSON to ``target`` via fsync and ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(
            _sanitize_for_json(payload),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    tmp_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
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


def _probe_python_for_backend(python_bin: str, backend: str) -> bool:
    """Return True if ``python_bin`` can import the requested UHD capture backend."""
    if backend == "uhd":
        probe = "from uhd.usrp import MultiUSRP; assert MultiUSRP is not None"
    elif backend == "gr_uhd":
        probe = "from gnuradio import blocks, gr, uhd; assert blocks is not None"
    else:
        probe = (
            "try:\n"
            "    from uhd.usrp import MultiUSRP\n"
            "    assert MultiUSRP is not None\n"
            "except Exception:\n"
            "    from gnuradio import blocks, gr, uhd\n"
            "    assert blocks is not None\n"
        )
    try:
        res = subprocess.run(
            [python_bin, "-c", probe],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def resolve_uhd_python(
    explicit: Optional[str] = None,
    backend: str = "auto",
) -> str:
    """Resolve the Python interpreter used to launch ``uhd_worker.py``.

    Precedence:
    1. Explicit ``--uhd-python`` flag.
    2. ``OPTNET_UHD_PYTHON`` environment variable.
    3. Probe ``sys.executable``, then ``/usr/bin/python3`` for UHD/GNU Radio bindings.
    4. Fallback to ``sys.executable`` if no probe succeeds.
    """
    if explicit and explicit.strip():
        return explicit.strip()

    env_python = os.environ.get("OPTNET_UHD_PYTHON", "").strip()
    if env_python:
        return env_python

    candidates: List[str] = [sys.executable]
    if _SYSTEM_PYTHON_CANDIDATE not in candidates and os.path.exists(
        _SYSTEM_PYTHON_CANDIDATE
    ):
        candidates.append(_SYSTEM_PYTHON_CANDIDATE)

    for candidate in candidates:
        if _probe_python_for_backend(candidate, backend):
            return candidate

    logger.warning(
        "No probed Python interpreter exposed backend=%r; falling back to %s.",
        backend,
        sys.executable,
    )
    return sys.executable


def _resolve_tx_ref_sha256(
    technology: str,
    campaign_dir: Optional[Path],
    config: Optional[CampaignConfig],
) -> Optional[str]:
    """Compute or retrieve the SHA-256 hex digest of the TX reference bit file."""
    if config is not None:
        if config.tx_reference.sha256.strip():
            return config.tx_reference.sha256.strip()
        raw_path = config.tx_reference.path.strip()
        if raw_path:
            p = Path(raw_path)
            candidates = [p]
            if not p.is_absolute():
                if campaign_dir is not None:
                    candidates.append(campaign_dir / p)
                candidates.append(_REPO_ROOT / p)
            for candidate in candidates:
                digest = compute_file_sha256(candidate)
                if digest is not None:
                    return digest

    default_rel = _DEFAULT_TX_REF_PATHS.get(technology)
    if default_rel:
        return compute_file_sha256(_REPO_ROOT / default_rel)
    return None


def _default_power_from_config(config: Optional[CampaignConfig]) -> float:
    """Read optional launch power default from campaign notes, falling back to 0.0 dBm."""
    if config is not None:
        raw_power = config.notes.get("power_dbm")
        if (
            not isinstance(raw_power, bool)
            and isinstance(raw_power, (int, float))
            and math.isfinite(float(raw_power))
        ):
            return float(raw_power)
    return 0.0


def _read_telemetry_json(meta_path: Path) -> Dict[str, Any]:
    """Load worker telemetry JSON if present and valid, else return an empty dict."""
    if not meta_path.is_file():
        return {}
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not parse worker telemetry %s: %s", meta_path, exc)
    return {}


def _format_qc_summary(
    iq_filename: str,
    telemetry: Mapping[str, Any],
    runner_stderr_overflows: int,
) -> str:
    """Format a concise one-line QC summary for terminal output."""
    qc_dict = telemetry.get("qc") if isinstance(telemetry.get("qc"), Mapping) else {}
    rms_val = qc_dict.get("rms_dbfs")
    rms_str = (
        f"{float(rms_val):.2f} dBFS"
        if isinstance(rms_val, (int, float))
        and not isinstance(rms_val, bool)
        and math.isfinite(float(rms_val))
        else "N/A"
    )
    clip_val = qc_dict.get("clipping_fraction")
    clip_str = (
        f"{float(clip_val) * 100.0:.3f}%"
        if isinstance(clip_val, (int, float))
        and not isinstance(clip_val, bool)
        and math.isfinite(float(clip_val))
        else "N/A"
    )
    ovf_burst = telemetry.get("uhd_overflows_burst", 0)
    lo_val = telemetry.get("lo_locked")
    if lo_val is True:
        lo_str = "LOCKED"
    elif lo_val is False:
        lo_str = "UNLOCKED"
    else:
        lo_str = "UNKNOWN"

    use_color = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    badge = "\033[32m[OK]\033[0m" if use_color else "[OK]"
    return (
        f"{badge} {iq_filename} | RMS={rms_str} | clipping={clip_str} | "
        f"overflows={ovf_burst} (stderr={runner_stderr_overflows}) | LO={lo_str}"
    )


def _validate_resolved_capture_params(
    *,
    parser: argparse.ArgumentParser,
    distance_km: float,
    optical_noise_db: float,
    power_dbm: float,
    freq_mhz: float,
    max_sample_rate_mhz: float,
    samp_rate_div: int,
    samp_sym: int,
    gain_db: float,
    antenna: str,
    bandwidth_mhz: Optional[float],
    n_skip_symbols: int,
    n_save_symbols: int,
    repeat: int,
    retries: int,
    cooldown: float,
    reset_cooldown: float,
    startup_timeout: float,
    wall_timeout: float,
    max_burst_overflows: int,
    max_clipping_ratio: float,
    min_rms_dbfs: float,
) -> None:
    """Validate resolved capture-raw parameters before launching subprocesses."""
    if not (math.isfinite(distance_km) and distance_km >= 0.0):
        parser.error(f"--distance must be finite and >= 0, got {distance_km!r}")
    if not math.isfinite(optical_noise_db):
        parser.error(
            f"--osnr/--optical-noise must be finite, got {optical_noise_db!r}"
        )
    if not math.isfinite(power_dbm):
        parser.error(f"--power must be finite, got {power_dbm!r}")
    if not (math.isfinite(freq_mhz) and freq_mhz > 0.0):
        parser.error(f"--freq must be finite and > 0, got {freq_mhz!r}")
    if not (math.isfinite(max_sample_rate_mhz) and max_sample_rate_mhz > 0.0):
        parser.error(
            f"--max-sample-rate must be finite and > 0, got {max_sample_rate_mhz!r}"
        )
    if samp_rate_div <= 0:
        parser.error(f"--samp-rate-div must be > 0, got {samp_rate_div!r}")
    if samp_sym <= 0:
        parser.error(f"--samp-sym must be > 0, got {samp_sym!r}")
    if not math.isfinite(gain_db):
        parser.error(f"--gain must be finite, got {gain_db!r}")
    if not antenna.strip():
        parser.error("--antenna must be a non-empty string")
    if bandwidth_mhz is not None and not (
        math.isfinite(bandwidth_mhz) and bandwidth_mhz > 0.0
    ):
        parser.error(
            f"--bandwidth must be finite and > 0 when set, got {bandwidth_mhz!r}"
        )
    if n_skip_symbols < 0:
        parser.error(f"--n-skip-symbols must be >= 0, got {n_skip_symbols!r}")
    if n_save_symbols <= 0:
        parser.error(f"--n-save-symbols must be > 0, got {n_save_symbols!r}")
    if repeat < 1:
        parser.error(f"--repeat must be >= 1, got {repeat!r}")
    if retries < 1:
        parser.error(f"--retries must be >= 1, got {retries!r}")
    if not (math.isfinite(cooldown) and cooldown >= 0.0):
        parser.error(f"--cooldown must be finite and >= 0, got {cooldown!r}")
    if not (math.isfinite(reset_cooldown) and reset_cooldown >= 0.0):
        parser.error(
            f"--reset-cooldown must be finite and >= 0, got {reset_cooldown!r}"
        )
    if not (math.isfinite(startup_timeout) and startup_timeout > 0.0):
        parser.error(
            f"--startup-timeout must be finite and > 0, got {startup_timeout!r}"
        )
    if not (math.isfinite(wall_timeout) and wall_timeout > 0.0):
        parser.error(f"--wall-timeout must be finite and > 0, got {wall_timeout!r}")
    if max_burst_overflows < 0:
        parser.error(
            f"--max-burst-overflows must be >= 0, got {max_burst_overflows!r}"
        )
    if not (math.isfinite(max_clipping_ratio) and 0.0 <= max_clipping_ratio <= 1.0):
        parser.error(
            f"--max-clipping-ratio must be in [0, 1], got {max_clipping_ratio!r}"
        )
    if not math.isfinite(min_rms_dbfs):
        parser.error(f"--min-rms-dbfs must be finite, got {min_rms_dbfs!r}")


def _handle_init_campaign(args: argparse.Namespace) -> None:
    """Execute the ``init-campaign`` subcommand."""
    toml_path = init_campaign_toml(
        campaign_dir=args.campaign_dir,
        technology=args.technology,
        optical_source=args.optical_source,
        operator=args.operator,
        objective=args.objective,
        capture_mode=args.capture_mode,
        optical_noise_metric=args.optical_noise_metric,
        tx_ref_path=args.tx_ref,
        overwrite=args.overwrite,
        differential_encoding=bool(args.differential),
    )
    print(f"Initialized campaign manifest: {toml_path}")


def _handle_sync_readme(args: argparse.Namespace) -> None:
    """Execute the ``sync-readme`` subcommand."""
    readme_path = sync_campaign_readme(
        campaign_dir=args.campaign_dir,
        readme_path=args.readme,
    )
    print(f"Synchronized campaign README: {readme_path}")


def _handle_capture_raw(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Execute the ``capture-raw`` subcommand with typed exit-code retry dispatch."""
    campaign_dir_str = (args.campaign_dir or "").strip()
    output_dir_str = (args.output_dir or "").strip()
    if not campaign_dir_str and not output_dir_str:
        parser.error("Provide at least one of --campaign-dir (-c) or --output-dir (-o).")

    campaign_dir = Path(campaign_dir_str) if campaign_dir_str else None
    config: Optional[CampaignConfig] = None
    if campaign_dir is not None:
        toml_path = campaign_dir / DEFAULT_CAMPAIGN_FILENAME
        if toml_path.is_file():
            config = load_campaign_config(toml_path)
            write_campaign_snapshot(campaign_dir, config, toml_path=toml_path)

    # Resolve defaults: explicit CLI flag > experiment.toml > hardcoded fallback
    distance_km = float(args.distance)
    optical_noise_db = float(args.optical_noise)
    power_dbm = (
        float(args.power)
        if args.power is not None
        else _default_power_from_config(config)
    )
    optical_noise_metric = (
        args.optical_noise_metric
        if args.optical_noise_metric is not None
        else (config.experiment.optical_noise_metric if config is not None else "osnr")
    )
    technology = (
        args.technology
        if args.technology is not None
        else (config.experiment.technology if config is not None else "rof_qpsk")
    )
    capture_mode = (
        config.experiment.capture_mode if config is not None else "usrp_rx_raw"
    )
    freq_mhz = (
        float(args.freq)
        if args.freq is not None
        else (config.rf_usrp.center_freq_mhz if config is not None else 650.0)
    )
    max_sample_rate_mhz = (
        float(args.max_sample_rate)
        if args.max_sample_rate is not None
        else (config.rf_usrp.max_sample_rate_mhz if config is not None else 61.44)
    )
    samp_rate_div = (
        int(args.samp_rate_div)
        if args.samp_rate_div is not None
        else (config.rf_usrp.samp_rate_div if config is not None else 1)
    )
    samp_sym = (
        int(args.samp_sym)
        if args.samp_sym is not None
        else (config.rf_usrp.samp_sym if config is not None else 4)
    )
    gain_db = (
        float(args.gain)
        if args.gain is not None
        else (config.rf_usrp.rx_gain_db if config is not None else 40.0)
    )
    antenna = (
        args.antenna
        if args.antenna is not None
        else (config.rf_usrp.antenna if config is not None else "TX/RX")
    )
    bandwidth_mhz = float(args.bandwidth) if args.bandwidth is not None else None
    clock_sync = (
        args.clock_sync
        if args.clock_sync is not None
        else (config.rf_usrp.clock_sync if config is not None else "independent")
    )
    differential_encoding = (
        bool(args.differential)
        if args.differential is not None
        else (config.tx_reference.differential_encoding if config is not None else False)
    )

    if args.usrp_args is not None:
        usrp_args = args.usrp_args.strip()
        target_serial = extract_serial_from_usrp_args(usrp_args)
    elif config is not None and config.rf_usrp.rx_usrp_serial.strip():
        rx_serial = config.rf_usrp.rx_usrp_serial.strip()
        usrp_args = f"serial={rx_serial}"
        target_serial = rx_serial
    else:
        usrp_args = ""
        target_serial = None

    if args.rx_usb_port is not None:
        rx_usb_port = args.rx_usb_port.strip()
    elif config is not None:
        rx_usb_port = config.rf_usrp.rx_usb_port.strip()
    else:
        rx_usb_port = ""

    _validate_resolved_capture_params(
        parser=parser,
        distance_km=distance_km,
        optical_noise_db=optical_noise_db,
        power_dbm=power_dbm,
        freq_mhz=freq_mhz,
        max_sample_rate_mhz=max_sample_rate_mhz,
        samp_rate_div=samp_rate_div,
        samp_sym=samp_sym,
        gain_db=gain_db,
        antenna=antenna,
        bandwidth_mhz=bandwidth_mhz,
        n_skip_symbols=int(args.n_skip_symbols),
        n_save_symbols=int(args.n_save_symbols),
        repeat=int(args.repeat),
        retries=int(args.retries),
        cooldown=float(args.cooldown),
        reset_cooldown=float(args.reset_cooldown),
        startup_timeout=float(args.startup_timeout),
        wall_timeout=float(args.wall_timeout),
        max_burst_overflows=int(args.max_burst_overflows),
        max_clipping_ratio=float(args.max_clipping_ratio),
        min_rms_dbfs=float(args.min_rms_dbfs),
    )

    if output_dir_str:
        dest_dir = Path(output_dir_str)
    else:
        assert campaign_dir is not None
        dest_dir = campaign_dir / f"{format_p_float(distance_km)}km"
    dest_dir.mkdir(parents=True, exist_ok=True)

    bits_per_symbol = _BITS_PER_SYMBOL[technology]
    freq_hz = freq_mhz * 1e6
    max_sample_rate_hz = max_sample_rate_mhz * 1e6
    samp_rate_hz = max_sample_rate_hz / samp_rate_div
    bandwidth_hz = (bandwidth_mhz * 1e6) if bandwidth_mhz is not None else None
    n_skip_samples = int(args.n_skip_symbols) * samp_sym
    n_save_samples = int(args.n_save_symbols) * samp_sym

    uhd_python = resolve_uhd_python(explicit=args.uhd_python, backend=args.backend)
    git_info = get_git_provenance()
    git_commit = str(git_info.get("git_commit", "unknown"))
    tx_ref_sha256 = _resolve_tx_ref_sha256(technology, campaign_dir, config)

    successes = 0
    repeat_total = int(args.repeat)
    max_retries = int(args.retries)

    for rep_idx in range(1, repeat_total + 1):
        if repeat_total > 1:
            logger.info("--- Starting raw capture %d/%d ---", rep_idx, repeat_total)

        iq_path = build_capture_filepath(
            out_dir=dest_dir,
            power_dbm=power_dbm,
            distance_km=distance_km,
            optical_noise_db=optical_noise_db,
            freq_hz=freq_hz,
            max_sample_rate_hz=max_sample_rate_hz,
            samp_rate_div=samp_rate_div,
            samp_sym=samp_sym,
            bits_per_symbol=bits_per_symbol,
            snr_db=None,
            optical_noise_metric=optical_noise_metric,
            extension=".complex64",
        )
        meta_path = iq_path.with_suffix(".meta.json")

        worker_cmd: List[str] = [
            uhd_python,
            str(_WORKER_SCRIPT),
            "--freq-hz",
            str(freq_hz),
            "--samp-rate-hz",
            str(samp_rate_hz),
            "--gain-db",
            str(gain_db),
            "--antenna",
            antenna,
            "--n-skip-samples",
            str(n_skip_samples),
            "--n-save-samples",
            str(n_save_samples),
            "--sps",
            str(samp_sym),
            "--usrp-args",
            usrp_args,
            "--clock-sync",
            clock_sync,
            "--backend",
            args.backend,
            "--output-iq",
            str(iq_path),
            "--telemetry-out",
            str(meta_path),
            "--max-burst-overflows",
            str(args.max_burst_overflows),
            "--max-clipping-ratio",
            str(args.max_clipping_ratio),
            "--min-rms-dbfs",
            str(args.min_rms_dbfs),
            "--capture-mode",
            capture_mode,
        ]
        if bandwidth_hz is not None:
            worker_cmd.extend(["--bandwidth-hz", str(bandwidth_hz)])

        repeat_ok = False
        usb_reset_used = False

        for attempt in range(1, max_retries + 1):
            if attempt > 1:
                logger.info(
                    "Retrying raw capture %d/%d (attempt %d/%d)...",
                    rep_idx,
                    repeat_total,
                    attempt,
                    max_retries,
                )

            result: CaptureRunResult = run_capture_subprocess(
                worker_cmd,
                mode="finite_burst",
                startup_timeout=float(args.startup_timeout),
                wall_timeout=float(args.wall_timeout),
            )

            if result.returncode == EXIT_OK and not result.timed_out:
                telemetry = _read_telemetry_json(meta_path)
                if not telemetry:
                    telemetry = {
                        "status": "ok",
                        "qc": {},
                        "qc_passed": True,
                        "uhd_overflows_burst": 0,
                        "uhd_overflows_warmup": 0,
                        "lo_locked": None,
                        "sample_rate": samp_rate_hz,
                        "frequency": freq_hz,
                    }

                retries_used = attempt - 1
                telemetry["setpoint"] = {
                    "distance_km": distance_km,
                    "optical_noise_db": optical_noise_db,
                    "optical_noise_metric": optical_noise_metric,
                    "power_dbm": power_dbm,
                    "technology": technology,
                }
                telemetry["retries"] = retries_used
                telemetry["usb_reset_used"] = usb_reset_used
                telemetry["runner_stderr_overflows"] = int(result.uhd_overflow_markers)
                telemetry["tx_ref_sha256"] = tx_ref_sha256
                telemetry["differential_encoding"] = differential_encoding
                telemetry["git_commit"] = git_commit
                _atomic_write_json(meta_path, telemetry)

                qc_dict = (
                    telemetry.get("qc")
                    if isinstance(telemetry.get("qc"), Mapping)
                    else {}
                )
                jsonl_record: Dict[str, Any] = {
                    "filename": iq_path.name,
                    "meta_file": meta_path.name,
                    "datetime": telemetry.get("datetime"),
                    "status": telemetry.get("status", "ok"),
                    "technology": technology,
                    "distance_km": distance_km,
                    "optical_noise_metric": optical_noise_metric,
                    "optical_noise_db": optical_noise_db,
                    "power_dbm": power_dbm,
                    "sample_rate": telemetry.get("sample_rate", samp_rate_hz),
                    "frequency": telemetry.get("frequency", freq_hz),
                    "lo_locked": telemetry.get("lo_locked"),
                    "uhd_overflows_warmup": telemetry.get("uhd_overflows_warmup", 0),
                    "uhd_overflows_burst": telemetry.get("uhd_overflows_burst", 0),
                    "runner_stderr_overflows": int(result.uhd_overflow_markers),
                    "rms_dbfs": qc_dict.get("rms_dbfs"),
                    "clipping_fraction": qc_dict.get("clipping_fraction"),
                    "burst_sha256": qc_dict.get("burst_sha256"),
                    "num_samples": qc_dict.get("num_samples"),
                    "qc_passed": telemetry.get("qc_passed", True),
                    "retries": retries_used,
                    "usb_reset_used": usb_reset_used,
                    "tx_ref_sha256": tx_ref_sha256,
                    "differential_encoding": differential_encoding,
                    "git_commit": git_commit,
                }
                append_capture_jsonl(dest_dir / "captures.jsonl", jsonl_record)

                print(
                    _format_qc_summary(
                        iq_path.name, telemetry, result.uhd_overflow_markers
                    )
                )
                repeat_ok = True
                break

            if result.returncode == EXIT_CLI_ERROR:
                logger.error(
                    "Worker rejected CLI arguments (exit %d); aborting immediately "
                    "without retry or USB reset.\n%s",
                    EXIT_CLI_ERROR,
                    result.output_tail,
                )
                raise SystemExit(EXIT_CLI_ERROR)

            if result.returncode == EXIT_QC_FAILED and not result.timed_out:
                failed_meta = _read_telemetry_json(meta_path)
                reasons = failed_meta.get("qc_reasons", [])
                logger.warning(
                    "Burst failed QC on attempt %d/%d (reasons: %s); retrying without USB reset.",
                    attempt,
                    max_retries,
                    reasons or "see telemetry",
                )
                if attempt < max_retries:
                    time.sleep(float(args.cooldown))
                continue

            if (
                result.returncode == EXIT_UHD_ERROR
                or result.timed_out
                or result.device_error_detected
            ):
                logger.warning(
                    "UHD/USRP failure on attempt %d/%d (exit=%d, timed_out=%s).",
                    attempt,
                    max_retries,
                    result.returncode,
                    result.timed_out,
                )
                if attempt < max_retries:
                    reset_ok = reset_usrp_usb(
                        target_serial=target_serial,
                        target_usb_port=rx_usb_port or None,
                        allow_reset_all=bool(args.allow_reset_all),
                    )
                    if reset_ok:
                        usb_reset_used = True
                        time.sleep(
                            max(float(args.cooldown), float(args.reset_cooldown))
                        )
                    else:
                        time.sleep(float(args.cooldown))
                continue

            logger.warning(
                "Worker exited unexpectedly with code %d on attempt %d/%d.",
                result.returncode,
                attempt,
                max_retries,
            )
            if attempt < max_retries:
                time.sleep(float(args.cooldown))

        if repeat_ok:
            successes += 1
        else:
            logger.error(
                "Capture %d/%d failed after %d attempt(s).",
                rep_idx,
                repeat_total,
                max_retries,
            )

        if rep_idx < repeat_total and float(args.cooldown) > 0.0:
            time.sleep(float(args.cooldown))

    if args.sync_readme:
        readme_root = campaign_dir if campaign_dir is not None else dest_dir
        sync_campaign_readme(readme_root)

    if successes < repeat_total:
        logger.error(
            "Sweep finished with failures: %d/%d captures succeeded.",
            successes,
            repeat_total,
        )
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level acquisition CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python3 -m common.acquisition.cli",
        description="OptNET ML Unified Acquisition CLI (init-campaign, capture-raw, sync-readme)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. init-campaign
    init_parser = subparsers.add_parser(
        "init-campaign",
        help="Scaffold a validated experiment.toml campaign configuration.",
    )
    init_parser.add_argument(
        "-d",
        "--campaign-dir",
        type=str,
        required=True,
        help="Target campaign root directory.",
    )
    init_parser.add_argument(
        "--technology",
        type=str,
        choices=("rof_qpsk", "rof_16qam"),
        default="rof_qpsk",
        help="Modulation technology (default: rof_qpsk).",
    )
    init_parser.add_argument(
        "--optical-source",
        type=str,
        choices=("dfb", "uspl"),
        default="dfb",
        help="Optical source type (default: dfb).",
    )
    init_parser.add_argument(
        "--operator",
        type=str,
        default="",
        help="Operator name or username.",
    )
    init_parser.add_argument(
        "--objective",
        type=str,
        default="",
        help="Short experimental objective description.",
    )
    init_parser.add_argument(
        "--capture-mode",
        type=str,
        choices=("usrp_rx_raw", "usrp_rx_headless", "usrp_rx_gui"),
        default="usrp_rx_raw",
        help="Acquisition capture mode (default: usrp_rx_raw).",
    )
    init_parser.add_argument(
        "--optical-noise-metric",
        type=str,
        choices=("osnr", "otnr"),
        default=None,
        help="Optical noise metric (default: otnr for uspl, osnr for dfb).",
    )
    init_parser.add_argument(
        "--tx-ref",
        type=str,
        default=None,
        help="Path to transmitted reference bit file.",
    )
    init_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing experiment.toml atomically.",
    )
    init_parser.add_argument(
        "--differential",
        action="store_true",
        help="Record differential_encoding = true in [tx_reference].",
    )

    # 2. capture-raw
    cap_parser = subparsers.add_parser(
        "capture-raw",
        help="Capture raw complex64 USRP bursts with in-RAM QC and scoped auto-recovery.",
    )
    cap_parser.add_argument(
        "-c",
        "--campaign-dir",
        type=str,
        default=None,
        help="Optional campaign directory (reads experiment.toml if present).",
    )
    cap_parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Optional explicit output directory (enables ad-hoc capture without experiment.toml).",
    )
    cap_parser.add_argument(
        "--distance",
        type=float,
        required=True,
        help="Fiber distance in km.",
    )
    cap_parser.add_argument(
        "--osnr",
        "--optical-noise",
        dest="optical_noise",
        type=float,
        required=True,
        help="Optical noise metric value (OSNR or OTNR) in dB.",
    )
    cap_parser.add_argument(
        "--power",
        type=float,
        default=None,
        help="Optical launch power in dBm (default: from experiment.toml or 0.0).",
    )
    cap_parser.add_argument(
        "--optical-noise-metric",
        type=str,
        choices=("osnr", "otnr"),
        default=None,
        help="Optical noise metric label (default: from experiment.toml or osnr).",
    )
    cap_parser.add_argument(
        "--technology",
        type=str,
        choices=("rof_qpsk", "rof_16qam"),
        default=None,
        help="Modulation technology for bitrate calculation (default: from experiment.toml or rof_qpsk).",
    )
    cap_parser.add_argument(
        "--freq",
        type=float,
        default=None,
        help="RF center frequency in MHz (default: from experiment.toml or 650.0).",
    )
    cap_parser.add_argument(
        "--max-sample-rate",
        type=float,
        default=None,
        help="Base USRP sample rate in MHz (default: from experiment.toml or 61.44).",
    )
    cap_parser.add_argument(
        "--samp-rate-div",
        type=int,
        default=None,
        help="Sample rate decimation divisor (default: from experiment.toml or 1).",
    )
    cap_parser.add_argument(
        "--samp-sym",
        type=int,
        default=None,
        help="Samples per symbol (default: from experiment.toml or 4).",
    )
    cap_parser.add_argument(
        "--gain",
        type=float,
        default=None,
        help="RX USRP gain in dB (default: from experiment.toml or 40.0).",
    )
    cap_parser.add_argument(
        "--antenna",
        type=str,
        default=None,
        help="RX antenna port name (default: from experiment.toml or TX/RX).",
    )
    cap_parser.add_argument(
        "--bandwidth",
        type=float,
        default=None,
        help="Optional analog RX front-end bandwidth in MHz.",
    )
    cap_parser.add_argument(
        "--n-skip-symbols",
        type=int,
        default=655360,
        help="Initial warmup symbols to skip before recording (default: 655360).",
    )
    cap_parser.add_argument(
        "--n-save-symbols",
        type=int,
        default=327680,
        help="Number of symbols to save per burst (default: 327680).",
    )
    cap_parser.add_argument(
        "--usrp-args",
        type=str,
        default=None,
        help="UHD device args string (default: serial=<rx_usrp_serial> from experiment.toml or '').",
    )
    cap_parser.add_argument(
        "--rx-usb-port",
        type=str,
        default=None,
        help="Linux sysfs USB port for scoped RX USRP reset (default: from experiment.toml or '').",
    )
    cap_parser.add_argument(
        "--allow-reset-all",
        action="store_true",
        help="Explicitly allow resetting all connected Ettus/NI USRPs if no target selector is set.",
    )
    cap_parser.add_argument(
        "--clock-sync",
        type=str,
        choices=("independent", "10mhz_pps"),
        default=None,
        help="Clock/time discipline mode (default: from experiment.toml or independent).",
    )
    cap_parser.add_argument(
        "--backend",
        type=str,
        choices=("auto", "uhd", "gr_uhd"),
        default="auto",
        help="UHD capture backend preference (default: auto).",
    )
    cap_parser.add_argument(
        "--uhd-python",
        type=str,
        default=None,
        help="Explicit Python interpreter with UHD/GNU Radio bindings (overrides OPTNET_UHD_PYTHON).",
    )
    cap_parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of bursts to capture at this setpoint (default: 1).",
    )
    cap_parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Maximum attempts per burst on UHD or QC failure (default: 3).",
    )
    cap_parser.add_argument(
        "--cooldown",
        type=float,
        default=1.0,
        help="Cooldown in seconds between retries/repeats (default: 1.0).",
    )
    cap_parser.add_argument(
        "--reset-cooldown",
        type=float,
        default=5.0,
        help="Cooldown in seconds after a software USB reset (default: 5.0).",
    )
    cap_parser.add_argument(
        "--startup-timeout",
        type=float,
        default=20.0,
        help="Startup timeout in seconds for worker subprocess (default: 20.0).",
    )
    cap_parser.add_argument(
        "--wall-timeout",
        type=float,
        default=120.0,
        help="Maximum total wall runtime in seconds per worker attempt (default: 120.0).",
    )
    cap_parser.add_argument(
        "--max-burst-overflows",
        type=int,
        default=0,
        help="Maximum tolerated in-burst UHD overflows (default: 0).",
    )
    cap_parser.add_argument(
        "--max-clipping-ratio",
        type=float,
        default=0.01,
        help="Maximum tolerated I/Q clipping fraction in [0, 1] (default: 0.01).",
    )
    cap_parser.add_argument(
        "--min-rms-dbfs",
        type=float,
        default=-70.0,
        help="Minimum acceptable burst RMS level in dBFS (default: -70.0).",
    )
    cap_parser.add_argument(
        "--sync-readme",
        action="store_true",
        help="Automatically update README.md inventory after the capture sweep.",
    )
    cap_parser.add_argument(
        "--differential",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Record differential_encoding provenance in capture metadata (default: from experiment.toml or false).",
    )

    # 3. sync-readme
    sync_parser = subparsers.add_parser(
        "sync-readme",
        help="Update the automated dataset inventory block in a campaign README.md.",
    )
    sync_parser.add_argument(
        "-d",
        "--campaign-dir",
        type=str,
        required=True,
        help="Path to the campaign directory.",
    )
    sync_parser.add_argument(
        "--readme",
        type=str,
        default=None,
        help="Optional explicit README.md path (default: <campaign_dir>/README.md).",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entrypoint for ``python3 -m common.acquisition.cli``."""
    _configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init-campaign":
        _handle_init_campaign(args)
    elif args.command == "capture-raw":
        _handle_capture_raw(args, parser)
    elif args.command == "sync-readme":
        _handle_sync_readme(args)
    else:  # pragma: no cover - guarded by argparse required subcommand
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
