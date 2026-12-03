"""Optional campaign schema (experiment.toml), provenance snapshot, JSONL logging, and README sync."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import statistics
import subprocess
from tempfile import NamedTemporaryFile
import tomllib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..metadata import parse_filename_metadata
from ..validation import DISTANCE_PATTERN, validate_dataset_dir

logger = logging.getLogger(__name__)

CAMPAIGN_SCHEMA_VERSION = 1
DEFAULT_CAMPAIGN_FILENAME = "experiment.toml"
AUTO_INVENTORY_START = "<!-- OPTNET:AUTO-INVENTORY:START -->"
AUTO_INVENTORY_END = "<!-- OPTNET:AUTO-INVENTORY:END -->"

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SHA256_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_CLIPPING_ANOMALY_THRESHOLD = 0.01

_VALID_TECHNOLOGIES = ("rof_qpsk", "rof_16qam")
_VALID_OPTICAL_SOURCES = ("dfb", "uspl")
_VALID_CAPTURE_MODES = ("usrp_rx_raw", "usrp_rx_headless", "usrp_rx_gui")
_VALID_OPTICAL_NOISE_METRICS = ("osnr", "otnr")
_VALID_CLOCK_SYNCS = ("independent", "10mhz_pps")
_VALID_SEQUENCE_TYPES = ("prbs17", "csprng", "whitened_payload")

_DEFAULT_TX_REF_PATHS = {
    "rof_qpsk": "qpsk_src/data/tx.txt",
    "rof_16qam": "16qam_src/data/tx.txt",
}

_ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "experiment",
        "optical_bench",
        "rf_usrp",
        "tx_reference",
        "notes",
    }
)
_ALLOWED_EXPERIMENT_KEYS = frozenset(
    {
        "name",
        "technology",
        "optical_source",
        "capture_mode",
        "optical_noise_metric",
        "operator",
        "objective",
    }
)
_ALLOWED_OPTICAL_BENCH_KEYS = frozenset(
    {
        "laser_current_ma",
        "aawg_channel",
        "lna_enabled",
        "edfa_gains_db",
        "mzm_bias_v",
        "fiber_distances_km",
        "attenuator_step_db",
    }
)
_ALLOWED_RF_USRP_KEYS = frozenset(
    {
        "tx_usrp_serial",
        "rx_usrp_serial",
        "rx_usb_port",
        "center_freq_mhz",
        "max_sample_rate_mhz",
        "samp_rate_div",
        "samp_sym",
        "rrc_beta",
        "tx_gain_db",
        "rx_gain_db",
        "antenna",
        "clock_sync",
    }
)
_ALLOWED_TX_REFERENCE_KEYS = frozenset(
    {
        "path",
        "sequence_type",
        "sha256",
        "num_bits",
        "differential_encoding",
    }
)


@dataclass(frozen=True)
class ExperimentMeta:
    """High-level experimental campaign metadata."""

    name: str
    technology: str
    optical_source: str
    capture_mode: str = "usrp_rx_raw"
    optical_noise_metric: str = "osnr"
    operator: str = ""
    objective: str = ""


@dataclass(frozen=True)
class OpticalBenchConfig:
    """Optional optical bench parameters; all fields default to unset/empty."""

    laser_current_ma: Optional[float] = None
    aawg_channel: Optional[str] = None
    lna_enabled: Optional[bool] = None
    edfa_gains_db: Tuple[float, ...] = ()
    mzm_bias_v: Optional[float] = None
    fiber_distances_km: Tuple[float, ...] = ()
    attenuator_step_db: Optional[float] = None


@dataclass(frozen=True)
class RfUsrpConfig:
    """RF carrier, USRP hardware, and baseband sampling settings."""

    tx_usrp_serial: str = ""
    rx_usrp_serial: str = ""
    rx_usb_port: str = ""
    center_freq_mhz: float = 650.0
    max_sample_rate_mhz: float = 61.44
    samp_rate_div: int = 1
    samp_sym: int = 4
    rrc_beta: float = 0.35
    tx_gain_db: float = 40.0
    rx_gain_db: float = 40.0
    antenna: str = "TX/RX"
    clock_sync: str = "independent"


@dataclass(frozen=True)
class TxReferenceConfig:
    """Transmitted bit-sequence reference metadata."""

    path: str = "qpsk_src/data/tx.txt"
    sequence_type: str = "prbs17"
    sha256: str = ""
    num_bits: Optional[int] = None
    differential_encoding: bool = False


@dataclass(frozen=True)
class CampaignConfig:
    """Validated representation of an ``experiment.toml`` campaign manifest."""

    schema_version: int
    experiment: ExperimentMeta
    optical_bench: OpticalBenchConfig
    rf_usrp: RfUsrpConfig
    tx_reference: TxReferenceConfig
    notes: Dict[str, Any] = field(default_factory=dict)


def _json_default(obj: Any) -> Any:
    """Fallback JSON serializer for TOML temporal values and Paths."""
    if isinstance(obj, (datetime, date, time)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _toml_quote(value: str) -> str:
    """Quote a Python string as a valid TOML 1.0 basic string."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _atomic_write_text(target: Path, content: str) -> Path:
    """Atomically write UTF-8 text to ``target`` using fsync and ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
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
            fh.write(content)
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


def _check_unknown_keys(
    section_data: Mapping[str, Any],
    allowed_keys: frozenset[str],
    context: str,
) -> None:
    """Raise ``ValueError`` if ``section_data`` contains keys outside ``allowed_keys``."""
    unknown = sorted(set(section_data.keys()) - allowed_keys)
    if unknown:
        raise ValueError(f"Unknown keys in {context}: {', '.join(unknown)}")


def _require_str(value: Any, field_name: str, *, non_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    if non_empty and not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_enum(value: Any, field_name: str, valid_values: Sequence[str]) -> str:
    text = _require_str(value, field_name, non_empty=True)
    if text not in valid_values:
        raise ValueError(
            f"Invalid {field_name} {text!r}; expected one of {tuple(valid_values)}"
        )
    return text


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {type(value).__name__}")
    return value


def _require_int(
    value: Any,
    field_name: str,
    *,
    positive: bool = False,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    if positive and value <= 0:
        raise ValueError(f"{field_name} must be > 0, got {value}")
    return value


def _require_float(
    value: Any,
    field_name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if positive and fval <= 0.0:
        raise ValueError(f"{field_name} must be > 0, got {fval}")
    if non_negative and fval < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {fval}")
    return fval


def _require_float_tuple(
    value: Any,
    field_name: str,
    *,
    non_negative: bool = False,
) -> Tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{field_name} must be a list of numbers, got {type(value).__name__}"
        )
    return tuple(
        _require_float(item, f"{field_name}[{idx}]", non_negative=non_negative)
        for idx, item in enumerate(value)
    )


def _require_section_mapping(
    raw: Mapping[str, Any],
    section_name: str,
    *,
    required: bool = False,
) -> Mapping[str, Any]:
    if section_name not in raw:
        if required:
            raise ValueError(f"Missing required [{section_name}] section")
        return {}
    section = raw[section_name]
    if not isinstance(section, Mapping):
        raise ValueError(
            f"[{section_name}] must be a table, got {type(section).__name__}"
        )
    return section


def _parse_campaign_dict(raw: Mapping[str, Any]) -> CampaignConfig:
    """Strictly validate a parsed TOML mapping into a ``CampaignConfig``."""
    _check_unknown_keys(raw, _ALLOWED_TOP_LEVEL_KEYS, "top-level config")

    if "schema_version" not in raw:
        raise ValueError("Missing required key 'schema_version'")
    schema_version = _require_int(raw["schema_version"], "schema_version", positive=True)
    if schema_version != CAMPAIGN_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {schema_version}; "
            f"expected {CAMPAIGN_SCHEMA_VERSION}"
        )

    # [experiment]
    exp_raw = _require_section_mapping(raw, "experiment", required=True)
    _check_unknown_keys(exp_raw, _ALLOWED_EXPERIMENT_KEYS, "[experiment]")
    for req_key in ("name", "technology", "optical_source"):
        if req_key not in exp_raw:
            raise ValueError(f"Missing required key 'experiment.{req_key}'")

    experiment = ExperimentMeta(
        name=_require_str(exp_raw["name"], "experiment.name", non_empty=True),
        technology=_require_enum(
            exp_raw["technology"], "experiment.technology", _VALID_TECHNOLOGIES
        ),
        optical_source=_require_enum(
            exp_raw["optical_source"],
            "experiment.optical_source",
            _VALID_OPTICAL_SOURCES,
        ),
        capture_mode=_require_enum(
            exp_raw.get("capture_mode", "usrp_rx_raw"),
            "experiment.capture_mode",
            _VALID_CAPTURE_MODES,
        ),
        optical_noise_metric=_require_enum(
            exp_raw.get("optical_noise_metric", "osnr"),
            "experiment.optical_noise_metric",
            _VALID_OPTICAL_NOISE_METRICS,
        ),
        operator=_require_str(exp_raw.get("operator", ""), "experiment.operator"),
        objective=_require_str(exp_raw.get("objective", ""), "experiment.objective"),
    )

    # [optical_bench]
    bench_raw = _require_section_mapping(raw, "optical_bench", required=False)
    _check_unknown_keys(bench_raw, _ALLOWED_OPTICAL_BENCH_KEYS, "[optical_bench]")
    optical_bench = OpticalBenchConfig(
        laser_current_ma=(
            _require_float(
                bench_raw["laser_current_ma"],
                "optical_bench.laser_current_ma",
                non_negative=True,
            )
            if "laser_current_ma" in bench_raw
            else None
        ),
        aawg_channel=(
            _require_str(bench_raw["aawg_channel"], "optical_bench.aawg_channel")
            if "aawg_channel" in bench_raw
            else None
        ),
        lna_enabled=(
            _require_bool(bench_raw["lna_enabled"], "optical_bench.lna_enabled")
            if "lna_enabled" in bench_raw
            else None
        ),
        edfa_gains_db=(
            _require_float_tuple(
                bench_raw["edfa_gains_db"], "optical_bench.edfa_gains_db"
            )
            if "edfa_gains_db" in bench_raw
            else ()
        ),
        mzm_bias_v=(
            _require_float(bench_raw["mzm_bias_v"], "optical_bench.mzm_bias_v")
            if "mzm_bias_v" in bench_raw
            else None
        ),
        fiber_distances_km=(
            _require_float_tuple(
                bench_raw["fiber_distances_km"],
                "optical_bench.fiber_distances_km",
                non_negative=True,
            )
            if "fiber_distances_km" in bench_raw
            else ()
        ),
        attenuator_step_db=(
            _require_float(
                bench_raw["attenuator_step_db"],
                "optical_bench.attenuator_step_db",
                positive=True,
            )
            if "attenuator_step_db" in bench_raw
            else None
        ),
    )

    # [rf_usrp]
    rf_raw = _require_section_mapping(raw, "rf_usrp", required=False)
    _check_unknown_keys(rf_raw, _ALLOWED_RF_USRP_KEYS, "[rf_usrp]")
    rrc_beta = _require_float(rf_raw.get("rrc_beta", 0.35), "rf_usrp.rrc_beta")
    if not (0.0 <= rrc_beta <= 1.0):
        raise ValueError(f"rf_usrp.rrc_beta must be in [0.0, 1.0], got {rrc_beta}")

    rf_usrp = RfUsrpConfig(
        tx_usrp_serial=_require_str(
            rf_raw.get("tx_usrp_serial", ""), "rf_usrp.tx_usrp_serial"
        ),
        rx_usrp_serial=_require_str(
            rf_raw.get("rx_usrp_serial", ""), "rf_usrp.rx_usrp_serial"
        ),
        rx_usb_port=_require_str(rf_raw.get("rx_usb_port", ""), "rf_usrp.rx_usb_port"),
        center_freq_mhz=_require_float(
            rf_raw.get("center_freq_mhz", 650.0),
            "rf_usrp.center_freq_mhz",
            positive=True,
        ),
        max_sample_rate_mhz=_require_float(
            rf_raw.get("max_sample_rate_mhz", 61.44),
            "rf_usrp.max_sample_rate_mhz",
            positive=True,
        ),
        samp_rate_div=_require_int(
            rf_raw.get("samp_rate_div", 1),
            "rf_usrp.samp_rate_div",
            positive=True,
        ),
        samp_sym=_require_int(
            rf_raw.get("samp_sym", 4),
            "rf_usrp.samp_sym",
            positive=True,
        ),
        rrc_beta=rrc_beta,
        tx_gain_db=_require_float(
            rf_raw.get("tx_gain_db", 40.0), "rf_usrp.tx_gain_db"
        ),
        rx_gain_db=_require_float(
            rf_raw.get("rx_gain_db", 40.0), "rf_usrp.rx_gain_db"
        ),
        antenna=_require_str(
            rf_raw.get("antenna", "TX/RX"), "rf_usrp.antenna", non_empty=True
        ),
        clock_sync=_require_enum(
            rf_raw.get("clock_sync", "independent"),
            "rf_usrp.clock_sync",
            _VALID_CLOCK_SYNCS,
        ),
    )

    # [tx_reference]
    tx_raw = _require_section_mapping(raw, "tx_reference", required=False)
    _check_unknown_keys(tx_raw, _ALLOWED_TX_REFERENCE_KEYS, "[tx_reference]")
    tx_reference = TxReferenceConfig(
        path=_require_str(
            tx_raw.get("path", "qpsk_src/data/tx.txt"), "tx_reference.path"
        ),
        sequence_type=_require_enum(
            tx_raw.get("sequence_type", "prbs17"),
            "tx_reference.sequence_type",
            _VALID_SEQUENCE_TYPES,
        ),
        sha256=_require_str(tx_raw.get("sha256", ""), "tx_reference.sha256"),
        num_bits=(
            _require_int(tx_raw["num_bits"], "tx_reference.num_bits", positive=True)
            if "num_bits" in tx_raw
            else None
        ),
        differential_encoding=_require_bool(
            tx_raw.get("differential_encoding", False),
            "tx_reference.differential_encoding",
        ),
    )

    # [notes] permits arbitrary researcher notes
    notes_raw = _require_section_mapping(raw, "notes", required=False)
    notes = dict(notes_raw)

    return CampaignConfig(
        schema_version=schema_version,
        experiment=experiment,
        optical_bench=optical_bench,
        rf_usrp=rf_usrp,
        tx_reference=tx_reference,
        notes=notes,
    )


def load_campaign_config(toml_path: Path | str) -> CampaignConfig:
    """Load and strictly validate an ``experiment.toml`` campaign configuration.

    Args:
        toml_path: Path to the TOML campaign configuration file.

    Returns:
        Validated ``CampaignConfig`` instance.

    Raises:
        FileNotFoundError: If ``toml_path`` does not exist.
        ValueError: If the path is a directory, TOML syntax is invalid, unknown
            keys exist outside ``[notes]``, or any field fails validation.
    """
    path = Path(toml_path)
    if not path.exists():
        raise FileNotFoundError(f"Campaign config file not found: {path}")
    if path.is_dir():
        raise ValueError(f"Expected a TOML file, got directory: {path}")

    with open(path, "rb") as fh:
        raw = tomllib.load(fh)

    return _parse_campaign_dict(raw)


def init_campaign_toml(
    campaign_dir: Path | str,
    technology: str = "rof_qpsk",
    optical_source: str = "dfb",
    operator: str = "",
    objective: str = "",
    capture_mode: str = "usrp_rx_raw",
    optical_noise_metric: Optional[str] = None,
    tx_ref_path: Optional[str] = None,
    overwrite: bool = False,
    differential_encoding: bool = False,
) -> Path:
    """Initialize a well-commented, immediately valid ``experiment.toml`` file.

    Args:
        campaign_dir: Target campaign directory (created if missing).
        technology: Modulation technology (``"rof_qpsk"`` or ``"rof_16qam"``).
        optical_source: Optical source (``"dfb"`` or ``"uspl"``).
        operator: Optional operator name or username.
        objective: Optional campaign objective description.
        capture_mode: Acquisition mode (``"usrp_rx_raw"``, ``"usrp_rx_headless"``,
            or ``"usrp_rx_gui"``).
        optical_noise_metric: Optical noise metric (``"osnr"`` or ``"otnr"``).
            Defaults to ``"otnr"`` when ``optical_source == "uspl"``, else ``"osnr"``.
        tx_ref_path: Path to TX reference bit file. Defaults to
            ``"qpsk_src/data/tx.txt"`` for ``rof_qpsk`` and
            ``"16qam_src/data/tx.txt"`` for ``rof_16qam``.
        overwrite: If True, atomically replace an existing ``experiment.toml``.

    Returns:
        Path to the written ``experiment.toml`` file.

    Raises:
        FileExistsError: If ``experiment.toml`` already exists and ``overwrite=False``.
        ValueError: If any argument is invalid.
    """
    validated_tech = _require_enum(technology, "technology", _VALID_TECHNOLOGIES)
    validated_source = _require_enum(
        optical_source, "optical_source", _VALID_OPTICAL_SOURCES
    )
    validated_mode = _require_enum(capture_mode, "capture_mode", _VALID_CAPTURE_MODES)
    resolved_metric = (
        optical_noise_metric
        if optical_noise_metric is not None
        else ("otnr" if validated_source == "uspl" else "osnr")
    )
    validated_metric = _require_enum(
        resolved_metric, "optical_noise_metric", _VALID_OPTICAL_NOISE_METRICS
    )
    validated_operator = _require_str(operator, "operator")
    validated_objective = _require_str(objective, "objective")
    resolved_tx_ref = _require_str(
        tx_ref_path
        if tx_ref_path is not None
        else _DEFAULT_TX_REF_PATHS[validated_tech],
        "tx_ref_path",
    )
    validated_diff = _require_bool(differential_encoding, "differential_encoding")

    dest_dir = Path(campaign_dir)
    if dest_dir.exists() and not dest_dir.is_dir():
        raise ValueError(f"Campaign path is not a directory: {dest_dir}")

    target = dest_dir / DEFAULT_CAMPAIGN_FILENAME
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"Campaign configuration already exists: {target} (pass overwrite=True to replace)"
        )

    campaign_name = dest_dir.name or dest_dir.resolve().name or "campaign"

    content = (
        "# OptNET ML Experimental Campaign Configuration\n"
        f"schema_version = {CAMPAIGN_SCHEMA_VERSION}\n"
        "\n"
        "[experiment]\n"
        f"name = {_toml_quote(campaign_name)}\n"
        f"technology = {_toml_quote(validated_tech)}\n"
        f"optical_source = {_toml_quote(validated_source)}\n"
        f"capture_mode = {_toml_quote(validated_mode)}\n"
        f"optical_noise_metric = {_toml_quote(validated_metric)}\n"
        f"operator = {_toml_quote(validated_operator)}\n"
        f"objective = {_toml_quote(validated_objective)}\n"
        "\n"
        "[optical_bench]\n"
        "# All optical bench fields are optional; uncomment and fill what applies.\n"
        "# laser_current_ma = 370.0\n"
        '# aawg_channel = "ch24"\n'
        "# lna_enabled = false\n"
        "# edfa_gains_db = [20.0, 15.0]\n"
        "# mzm_bias_v = 2.5\n"
        "# fiber_distances_km = [0.0, 2.0, 20.0]\n"
        "# attenuator_step_db = 0.5\n"
        "\n"
        "[rf_usrp]\n"
        'tx_usrp_serial = ""\n'
        'rx_usrp_serial = ""\n'
        'rx_usb_port = ""\n'
        "center_freq_mhz = 650.0\n"
        "max_sample_rate_mhz = 61.44\n"
        "samp_rate_div = 1\n"
        "samp_sym = 4\n"
        "rrc_beta = 0.35\n"
        "tx_gain_db = 40.0\n"
        "rx_gain_db = 40.0\n"
        'antenna = "TX/RX"\n'
        'clock_sync = "independent"\n'
        "\n"
        "[tx_reference]\n"
        f"path = {_toml_quote(resolved_tx_ref)}\n"
        'sequence_type = "prbs17"\n'
        'sha256 = ""\n'
        "# num_bits = 131071\n"
        f"differential_encoding = {'true' if validated_diff else 'false'}\n"
        "\n"
        "[notes]\n"
        "# Arbitrary researcher notes are allowed in this section.\n"
    )

    # Validate before touching disk, then verify roundtrip after atomic write.
    _parse_campaign_dict(tomllib.loads(content))
    _atomic_write_text(target, content)
    load_campaign_config(target)
    return target


def get_git_provenance(repo_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    """Return Git HEAD commit hash and working-tree dirty state.

    Gracefully returns ``{"git_commit": "unknown", "git_dirty": None}`` if Git
    is unavailable, times out, or ``repo_dir`` is not inside a Git repository.
    """
    cwd = Path(repo_dir) if repo_dir is not None else _REPO_ROOT
    try:
        rev_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if rev_res.returncode != 0:
            return {"git_commit": "unknown", "git_dirty": None}
        commit = rev_res.stdout.strip()
        if not commit:
            return {"git_commit": "unknown", "git_dirty": None}

        status_res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status_res.returncode != 0:
            return {"git_commit": commit, "git_dirty": None}
        return {"git_commit": commit, "git_dirty": bool(status_res.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": "unknown", "git_dirty": None}


def compute_file_sha256(path: Path | str) -> Optional[str]:
    """Stream a file in 1 MiB chunks and return its SHA-256 hex digest, or None if missing."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_tx_reference_path(
    tx_path_str: str, campaign_dir: Path
) -> Optional[Path]:
    """Locate a TX reference file directly, relative to ``campaign_dir``, or relative to repo root."""
    cleaned = tx_path_str.strip()
    if not cleaned:
        return None
    raw = Path(cleaned)
    candidates = [raw]
    if not raw.is_absolute():
        candidates.append(campaign_dir / raw)
        candidates.append(_REPO_ROOT / raw)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def write_campaign_snapshot(
    campaign_dir: Path | str,
    config: CampaignConfig,
    toml_path: Optional[Path | str] = None,
) -> Path:
    """Compute provenance hashes and atomically write ``.campaign_snapshot.json``.

    Args:
        campaign_dir: Campaign root directory.
        config: Validated ``CampaignConfig`` instance.
        toml_path: Optional explicit path to ``experiment.toml`` (defaults to
            ``<campaign_dir>/experiment.toml``).

    Returns:
        Path to ``<campaign_dir>/.campaign_snapshot.json``.
    """
    dest_dir = Path(campaign_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    resolved_tx = _resolve_tx_reference_path(config.tx_reference.path, dest_dir)
    tx_ref_sha256 = compute_file_sha256(resolved_tx) if resolved_tx is not None else None

    resolved_toml = (
        Path(toml_path)
        if toml_path is not None
        else (dest_dir / DEFAULT_CAMPAIGN_FILENAME)
    )
    experiment_toml_sha256 = compute_file_sha256(resolved_toml)

    git_info = get_git_provenance()
    snapshot_payload: Dict[str, Any] = {
        "schema_version": config.schema_version,
        "snapshot_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_toml_sha256": experiment_toml_sha256,
        "tx_ref_sha256": tx_ref_sha256,
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "config": asdict(config),
    }

    snapshot_path = dest_dir / ".campaign_snapshot.json"
    serialized = json.dumps(
        snapshot_payload, indent=2, ensure_ascii=False, default=_json_default
    )
    return _atomic_write_text(snapshot_path, serialized + "\n")


def append_capture_jsonl(log_path: Path | str, record: Dict[str, Any]) -> Path:
    """Append a single compact JSON record to a ``captures.jsonl`` log with fsync."""
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = (
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
            default=_json_default,
        )
        + "\n"
    )
    with open(target, mode="a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())
    return target


def _discover_distance_dirs(campaign_dir: Path) -> List[Path]:
    """Find per-distance subdirectories in numeric distance order."""
    try:
        return validate_dataset_dir(campaign_dir)
    except ValueError:
        pass

    candidates = [
        entry
        for entry in campaign_dir.iterdir()
        if entry.is_dir()
        and (
            (entry / "captures.jsonl").is_file()
            or any(entry.glob("*.manifest.json"))
        )
    ]

    def _sort_key(folder: Path) -> Tuple[float, str]:
        match = DISTANCE_PATTERN.match(folder.name)
        if match:
            dist = float(match.group(1).replace("p", ".").replace("P", "."))
            return (dist, folder.name)
        return (float("inf"), folder.name.lower())

    if candidates:
        return sorted(candidates, key=_sort_key)

    if (campaign_dir / "captures.jsonl").is_file() or any(
        campaign_dir.glob("*.manifest.json")
    ):
        return [campaign_dir]

    return []


def _load_distance_records(dist_dir: Path) -> List[Dict[str, Any]]:
    """Load capture records from ``captures.jsonl`` or fallback ``*.manifest.json`` files."""
    jsonl_path = dist_dir / "captures.jsonl"
    records: List[Dict[str, Any]] = []

    if jsonl_path.is_file():
        with open(jsonl_path, mode="r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping malformed JSONL line %d in %s: %s",
                        line_no,
                        jsonl_path,
                        exc,
                    )
                    continue
                if isinstance(parsed, dict):
                    records.append(parsed)
        return records

    for manifest_path in sorted(dist_dir.glob("*.manifest.json")):
        try:
            with open(manifest_path, mode="r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable manifest %s: %s", manifest_path, exc)
            continue

        if not isinstance(manifest, dict):
            continue
        members = manifest.get("members")
        if isinstance(members, list):
            for item in members:
                if isinstance(item, dict):
                    records.append(item)
        elif isinstance(members, dict):
            for key, item in members.items():
                if isinstance(item, dict):
                    entry = dict(item)
                    entry.setdefault("filename", str(key))
                    records.append(entry)

    return records


def _lookup_field(
    record: Mapping[str, Any],
    keys: Sequence[str],
    sub_sections: Sequence[str] = ("qc", "hardware", "metadata", "capture"),
) -> Any:
    """Look up the first non-None value for ``keys`` at top level or nested sub-dicts."""
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    for sub in sub_sections:
        nested = record.get(sub)
        if isinstance(nested, Mapping):
            for key in keys:
                if key in nested and nested[key] is not None:
                    return nested[key]
    return None


def _as_finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _as_non_bool_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _extract_capture_summary(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize heterogeneous capture/manifest records into uniform QC fields."""
    raw_name = _lookup_field(
        record, ("filename", "file", "capture_file", "stem", "key", "path")
    )
    label = Path(str(raw_name)).name if raw_name else "<unknown>"

    opt_noise = _as_finite_float(
        _lookup_field(
            record, ("optical_noise_db", "osnr_db", "otnr_db", "osnr", "otnr")
        )
    )
    if opt_noise is None and label != "<unknown>":
        parsed_meta = parse_filename_metadata(label, fallback_on_missing=True)
        opt_noise = _as_finite_float(parsed_meta.get("osnr_db"))

    overflows = _as_non_bool_int(
        _lookup_field(record, ("uhd_overflows_burst", "overflows_burst"))
    )
    lo_locked = _lookup_field(record, ("lo_locked",))
    clipping_fraction = _as_finite_float(_lookup_field(record, ("clipping_fraction",)))
    rms_dbfs = _as_finite_float(_lookup_field(record, ("rms_dbfs",)))

    return {
        "label": label,
        "optical_noise_db": opt_noise,
        "uhd_overflows_burst": overflows if overflows is not None else 0,
        "lo_locked": lo_locked,
        "clipping_fraction": clipping_fraction,
        "rms_dbfs": rms_dbfs,
    }


def _resolve_readme_tx_sha256(
    campaign_dir: Path, config: Optional[CampaignConfig]
) -> Optional[str]:
    """Find ``tx_ref_sha256`` from snapshot, config, or on-disk TX reference file."""
    snapshot_path = campaign_dir / ".campaign_snapshot.json"
    if snapshot_path.is_file():
        try:
            with open(snapshot_path, mode="r", encoding="utf-8") as fh:
                snap = json.load(fh)
            if isinstance(snap, dict):
                snap_sha = snap.get("tx_ref_sha256")
                if isinstance(snap_sha, str) and snap_sha.strip():
                    return snap_sha.strip()
        except (OSError, json.JSONDecodeError):
            pass

    if config is not None:
        if config.tx_reference.sha256.strip():
            return config.tx_reference.sha256.strip()
        resolved_tx = _resolve_tx_reference_path(config.tx_reference.path, campaign_dir)
        if resolved_tx is not None:
            return compute_file_sha256(resolved_tx)

    return None


def _build_auto_inventory_block(
    campaign_dir: Path,
    config: Optional[CampaignConfig],
    distance_dirs: Sequence[Path],
) -> str:
    """Render the demarcated Markdown inventory summary, table, and anomalies."""
    lines: List[str] = [AUTO_INVENTORY_START, "## Automated Dataset Inventory", ""]

    tx_sha256 = _resolve_readme_tx_sha256(campaign_dir, config)

    if config is not None:
        eff_rate_mhz = (
            config.rf_usrp.max_sample_rate_mhz / config.rf_usrp.samp_rate_div
        )
        if config.rf_usrp.samp_rate_div == 1:
            rate_desc = f"{eff_rate_mhz:.2f} MS/s"
        else:
            rate_desc = (
                f"{eff_rate_mhz:.2f} MS/s "
                f"({config.rf_usrp.max_sample_rate_mhz:g} / {config.rf_usrp.samp_rate_div})"
            )
        lines.append(f"- **Campaign:** `{config.experiment.name}`")
        lines.append(f"- **Technology:** `{config.experiment.technology}`")
        lines.append(f"- **Optical Source:** `{config.experiment.optical_source}`")
        lines.append(f"- **Capture Mode:** `{config.experiment.capture_mode}`")
        lines.append(
            f"- **Optical Noise Metric:** `{config.experiment.optical_noise_metric.upper()}`"
        )
        lines.append(
            f"- **RF / USRP:** `{rate_desc} @ {config.rf_usrp.center_freq_mhz:g} MHz "
            f"({config.rf_usrp.samp_sym} sps)`"
        )
        if config.experiment.operator.strip():
            lines.append(f"- **Operator:** `{config.experiment.operator.strip()}`")
        if tx_sha256:
            lines.append(f"- **TX Reference SHA-256:** `{tx_sha256}`")
    else:
        campaign_name = campaign_dir.name or campaign_dir.resolve().name or "campaign"
        lines.append(
            f"- **Campaign:** `{campaign_name}` *(ad-hoc — no `{DEFAULT_CAMPAIGN_FILENAME}`)*"
        )
        if tx_sha256:
            lines.append(f"- **TX Reference SHA-256:** `{tx_sha256}`")

    lines.append("")

    anomalies: List[str] = []

    if distance_dirs:
        lines.append(
            "| Distance | Captures | OSNR/OTNR Range (dB) | Overflows (burst) | "
            "Clipped (>1%) | LO Unlocked | Median RMS (dBFS) |"
        )
        lines.append("| :--- | ---: | :--- | ---: | ---: | ---: | ---: |")

        for dist_dir in distance_dirs:
            raw_records = _load_distance_records(dist_dir)
            summaries = [_extract_capture_summary(rec) for rec in raw_records]

            opt_values = [
                s["optical_noise_db"]
                for s in summaries
                if s["optical_noise_db"] is not None
            ]
            if opt_values:
                min_opt = min(opt_values)
                max_opt = max(opt_values)
                opt_range = (
                    f"{min_opt:.2f}"
                    if min_opt == max_opt
                    else f"{min_opt:.2f} - {max_opt:.2f}"
                )
            else:
                opt_range = "N/A"

            overflows_total = sum(
                s["uhd_overflows_burst"]
                for s in summaries
                if s["uhd_overflows_burst"] > 0
            )
            clipped_count = sum(
                1
                for s in summaries
                if s["clipping_fraction"] is not None
                and s["clipping_fraction"] > _CLIPPING_ANOMALY_THRESHOLD
            )
            lo_unlocked_count = sum(
                1 for s in summaries if s["lo_locked"] is False
            )

            rms_values = [
                s["rms_dbfs"] for s in summaries if s["rms_dbfs"] is not None
            ]
            median_rms = (
                f"{statistics.median(rms_values):.2f}" if rms_values else "N/A"
            )

            lines.append(
                f"| `{dist_dir.name}` | {len(summaries)} | {opt_range} | "
                f"{overflows_total} | {clipped_count} | {lo_unlocked_count} | {median_rms} |"
            )

            for s in summaries:
                issues: List[str] = []
                if s["uhd_overflows_burst"] > 0:
                    issues.append(f"uhd_overflows_burst={s['uhd_overflows_burst']}")
                if s["lo_locked"] is False:
                    issues.append("lo_locked=False")
                if (
                    s["clipping_fraction"] is not None
                    and s["clipping_fraction"] > _CLIPPING_ANOMALY_THRESHOLD
                ):
                    issues.append(f"clipping_fraction={s['clipping_fraction']:.4f}")
                if issues:
                    anomalies.append(
                        f"- `{dist_dir.name}/{s['label']}`: {', '.join(issues)}"
                    )
    else:
        lines.append("_No distance folders or capture logs found._")

    lines.append("")
    lines.append("### Anomalies")
    lines.append("")
    if anomalies:
        lines.extend(anomalies)
    else:
        lines.append("- None detected.")

    lines.append(AUTO_INVENTORY_END)
    return "\n".join(lines)


def sync_campaign_readme(
    campaign_dir: Path | str,
    readme_path: Optional[Path | str] = None,
) -> Path:
    """Synchronize the auto-generated dataset inventory block in a campaign ``README.md``.

    Works both with an ``experiment.toml`` file and on ad-hoc capture folders
    containing only ``captures.jsonl`` or ``*.manifest.json`` files. Preserves
    all manual text outside ``AUTO_INVENTORY_START`` and ``AUTO_INVENTORY_END``.

    Args:
        campaign_dir: Path to the campaign root directory.
        readme_path: Optional explicit README target path (defaults to
            ``<campaign_dir>/README.md``).

    Returns:
        Path to the updated ``README.md`` file.

    Raises:
        FileNotFoundError: If ``campaign_dir`` does not exist.
        ValueError: If ``campaign_dir`` is not a directory or existing README
            markers are mismatched/out of order.
    """
    root = Path(campaign_dir)
    if not root.exists():
        raise FileNotFoundError(f"Campaign directory does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Campaign path is not a directory: {root}")

    toml_file = root / DEFAULT_CAMPAIGN_FILENAME
    config: Optional[CampaignConfig] = (
        load_campaign_config(toml_file) if toml_file.is_file() else None
    )

    distance_dirs = _discover_distance_dirs(root)
    auto_block = _build_auto_inventory_block(root, config, distance_dirs)

    target_readme = Path(readme_path) if readme_path is not None else (root / "README.md")

    if target_readme.exists():
        existing = target_readme.read_text(encoding="utf-8")
        has_start = AUTO_INVENTORY_START in existing
        has_end = AUTO_INVENTORY_END in existing

        if has_start and has_end:
            start_idx = existing.index(AUTO_INVENTORY_START)
            end_idx = existing.find(
                AUTO_INVENTORY_END, start_idx + len(AUTO_INVENTORY_START)
            )
            if end_idx == -1:
                raise ValueError(
                    f"Malformed auto-inventory markers in {target_readme}: "
                    "end marker appears before start marker"
                )
            end_after = end_idx + len(AUTO_INVENTORY_END)
            new_content = existing[:start_idx] + auto_block + existing[end_after:]
        elif has_start or has_end:
            raise ValueError(
                f"Malformed auto-inventory markers in {target_readme}: "
                "found only one of start/end markers"
            )
        else:
            prefix = existing.rstrip("\n")
            if prefix:
                new_content = f"{prefix}\n\n{auto_block}\n"
            else:
                new_content = f"{auto_block}\n"
    else:
        title = (
            config.experiment.name
            if config is not None
            else (root.name or root.resolve().name or "Campaign")
        )
        new_content = f"# {title}\n\n{auto_block}\n"

    return _atomic_write_text(target_readme, new_content)
