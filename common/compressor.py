"""Shared distance folder compressor with streaming ZIP64 NPZ archival and external manifests."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple
import zipfile

import numpy as np
import numpy.lib.format

DEFAULT_CAPTURE_MODE = "usrp_rx_gui"
KNOWN_CAPTURE_MODES = ("usrp_rx_gui", "usrp_rx_headless", "usrp_rx_raw")
MANIFEST_SCHEMA_VERSION = 1

_STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB
_COMPLEX64_ITEMSIZE = 8
_ZIP_LOCAL_HEADER_SIZE = 30
_ZIP_LOCAL_HEADER_SIG = b"PK\x03\x04"
_NPY_MAGIC_PREFIX = b"\x93NUMPY"

_TECH_DIR_RE = re.compile(r"^rof_[a-z0-9]+$", re.IGNORECASE)
_ROOT_STOP_NAMES = {
    "datasets",
    "sofa_datasets",
    "results",
    "resultados",
    "hanna_maestria",
    "optnet_ml",
    "lafi_shared",
    "googledrivelafi",
}


def _slugify_segment(text: str) -> str:
    """Normalizes a path segment into lowercase snake_case suitable for filenames."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return cleaned.strip("_")


def infer_scenario_slug(distance_path: Path) -> str:
    """
    Infers a descriptive, self-contained scenario slug from the directory ancestry
    of a distance folder (e.g. ``.../rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24/0km``
    -> ``rof_qpsk_uspl_nlna_step0p5db_370ma_650mhz_ch24``).

    For flat directories without a technology prefix, uses the immediate parent directory name.
    """
    parent = distance_path.resolve().parent
    parts = parent.parts

    # Prefer starting from a technology folder (e.g., rof_qpsk, rof_16qam) if present
    for idx in range(len(parts) - 1, -1, -1):
        if _TECH_DIR_RE.match(parts[idx]):
            segments = [_slugify_segment(p) for p in parts[idx:] if _slugify_segment(p)]
            if segments:
                return "_".join(segments)

    # Otherwise collect up to 2 meaningful non-root parent segments if available,
    # defaulting to the immediate parent folder name.
    parent_slug = _slugify_segment(parent.name)
    if parent_slug and parent_slug not in _ROOT_STOP_NAMES:
        return parent_slug

    return "dataset"


def build_npz_filename(
    distance_path: Path | str,
    capture_mode: str = DEFAULT_CAPTURE_MODE,
    scenario_name: Optional[str] = None,
) -> str:
    """
    Constructs a self-contained NPZ filename embedding capture mode, parent scenario,
    and distance folder name.

    Example:
        ``usrp_rx_gui_rof_qpsk_uspl_nlna_step0p5db_370ma_650mhz_ch24_0km.npz``
    """
    path = Path(distance_path)
    mode_slug = _slugify_segment(capture_mode)
    if not mode_slug:
        raise ValueError(f"Invalid capture_mode: '{capture_mode}'")

    dist_slug = _slugify_segment(path.name)
    if not dist_slug:
        raise ValueError(f"Invalid distance folder name: '{path.name}'")

    if scenario_name is not None:
        scenario_slug = _slugify_segment(scenario_name)
    else:
        scenario_slug = infer_scenario_slug(path)

    if scenario_slug:
        return f"{mode_slug}_{scenario_slug}_{dist_slug}.npz"
    return f"{mode_slug}_{dist_slug}.npz"


def manifest_path_for_npz(npz_path: Path | str) -> Path:
    """Return the external sibling ``<archive>.manifest.json`` path for an NPZ archive."""
    return Path(npz_path).with_suffix(".manifest.json")


def load_archive_manifest(npz_path: Path | str) -> Optional[Dict[str, Any]]:
    """Load the external sibling ``.manifest.json`` for ``npz_path`` if it exists.

    Args:
        npz_path: Path to the ``.npz`` archive.

    Returns:
        Parsed manifest dictionary, or ``None`` if the sibling manifest does not exist.

    Raises:
        ValueError: If the manifest file is not a regular file, contains corrupt JSON,
            or does not decode to a JSON object.
    """
    manifest_path = manifest_path_for_npz(npz_path)
    if not manifest_path.exists():
        return None
    if not manifest_path.is_file():
        raise ValueError(f"Archive manifest path is not a file: '{manifest_path}'")
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Corrupt archive manifest '{manifest_path.name}': {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"Invalid archive manifest '{manifest_path.name}': "
            f"expected JSON object, got {type(payload).__name__}."
        )
    return payload


def infer_signal_domain(capture_mode: str) -> str:
    """Return ``'raw_iq'`` for ``usrp_rx_raw`` capture mode, else ``'recovered_symbols'``."""
    if _slugify_segment(capture_mode) == "usrp_rx_raw":
        return "raw_iq"
    return "recovered_symbols"


def _mapping_indicates_raw_iq(payload: Mapping[str, Any]) -> bool:
    """Return True if a manifest or sidecar mapping marks the raw I/Q domain."""
    signal_domain = payload.get("signal_domain")
    if isinstance(signal_domain, str) and signal_domain.strip().lower() == "raw_iq":
        return True
    capture_mode = payload.get("capture_mode")
    if isinstance(capture_mode, str) and _slugify_segment(capture_mode) == "usrp_rx_raw":
        return True
    return False


def is_raw_iq_archive(npz_path: Path | str) -> bool:
    """Return True if ``npz_path`` holds raw I/Q samples rather than 1-sps symbols.

    Inspects the sibling ``.manifest.json`` (``signal_domain == 'raw_iq'`` or
    ``capture_mode == 'usrp_rx_raw'``) and falls back to checking the archive
    filename prefix ``usrp_rx_raw_``.
    """
    path = Path(npz_path)
    try:
        manifest = load_archive_manifest(path)
    except ValueError:
        manifest = None
    if manifest is not None and _mapping_indicates_raw_iq(manifest):
        return True
    return path.name.lower().startswith("usrp_rx_raw_")


def assert_symbol_domain_archive(npz_path: Path | str) -> None:
    """Raise ``ValueError`` if ``npz_path`` contains raw I/Q samples instead of 1-sps symbols."""
    path = Path(npz_path)
    if is_raw_iq_archive(path):
        raise ValueError(
            f"Archive '{path.name}' contains raw I/Q samples "
            f"(signal_domain='raw_iq' / usrp_rx_raw). "
            f"Run offline DSP symbol recovery before 1-sps demodulation."
        )


def folder_has_raw_iq_indicators(distance_path: Path | str) -> bool:
    """Return True if ``distance_path`` contains any raw I/Q archives, manifests, or sidecars."""
    path = Path(distance_path)
    if not path.is_dir():
        return False

    for npz_file in path.glob("*.npz"):
        if npz_file.is_file() and npz_file.name.lower().startswith("usrp_rx_raw_"):
            return True

    for pattern in ("*.manifest.json", "*.meta.json"):
        for json_file in sorted(path.glob(pattern)):
            if not json_file.is_file():
                continue
            try:
                with open(json_file, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(payload, dict) and _mapping_indicates_raw_iq(payload):
                return True

    return False


def _is_exact_int(value: Any) -> bool:
    """Return True iff ``value`` is a plain integer (excluding ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_archive_fresh(
    target_npz_path: Path,
    target_manifest_path: Path,
    expected_sources: Dict[str, Tuple[int, int]],
    expected_capture_mode: str,
) -> bool:
    """Return True only when both archive and manifest exist, parse cleanly, and match sources."""
    if not (target_npz_path.is_file() and target_manifest_path.is_file()):
        return False

    try:
        manifest = load_archive_manifest(target_npz_path)
    except (ValueError, OSError):
        return False

    if manifest is None:
        return False

    schema_version = manifest.get("schema_version")
    if not _is_exact_int(schema_version) or schema_version != MANIFEST_SCHEMA_VERSION:
        return False

    if manifest.get("archive_name") != target_npz_path.name:
        return False

    if manifest.get("capture_mode") != expected_capture_mode:
        return False

    members = manifest.get("members")
    if not isinstance(members, dict) or len(members) != len(expected_sources):
        return False

    manifest_sources: Dict[str, Tuple[int, int]] = {}
    expected_zip_members: set[str] = set()
    for stem, entry in members.items():
        if not isinstance(stem, str) or not isinstance(entry, dict):
            return False
        src_name = entry.get("source_filename")
        size_bytes = entry.get("size_bytes")
        mtime_ns = entry.get("mtime_ns")
        if (
            not isinstance(src_name, str)
            or not _is_exact_int(size_bytes)
            or not _is_exact_int(mtime_ns)
        ):
            return False
        if src_name in manifest_sources:
            return False
        manifest_sources[src_name] = (size_bytes, mtime_ns)
        expected_zip_members.add(f"{stem}.npy")

    if manifest_sources != expected_sources:
        return False

    try:
        with zipfile.ZipFile(target_npz_path, mode="r") as zf:
            if set(zf.namelist()) != expected_zip_members:
                return False
    except (zipfile.BadZipFile, OSError):
        return False

    return True


def _infer_manifest_sps(
    members: Mapping[str, Mapping[str, Any]],
) -> Optional[int | float]:
    """Infer archive-level ``sps`` when all non-null folded member ``sps`` values agree."""
    sps_values: set[int | float] = set()
    for entry in members.values():
        meta = entry.get("meta")
        if not isinstance(meta, Mapping):
            continue
        raw_sps = meta.get("sps")
        if raw_sps is None or isinstance(raw_sps, bool):
            continue
        if isinstance(raw_sps, int):
            sps_values.add(raw_sps)
        elif isinstance(raw_sps, float) and math.isfinite(raw_sps):
            sps_values.add(int(raw_sps) if raw_sps.is_integer() else raw_sps)
    if len(sps_values) == 1:
        return next(iter(sps_values))
    return None


def _resolve_git_commit() -> Optional[str]:
    """Best-effort Git HEAD commit hash via ``common.acquisition.campaign``."""
    try:
        from .acquisition.campaign import get_git_provenance

        provenance = get_git_provenance()
        commit = provenance.get("git_commit")
        if isinstance(commit, str) and commit.strip():
            return commit.strip()
    except Exception:
        pass
    return None


def _build_npy_header_v2_complex64(num_samples: int) -> bytes:
    """Build NPY v2.0 header bytes for a 1D little-endian ``complex64`` array."""
    hdr_buf = io.BytesIO()
    np.lib.format.write_array_header_2_0(
        hdr_buf,
        {
            "descr": "<c8",
            "fortran_order": False,
            "shape": (int(num_samples),),
        },
    )
    return hdr_buf.getvalue()


def compress_distance_folder(
    distance_path: Path | str,
    capture_mode: str = DEFAULT_CAPTURE_MODE,
    scenario_name: Optional[str] = None,
    force: bool = False,
) -> Optional[Path]:
    """
    Scans a distance directory for ``.complex64`` files, streams them in O(1) RAM
    into a ZIP64 ``ZIP_STORED`` self-contained NPZ archive alongside an external
    ``<archive>.manifest.json`` file, and returns the NPZ Path.

    If no ``.complex64`` files are present, returns the expected self-contained NPZ
    if present, or falls back to the first existing ``*.npz`` archive for backward
    compatibility with legacy datasets.

    Args:
        distance_path: Path to the distance directory (e.g., ``.../0km``).
        capture_mode: Acquisition/pipeline prefix (default: ``usrp_rx_gui``;
            future presets: ``usrp_rx_headless``, ``usrp_rx_raw``).
        scenario_name: Optional explicit scenario slug override.
        force: If True, always re-archive even when target NPZ and manifest match sources.

    Returns:
        Path to the archived NPZ file, or None if no signal data exists.

    Raises:
        FileNotFoundError: If distance_path does not exist.
        ValueError: If distance_path is not a directory, or any ``.complex64``
            file is empty/truncated (not a positive multiple of 8 bytes), or a
            sidecar ``.meta.json`` contains corrupt JSON.
    """
    path = Path(distance_path)
    if not path.exists():
        raise FileNotFoundError(f"Distance directory does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"Distance path is not a directory: {path}")

    target_npz_name = build_npz_filename(
        path, capture_mode=capture_mode, scenario_name=scenario_name
    )
    mode_slug = _slugify_segment(capture_mode)
    target_npz_path = path / target_npz_name
    target_manifest_path = manifest_path_for_npz(target_npz_path)

    complex_files = sorted(path.glob("*.complex64"))

    if complex_files:
        # 1. Validate every .complex64 source file upfront
        validated_files: List[Tuple[Path, int, int]] = []
        expected_sources: Dict[str, Tuple[int, int]] = {}
        for file_path in complex_files:
            if not file_path.is_file():
                raise ValueError(
                    f"Expected a regular file for '{file_path.name}', got non-file path."
                )
            st = file_path.stat()
            st_size = st.st_size
            if st_size <= 0 or st_size % _COMPLEX64_ITEMSIZE != 0:
                raise ValueError(
                    f"Corrupt or truncated complex64 file '{file_path.name}': "
                    f"size {st_size} bytes is not a positive multiple of 8."
                )
            validated_files.append((file_path, st_size, st.st_mtime_ns))
            expected_sources[file_path.name] = (st_size, st.st_mtime_ns)

        # 2. Manifest-based freshness check (when not force)
        if not force and _is_archive_fresh(
            target_npz_path=target_npz_path,
            target_manifest_path=target_manifest_path,
            expected_sources=expected_sources,
            expected_capture_mode=mode_slug,
        ):
            return target_npz_path

        # 3. Streaming O(1)-RAM ZIP64 ZIP_STORED write + external manifest
        tmp_npz_path: Optional[Path] = None
        tmp_manifest_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path,
                prefix=f".{target_npz_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_npz_fh:
                tmp_npz_path = Path(tmp_npz_fh.name)

            members_manifest: Dict[str, Dict[str, Any]] = {}
            member_order: List[str] = []

            with zipfile.ZipFile(
                tmp_npz_path,
                mode="w",
                compression=zipfile.ZIP_STORED,
                allowZip64=True,
            ) as zf:
                for file_path, st_size, mtime_ns in validated_files:
                    stem = file_path.stem
                    num_samples = st_size // _COMPLEX64_ITEMSIZE
                    header_bytes = _build_npy_header_v2_complex64(num_samples)
                    npy_header_bytes = len(header_bytes)

                    digest = hashlib.sha256()
                    bytes_copied = 0
                    with zf.open(
                        f"{stem}.npy", mode="w", force_zip64=True
                    ) as member_fh:
                        member_fh.write(header_bytes)
                        with open(file_path, "rb") as src_fh:
                            while True:
                                chunk = src_fh.read(_STREAM_CHUNK_BYTES)
                                if not chunk:
                                    break
                                member_fh.write(chunk)
                                digest.update(chunk)
                                bytes_copied += len(chunk)

                    if bytes_copied != st_size:
                        raise ValueError(
                            f"Source complex64 file '{file_path.name}' changed size "
                            f"during archiving ({bytes_copied} != {st_size} bytes)."
                        )

                    meta_payload: Optional[Any] = None
                    meta_path = path / f"{stem}.meta.json"
                    if meta_path.is_file():
                        try:
                            with open(meta_path, "r", encoding="utf-8") as meta_fh:
                                meta_payload = json.load(meta_fh)
                        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                            raise ValueError(
                                f"Corrupt sidecar metadata file '{meta_path.name}': {exc}"
                            ) from exc

                    member_order.append(stem)
                    members_manifest[stem] = {
                        "source_filename": file_path.name,
                        "size_bytes": st_size,
                        "num_samples": num_samples,
                        "sha256": digest.hexdigest(),
                        "data_byte_offset": 0,
                        "npy_header_bytes": npy_header_bytes,
                        "mtime_ns": mtime_ns,
                        "meta": meta_payload,
                    }

            # Read finalized ZIP central directory offsets and compute exact os.pread byte offsets
            with zipfile.ZipFile(tmp_npz_path, mode="r") as zf_read:
                header_offsets = {
                    stem: zf_read.getinfo(f"{stem}.npy").header_offset
                    for stem in member_order
                }

            with open(tmp_npz_path, "r+b") as raw_fh:
                os.fsync(raw_fh.fileno())
                for stem in member_order:
                    header_offset = header_offsets[stem]
                    raw_fh.seek(header_offset)
                    local_hdr = raw_fh.read(_ZIP_LOCAL_HEADER_SIZE)
                    if (
                        len(local_hdr) != _ZIP_LOCAL_HEADER_SIZE
                        or local_hdr[:4] != _ZIP_LOCAL_HEADER_SIG
                    ):
                        raise RuntimeError(
                            f"Invalid ZIP local file header for member '{stem}.npy' "
                            f"at offset {header_offset}."
                        )
                    local_name_len, local_extra_len = struct.unpack(
                        "<HH", local_hdr[26:30]
                    )
                    payload_start = (
                        header_offset
                        + _ZIP_LOCAL_HEADER_SIZE
                        + local_name_len
                        + local_extra_len
                    )
                    raw_fh.seek(payload_start)
                    magic = raw_fh.read(len(_NPY_MAGIC_PREFIX))
                    if magic != _NPY_MAGIC_PREFIX:
                        raise RuntimeError(
                            f"Unexpected NPY header magic for member '{stem}.npy' "
                            f"at offset {payload_start}: {magic!r}"
                        )
                    members_manifest[stem]["data_byte_offset"] = (
                        payload_start + members_manifest[stem]["npy_header_bytes"]
                    )

            manifest_payload: Dict[str, Any] = {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "archive_name": target_npz_path.name,
                "created_utc": datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
                "capture_mode": mode_slug,
                "signal_domain": infer_signal_domain(mode_slug),
                "storage_dtype": "complex64",
                "sps": _infer_manifest_sps(members_manifest),
                "git_commit": _resolve_git_commit(),
                "member_count": len(members_manifest),
                "members": members_manifest,
            }

            manifest_text = (
                json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n"
            )
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path,
                prefix=f".{target_manifest_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_manifest_fh:
                tmp_manifest_path = Path(tmp_manifest_fh.name)
                tmp_manifest_fh.write(manifest_text)
                tmp_manifest_fh.flush()
                os.fsync(tmp_manifest_fh.fileno())

            os.replace(tmp_npz_path, target_npz_path)
            tmp_npz_path = None
            os.replace(tmp_manifest_path, target_manifest_path)
            tmp_manifest_path = None
            return target_npz_path
        except BaseException:
            for temp_file in (tmp_npz_path, tmp_manifest_path):
                if temp_file is not None:
                    try:
                        temp_file.unlink(missing_ok=True)
                    except OSError:
                        pass
            raise

    if target_npz_path.exists():
        return target_npz_path

    existing_npzs = sorted(path.glob("*.npz"))
    if existing_npzs:
        return existing_npzs[0]

    return None
