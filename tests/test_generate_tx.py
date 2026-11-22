"""Unit tests for PRBS and deterministic CSPRNG TX bitstream generation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from common.generate_tx import generate_csprng_bits, main


def test_generate_csprng_deterministic_and_balanced(tmp_path: Path) -> None:
    """Same seed produces byte-identical output and matching SHA-256; different seed differs."""
    num_bits = 8192
    out_a = tmp_path / "nested" / "tx_a.txt"
    out_b = tmp_path / "tx_b.txt"
    out_c = tmp_path / "tx_c.txt"

    meta_a = generate_csprng_bits(num_bits=num_bits, seed=2026, file_path=out_a)
    meta_b = generate_csprng_bits(num_bits=num_bits, seed=2026, file_path=out_b)
    meta_c = generate_csprng_bits(num_bits=num_bits, seed=2027, file_path=out_c)

    bytes_a = out_a.read_bytes()
    bytes_b = out_b.read_bytes()
    bytes_c = out_c.read_bytes()

    assert bytes_a == bytes_b
    assert meta_a["sha256"] == meta_b["sha256"]
    assert bytes_a != bytes_c
    assert meta_a["sha256"] != meta_c["sha256"]

    assert len(bytes_a) == num_bits
    assert set(bytes_a.decode("ascii")) == {"0", "1"}
    assert 0.45 < meta_a["zeros_fraction"] < 0.55

    expected_sha256 = hashlib.sha256(bytes_a).hexdigest()
    assert meta_a["sha256"] == expected_sha256

    sidecar_path = Path(f"{out_a}.txmeta.json")
    assert sidecar_path.exists()
    sidecar_data = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar_data == meta_a
    assert sidecar_data["mode"] == "csprng"
    assert sidecar_data["algorithm"] == "shake_256"
    assert sidecar_data["seed"] == 2026
    assert sidecar_data["num_bits"] == num_bits
    assert sidecar_data["sha256"] == expected_sha256
    assert sidecar_data["zeros_fraction"] == pytest.approx(
        bytes_a.count(b"0") / num_bits
    )
    assert [p for p in out_a.parent.iterdir() if p.name.endswith(".tmp")] == []
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_generate_csprng_non_byte_aligned_and_np_int64(tmp_path: Path) -> None:
    """CSPRNG generator handles non-byte-aligned multiples of 4 and np.int64 inputs."""
    out_nibble = tmp_path / "nibble_aligned.txt"
    meta_12 = generate_csprng_bits(num_bits=12, seed=99, file_path=out_nibble)
    data_12 = out_nibble.read_bytes()
    assert len(data_12) == 12
    assert set(data_12.decode("ascii")) <= {"0", "1"}
    assert meta_12["num_bits"] == 12

    out_np = tmp_path / "np_int64.txt"
    meta_16 = generate_csprng_bits(
        num_bits=np.int64(16), seed=np.int64(99), file_path=out_np
    )
    data_16 = out_np.read_bytes()
    assert len(data_16) == 16
    assert set(data_16.decode("ascii")) <= {"0", "1"}
    assert meta_16["num_bits"] == 16
    assert type(meta_16["num_bits"]) is int
    assert type(meta_16["seed"]) is int


def test_generate_csprng_rejects_invalid_num_bits(tmp_path: Path) -> None:
    """Invalid values and types for num_bits raise ValueError without creating files."""
    out_file = tmp_path / "invalid.txt"
    for bad_num_bits in (0, -8, 1001, True, 12.5, "16"):
        with pytest.raises(ValueError, match="positive multiple of 4"):
            generate_csprng_bits(
                num_bits=bad_num_bits,  # type: ignore[arg-type]
                seed=42,
                file_path=out_file,
            )
    assert not out_file.exists()


def test_generate_csprng_rejects_invalid_seed_and_file_path(tmp_path: Path) -> None:
    """Invalid seed types and empty or directory file_path values raise ValueError."""
    out_file = tmp_path / "valid_name.txt"
    for bad_seed in (True, 1.5, "7"):
        with pytest.raises(ValueError, match="seed must be an integer"):
            generate_csprng_bits(
                num_bits=16,
                seed=bad_seed,  # type: ignore[arg-type]
                file_path=out_file,
            )
    assert not out_file.exists()

    for bad_path in ("", "   ", tmp_path):
        with pytest.raises(ValueError):
            generate_csprng_bits(num_bits=16, seed=42, file_path=bad_path)
    assert not Path(f"{tmp_path}.txmeta.json").exists()


def test_generate_csprng_overwrite_and_atomic_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overwriting updates file+sidecar cleanly; replace failure leaves original intact with no .tmp."""
    out_file = tmp_path / "tx.txt"
    sidecar_path = Path(f"{out_file}.txmeta.json")

    first_meta = generate_csprng_bits(num_bits=64, seed=10, file_path=out_file)
    assert len(out_file.read_bytes()) == 64

    second_meta = generate_csprng_bits(num_bits=128, seed=20, file_path=out_file)
    second_bytes = out_file.read_bytes()
    second_sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert len(second_bytes) == 128
    assert second_meta["sha256"] != first_meta["sha256"]
    assert second_sidecar == second_meta
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    original_sidecar_text = sidecar_path.read_text(encoding="utf-8")

    def failing_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        generate_csprng_bits(num_bits=256, seed=30, file_path=out_file)

    assert out_file.read_bytes() == second_bytes
    assert sidecar_path.read_text(encoding="utf-8") == original_sidecar_text
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_cli_csprng_and_legacy_prbs(tmp_path: Path) -> None:
    """CLI supports both --mode csprng and legacy PRBS invocation, and validates --order."""
    csprng_out = tmp_path / "csprng_tx.txt"
    main(
        [
            "--mode",
            "csprng",
            "--num-bits",
            "4096",
            "--seed",
            "77",
            "--output",
            str(csprng_out),
        ]
    )
    csprng_bytes = csprng_out.read_bytes()
    assert len(csprng_bytes) == 4096
    assert set(csprng_bytes.decode("ascii")) == {"0", "1"}
    sidecar_path = Path(f"{csprng_out}.txmeta.json")
    assert sidecar_path.exists()
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["mode"] == "csprng"
    assert sidecar["seed"] == 77
    assert sidecar["num_bits"] == 4096

    prbs_out = tmp_path / "prbs_tx.txt"
    main(["--order", "7", "--output", str(prbs_out)])
    prbs_bytes = prbs_out.read_bytes()
    assert len(prbs_bytes) == 127
    assert set(prbs_bytes.decode("ascii")) == {"0", "1"}
    assert not Path(f"{prbs_out}.txmeta.json").exists()

    with pytest.raises(SystemExit) as exc_default:
        main(["--output", str(tmp_path / "missing_order.txt")])
    assert exc_default.value.code == 2

    with pytest.raises(SystemExit) as exc_explicit:
        main(["--mode", "prbs", "--output", str(tmp_path / "missing_order2.txt")])
    assert exc_explicit.value.code == 2
