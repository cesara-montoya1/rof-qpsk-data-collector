"""Unit tests for PRBS and deterministic CSPRNG TX bitstream generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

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
    assert not out_a.with_name(f"{out_a.name}.tmp").exists()
    assert not sidecar_path.with_name(f"{sidecar_path.name}.tmp").exists()


def test_generate_csprng_non_byte_aligned_multiple_of_4(tmp_path: Path) -> None:
    """CSPRNG generator truncates packed bytes cleanly to multiples of 4."""
    out_file = tmp_path / "nibble_aligned.txt"
    meta = generate_csprng_bits(num_bits=12, seed=99, file_path=out_file)
    data = out_file.read_bytes()
    assert len(data) == 12
    assert set(data.decode("ascii")) <= {"0", "1"}
    assert meta["num_bits"] == 12


def test_generate_csprng_rejects_invalid_num_bits(tmp_path: Path) -> None:
    """num_bits <= 0 or not a multiple of 4 raises ValueError."""
    out_file = tmp_path / "invalid.txt"
    for bad_num_bits in (0, -8, 1001):
        with pytest.raises(ValueError, match="positive multiple of 4"):
            generate_csprng_bits(num_bits=bad_num_bits, seed=42, file_path=out_file)
    assert not out_file.exists()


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
