"""Shared TX bitstream generators (Maximal Length PRBS LFSR and deterministic CSPRNG)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

POLYNOMIALS = {
    7: [7, 6],    # x^7 + x^6 + 1
    9: [9, 5],    # x^9 + x^5 + 1
    11: [11, 9],  # x^11 + x^9 + 1
    15: [15, 14], # x^15 + x^14 + 1
    17: [17, 14], # x^17 + x^14 + 1
    23: [23, 18], # x^23 + x^18 + 1
    31: [31, 28], # x^31 + x^28 + 1
}


def generate_prbs_lfsr(
    order: int,
    seed: int,
    file_path: str,
    taps: Sequence[int],
    mask: int,
) -> None:
    """
    Generates a Maximal Length Sequence (m-sequence) based on the LFSR order.
    The length is automatically set to (2^order - 1).
    """
    if seed == 0:
        raise ValueError("Seed cannot be 0 for an LFSR.")

    max_length = (1 << order) - 1
    abs_path = os.path.abspath(file_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    state = seed & mask
    if state == 0:
        raise ValueError("Masked seed cannot be 0 for an LFSR.")

    chunk_size = 65536
    buffer = bytearray(chunk_size)
    buf_idx = 0

    try:
        with open(file_path, "wb") as f:
            for _ in range(max_length):
                bit = state & 1
                buffer[buf_idx] = 48 + bit
                buf_idx += 1

                if buf_idx == chunk_size:
                    f.write(buffer)
                    buf_idx = 0

                feedback = 0
                for tap in taps:
                    feedback ^= state >> (tap - 1)
                feedback &= 1

                state = ((state << 1) | feedback) & mask

            if buf_idx > 0:
                f.write(buffer[:buf_idx])

        print(f"Successfully saved {max_length} bits to: {file_path}")
    except Exception as exc:
        print(f"Error while saving the file: {exc}", file=sys.stderr)
        raise


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes to a unique sibling temp file, fsync, and atomically replace target_path."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            tmp_fh.write(data)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def generate_csprng_bits(
    num_bits: int,
    seed: int,
    file_path: Path | str,
) -> Dict[str, Any]:
    """Generate deterministic SHAKE-256 CSPRNG ASCII bits and companion .txmeta.json."""
    if (
        isinstance(num_bits, bool)
        or not isinstance(num_bits, (int, np.integer))
        or num_bits <= 0
        or num_bits % 4 != 0
    ):
        raise ValueError(
            f"num_bits must be a positive multiple of 4, got {num_bits!r}"
        )
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if isinstance(file_path, str) and not file_path.strip():
        raise ValueError("file_path must be a non-empty file path")
    if not isinstance(file_path, (str, os.PathLike)):
        raise ValueError(f"file_path must be a str or PathLike, got {file_path!r}")

    out_path = Path(file_path)
    if not out_path.name or out_path.is_dir():
        raise ValueError(
            f"file_path must refer to a file, not empty or a directory: {file_path!r}"
        )

    num_bits_int = int(num_bits)
    seed_int = int(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_bytes = (num_bits_int + 7) // 8
    raw_bytes = hashlib.shake_256(
        f"optnet-ml-tx-v1:{seed_int}".encode("utf-8")
    ).digest(n_bytes)

    bits = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8))[:num_bits_int]
    ascii_bytes = (bits + ord("0")).astype(np.uint8).tobytes()

    sha256 = hashlib.sha256(ascii_bytes).hexdigest()
    zeros_fraction = float(np.mean(bits == 0))
    meta: Dict[str, Any] = {
        "mode": "csprng",
        "algorithm": "shake_256",
        "seed": seed_int,
        "num_bits": num_bits_int,
        "sha256": sha256,
        "zeros_fraction": zeros_fraction,
    }

    meta_path = Path(f"{out_path}.txmeta.json")
    meta_bytes = (json.dumps(meta, indent=2) + "\n").encode("utf-8")

    _atomic_write_bytes(out_path, ascii_bytes)
    _atomic_write_bytes(meta_path, meta_bytes)

    print(
        f"Successfully saved {num_bits_int} CSPRNG bits (seed={seed_int}, "
        f"zeros={zeros_fraction:.4f}, sha256={sha256[:12]}...) to: {out_path}"
    )
    return meta


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="TX Bitstream Generator (PRBS LFSR / Deterministic CSPRNG)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("prbs", "csprng"),
        default="prbs",
        help="Generation mode: 'prbs' (default) or 'csprng'",
    )
    parser.add_argument(
        "--order",
        type=int,
        choices=POLYNOMIALS.keys(),
        default=None,
        help="Polynomial order for 'prbs' mode (defines sequence length as 2^n - 1)",
    )
    parser.add_argument(
        "--num-bits",
        type=int,
        default=2097152,
        help="Number of bits to generate in 'csprng' mode (default: 2097152)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Destination file path (e.g., ../data/tx.txt)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=756,
        help="Initial seed (non-zero for 'prbs', integer for 'csprng'; default: 756)",
    )

    args = parser.parse_args(argv)
    if args.mode == "prbs":
        if args.order is None:
            parser.error("--order is required when --mode is 'prbs'")
        mask = (1 << args.order) - 1
        taps = POLYNOMIALS[args.order]
        generate_prbs_lfsr(args.order, args.seed, args.output, taps, mask)
    else:
        generate_csprng_bits(args.num_bits, args.seed, args.output)


if __name__ == "__main__":
    main()
