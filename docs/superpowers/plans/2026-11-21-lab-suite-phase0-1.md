# OptNET ML Phase 0 & Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix all verified P0/P1 scientific and runtime defects (Phase 0) and build the hardened, zero-friction, self-documented USRP raw acquisition suite, streaming ZIP64 `.npz` + `.manifest.json` archiver, and verified deduplicated GITA uploader (Phase 1).

**Architecture:** Preserve modulation-agnostic infrastructure under `common/` (`common/acquisition/`, `common/runner.py`, `common/compressor.py`, `common/uploader.py`, `common/cli.py`, `common/metadata.py`, `common/generate_tx.py`) while keeping `qpsk_src/` and `16qam_src/` backward-compatible. Raw USRP bursts run in a subprocess-isolated worker (`uhd_worker.py`) bridging Pixi Python to host UHD/GNU Radio Python, emitting atomic `.complex64` + SigMF-aligned `.meta.json` sidecars folded into external `<archive>.manifest.json` files beside O(1)-RAM ZIP64 `ZIP_STORED` `.npz` archives.

**Tech Stack:** Python `>=3.11` (stdlib `tomllib`, `zipfile`, `selectors`, `hashlib`, `dataclasses`), NumPy, SciPy, Pytest, Pixi, GNU Radio `3.10+` / `python-uhd 4.9+` (host runtime for live USRP capture).

**Design Spec:** [`docs/superpowers/specs/2026-11-21-lab-suite-phase0-1-design.md`](../specs/2026-11-21-lab-suite-phase0-1-design.md)

---

## File Map

### Phase 0 — Modified Files
- `pixi.toml` — Require `python = ">=3.11"`, declare `scipy = ">=1.10"`, add Phase 1 CLI tasks (`init-campaign`, `capture-raw`, `sync-readme`).
- `qpsk_src/plotter.py` — Add `from __future__ import annotations`, `Tuple`, `numpy as np`; prevent returning non-existent plot paths when `snr_db` is all-NaN.
- `16qam_src/diagnostics.py` — Radius-weight tangential error in `compute_polar_evm` (`e_theta = r_tx * delta_theta`).
- `qpsk_src/demodulator.py` & `16qam_src/demodulator.py` — Add `sync_signals_periodic()` and `periodic_tx: bool = False` in `process_signal()`.
- `qpsk_src/pipeline.py` & `16qam_src/pipeline.py` — Add odd-PRBS tiling in QPSK `load_tx_reference()`, pass `periodic_tx=True`, switch `np.load` to `allow_pickle=False`, and add raw-mode manifest guard.
- `qpsk_src/cli.py` & `16qam_src/cli.py` — Pass `periodic_tx=True` on single-file checks where appropriate; keep backward compatibility.
- `tools/offline_dsp.py` — Remove `.tolist()`, exact `INV_SQRT2`, `.set_npwr(1.0)`, `11 * samp_sym + 1`, 16-QAM CMA `modulus=1.32`, `periodic_tx=True`.
- `common/metadata.py` — Support negative `osnr_db`/`snr_db` and `otnr` optical noise token alias.
- `common/generate_tx.py` — Add `--mode {prbs,csprng}` with SHAKE-256 deterministic 2 Mbit default and `.txmeta.json` companion.

### Phase 1 — Created & Modified Files
- Create `common/acquisition/__init__.py` — Clean public exports.
- Create `common/acquisition/naming.py` — Honest `_repNNN_<UTC>` filename generator with `'p'` decimal formatting.
- Create `common/acquisition/qc.py` — In-RAM signal QC (`rms_dbfs`, `dc_offset_i/q`, `peak_abs`, `clipping_fraction`, `burst_sha256`).
- Create `common/acquisition/campaign.py` — Optional `experiment.toml` strict dataclasses, `init_campaign()`, `.campaign_snapshot.json`, `append_capture_log()`, `sync_campaign_readme()`.
- Create `common/acquisition/uhd_worker.py` — Standalone subprocess USRP raw burst recorder (`python-uhd` `MultiUSRP` primary + `gnuradio.uhd` fallback, RAM burst capture, QC, atomic writes, typed exit codes `0/2/10/11`).
- Create `common/acquisition/cli.py` — Unified CLI (`init-campaign`, `capture-raw`, `sync-readme`).
- Modify `common/runner.py` — `selectors` + `os.read()`, `startup_timeout`/`wall_timeout`, `finite_burst` & `snr_heartbeat` modes, UHD `O`/`D`/`U`/`L` counter, typed exit codes, safe serial/USB-port `reset_usrp_usb()`, clean DI parameters for `run_grc_capture_with_retry`.
- Modify `qpsk_src/src/runner.py` & `16qam_src/src/runner.py` — Remove thread-unsafe global monkeypatching via DI parameters.
- Modify `qpsk_src/src/file_manager.py`, `16qam_src/src/file_manager.py`, `qpsk_src/src/main.py`, `16qam_src/src/main.py` — Remove SNR-mutation collision hack & import-time logging side effects; support `float` `--distance`/`--power`, `--grc-script`, `--max-sample-rate`, `--gain`.
- Modify `common/compressor.py` — Streaming O(1)-RAM ZIP64 `ZIP_STORED` `.npz` + atomic external `<archive>.manifest.json` with local-header `data_byte_offset` + manifest freshness validation.
- Modify `common/uploader.py` & `common/cli.py` — Default `include_raw=False` with mandatory pre-flight coverage check, `--include-raw`/`--exclude-raw`/`--npz-only`, `--skip-compress=npz/complex64/h5`, `flock` on `upload_log.jsonl`.
- Modify `README.md`, `docs/usrp_capture_hardware.md`, `docs/gita_datasets_workflow.md`, `docs/experiment_readme_template.md`, `qpsk_src/README.md`, `16qam_src/README.md` — Complete researcher guides.

---

### Task 1: Phase 0 — Fix `qpsk_src/plotter.py`, 16-QAM Polar EVM, and `pixi.toml`

**Files:**
- Modify: `qpsk_src/plotter.py:1-12`, `qpsk_src/plotter.py:100-130`, `qpsk_src/plotter.py:210-260`
- Modify: `16qam_src/diagnostics.py:50-71`
- Modify: `pixi.toml:9-17`
- Test: `tests/test_plotter.py`, `tests/test_16qam.py`

- [ ] **Step 1: Write failing tests for `qpsk_src/plotter.py` imports, all-NaN SNR plot omission, and 16-QAM AWGN polar EVM isotropy**

Append to `tests/test_plotter.py`:
```python
def test_plotter_annotations_resolvable_in_pre_314_python():
    """Ensure plot_constellation type annotations resolve without NameError."""
    import typing
    from qpsk_src import plotter

    hints = typing.get_type_hints(plotter.plot_constellation)
    assert "rx_signal" in hints
    assert "return" in hints


def test_generate_ber_plots_skips_missing_snr_without_phantom_paths(tmp_path: Path):
    """When snr_db is all-NaN (usrp_rx_raw), do not return non-existent PNG paths."""
    csv_path = tmp_path / "results_raw.csv"
    csv_path.write_text(
        "distance_km,osnr_db,snr_db,ber,evm_rms_pct,evm_db\n"
        "0,20.0,,1e-3,12.0,-18.4\n"
        "0,25.0,,1e-4,8.0,-21.9\n",
        encoding="utf-8",
    )
    plots = generate_ber_plots(csv_path=csv_path, output_dir=tmp_path / "plots")
    assert len(plots) >= 1
    for p in plots:
        assert p.exists(), f"Returned non-existent plot path: {p}"
```

Append to `tests/test_16qam.py`:
```python
def test_16qam_polar_evm_isotropic_awgn_unbiased():
    """Under pure isotropic AWGN, radial and tangential EVM must be equal (PANR ~ 0 dB)."""
    rng = np.random.default_rng(2026)
    bits = rng.integers(0, 2, size=80000, dtype=int)
    tx_syms = demod.modulate_16qam(bits)
    sigma = 0.04
    noise = sigma * (rng.normal(size=len(tx_syms)) + 1j * rng.normal(size=len(tx_syms)))
    rx_syms = tx_syms + noise

    polar = diagnostics.compute_polar_evm(rx_syms, tx_syms)
    assert abs(polar["phase_amplitude_ratio_db"]) < 0.6, (
        f"Expected unbiased PANR ~ 0 dB under isotropic AWGN, got {polar['phase_amplitude_ratio_db']:.2f} dB"
    )
```

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `pixi run pytest tests/test_plotter.py::test_plotter_annotations_resolvable_in_pre_314_python tests/test_plotter.py::test_generate_ber_plots_skips_missing_snr_without_phantom_paths tests/test_16qam.py::test_16qam_polar_evm_isotropic_awgn_unbiased -v`
Expected: FAIL (`NameError: name 'np' is not defined` in `get_type_hints`, phantom PNG path assertion error, and `PANR ~ +2.76 dB` > 0.6 dB).

- [ ] **Step 3: Implement fixes in `qpsk_src/plotter.py`, `16qam_src/diagnostics.py`, and `pixi.toml`**

In `qpsk_src/plotter.py`:
```python
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
```
And in `generate_ber_plots` / `generate_evm_plots`, only append `snr_plot_path` to `generated_files` when the figure was actually saved (check `if snr_plot_path.exists(): generated_files.append(snr_plot_path)` or guard inside the `if not df_snr.empty:` block).

In `16qam_src/diagnostics.py` (`compute_polar_evm`):
```python
    delta_theta = np.angle(rx_s * np.conj(tx_s))
    e_theta = r_tx * delta_theta
    evm_theta_pct = float(np.sqrt(np.mean(e_theta**2) / p_ref) * 100.0)
    phase_jitter_deg = float(np.std(delta_theta) * (180.0 / np.pi))
```

In `pixi.toml` `[dependencies]`:
```toml
python = ">=3.11"
numpy = ">=1.24"
scipy = ">=1.10"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pixi run pytest tests/test_plotter.py tests/test_16qam.py tests/test_diagnostics.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add qpsk_src/plotter.py 16qam_src/diagnostics.py pixi.toml tests/test_plotter.py tests/test_16qam.py
git commit -m "fix(dsp): resolve plotter typing bug, 16-QAM polar EVM bias, and pixi scipy dep"
```

---

### Task 2: Phase 0 — Full-Burst Periodic Sync, QPSK Odd-PRBS Tiling, Metadata Regex, `allow_pickle=False`, and `tools/offline_dsp.py`

**Files:**
- Modify: `qpsk_src/demodulator.py:122-267`
- Modify: `16qam_src/demodulator.py:130-303`
- Modify: `qpsk_src/pipeline.py:14-34`, `qpsk_src/pipeline.py:100-115`
- Modify: `16qam_src/pipeline.py:109-123`
- Modify: `common/metadata.py:67-74`
- Modify: `tools/offline_dsp.py:22-137`
- Test: `tests/test_demodulator.py`, `tests/test_16qam.py`, `tests/test_metadata.py`, `tests/test_pipeline.py`

- [ ] **Step 1: Write failing tests for periodic full-burst sync, odd-PRBS QPSK tiling, negative/OTNR metadata parsing, and `offline_dsp` 16-QAM modulus**

Add to `tests/test_demodulator.py`:
```python
def test_sync_signals_periodic_evaluates_full_multi_period_burst():
    """Periodic sync must evaluate 100% of a multi-period burst without truncating to len(tx)."""
    rng = np.random.default_rng(42)
    bits = rng.integers(0, 2, size=1000, dtype=int)
    tx_period = modulate_qpsk(bits)  # 500 symbols
    # Build 2500-symbol continuous periodic RX starting at arbitrary phase offset 173
    start_phase = 173
    rx_idx = (np.arange(2500) + start_phase) % len(tx_period)
    rx = tx_period[rx_idx] * 1j

    tx_s, rx_s, offset = sync_signals_periodic(tx_period, rx)
    assert len(tx_s) == 2500
    assert len(rx_s) == 2500
    assert offset == start_phase

    res = process_signal(tx_period, rx, skip_initial_symbols=100, periodic_tx=True)
    assert res["ber"] == 0.0
    assert res["evm_rms_pct"] < 1e-6


def test_qpsk_load_tx_reference_odd_bit_length_tiles_exact_period(tmp_path: Path):
    """Odd-length bit files (like 131,075-bit tx.txt) tile 2x to cover both bit alignments."""
    from qpsk_src.pipeline import load_tx_reference

    rng = np.random.default_rng(7)
    odd_bits = "".join(str(b) for b in rng.integers(0, 2, size=127))
    p = tmp_path / "tx_odd.txt"
    p.write_text(odd_bits, encoding="utf-8")
    syms = load_tx_reference(p)
    assert len(syms) == 127
    decoded = "".join(str(b) for b in demodulate_qpsk(syms))
    assert decoded == odd_bits * 2
```

Add to `tests/test_metadata.py`:
```python
def test_parse_filename_metadata_negative_snr_and_otnr():
    fname = "rof_-3p5dBm_0p5km_otnr18p25dB_650mhz_30p72mbps_snr-1p50dB_rep001_20261121T120000Z.complex64"
    meta = parse_filename_metadata(fname)
    assert meta["launch_power_dbm"] == pytest.approx(-3.5)
    assert meta["distance_km"] == pytest.approx(0.5)
    assert meta["osnr_db"] == pytest.approx(18.25)
    assert meta["snr_db"] == pytest.approx(-1.50)
    assert meta["freq_mhz"] == pytest.approx(650.0)
    assert meta["bitrate_mbps"] == pytest.approx(30.72)
```

Add to `tests/test_16qam.py`:
```python
def test_16qam_sync_signals_periodic_full_burst():
    """16-QAM periodic sync must evaluate 100% of a multi-period burst."""
    rng = np.random.default_rng(88)
    bits = rng.integers(0, 2, size=2000, dtype=int)
    tx_period = demod.modulate_16qam(bits)  # 500 symbols
    start_phase = 311
    rx = tx_period[(np.arange(2200) + start_phase) % len(tx_period)] * (-1j) * 0.5
    res = demod.process_signal(tx_period, rx, skip_initial_symbols=50, periodic_tx=True)
    assert res["ber"] == 0.0
    assert res["evm_rms_pct"] < 1e-6
```

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `pixi run pytest tests/test_demodulator.py tests/test_metadata.py tests/test_16qam.py::test_16qam_sync_signals_periodic_full_burst -v`
Expected: FAIL (`ImportError` / missing `sync_signals_periodic`, odd-length `len(syms) == 64 != 127`, regex failure on `otnr` / negative `snr`).

- [ ] **Step 3: Implement `sync_signals_periodic`, QPSK odd-PRBS tiling, metadata regex, `allow_pickle=False`, and `tools/offline_dsp.py` fixes**

In both `qpsk_src/demodulator.py` and `16qam_src/demodulator.py`, add:
```python
def sync_signals_periodic(
    tx_period: np.ndarray, rx: np.ndarray, eps: float = 1e-9
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Aligns a continuous periodic TX reference of period P against an arbitrarily
    long RX burst, returning full-length aligned (tx_aligned, rx, start_phase).
    """
    n_tx = len(tx_period)
    n_rx = len(rx)
    if n_tx == 0 or n_rx == 0:
        return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128), 0

    tx_norm = (tx_period - np.mean(tx_period)) / (np.std(tx_period) + eps)

    if n_rx >= n_tx:
        # Circular cross-correlation over one full period P (uses leading P samples of rx)
        rx_seg = rx[:n_tx]
        rx_norm = (rx_seg - np.mean(rx_seg)) / (np.std(rx_seg) + eps)
        corr = np.fft.ifft(np.fft.fft(tx_norm) * np.conj(np.fft.fft(rx_norm)))
        start_phase = int(np.argmax(np.abs(corr)))
    else:
        # RX shorter than one period: correlate against 2-period tiled TX
        tx_double = np.concatenate([tx_norm, tx_norm])
        rx_norm = (rx - np.mean(rx)) / (np.std(rx) + eps)
        fft_len = 1 << (len(tx_double) + n_rx - 1).bit_length()
        corr_fft = np.fft.ifft(np.fft.fft(tx_double, fft_len) * np.conj(np.fft.fft(rx_norm, fft_len)))
        start_phase = int(np.argmax(np.abs(corr_fft[:n_tx])))

    indices = (np.arange(n_rx, dtype=np.int64) + start_phase) % n_tx
    return tx_period[indices], rx, start_phase
```
And in `process_signal(..., periodic_tx: bool = False)`:
```python
    if periodic_tx:
        tx_s, rx_s, delay = sync_signals_periodic(tx_ref, rx_signal)
    else:
        tx_s, rx_s, delay = sync_signals_complex(tx_ref, rx_signal)
```

In `qpsk_src/pipeline.py`:
- Import `math`, tile odd bits in `load_tx_reference`:
  ```python
  if len(bits) > 0:
      repeats = 2 // math.gcd(len(bits), 2)
      if repeats > 1:
          bits = np.tile(bits, repeats)
  ```
- Change `np.load(npz_path, allow_pickle=True)` to `np.load(npz_path, allow_pickle=False)`.
- Pass `periodic_tx=True` to `process_signal(...)`.

In `16qam_src/pipeline.py`:
- Change `np.load(npz_path, allow_pickle=True)` to `np.load(npz_path, allow_pickle=False)`.
- Pass `periodic_tx=True` to `process_signal(...)`.

In `common/metadata.py`:
```python
    return {
        "launch_power_dbm": extract_value(r"(-?\d+(?:[pP]\d+)?)dBm", name, default=default_val),
        "distance_km": extract_value(r"(\d+(?:[pP]\d+)?)km", name, default=default_val),
        "osnr_db": extract_value(r"(?:osnr|otnr)(-?\d+(?:[pP\.]\d+)?)dB", name, default=default_val),
        "snr_db": extract_value(r"(?<![oOtT])snr(-?\d+(?:[pP\.]\d+)?)dB", name, default=default_val),
        "freq_mhz": extract_value(r"(\d+(?:[pP]\d+)?)mhz", name, default=default_val),
        "bitrate_mbps": extract_value(r"(\d+(?:[pP]\d+)?)mbps", name, default=default_val),
    }
```

In `tools/offline_dsp.py`:
- Exact QPSK constellation using `inv_s2 = float(1.0 / np.sqrt(2.0))`.
- Call `c16 = digital.constellation_calcdist(...); c16.set_npwr(1.0); return c16.base()`.
- Use `11 * samp_sym + 1` in `firdes.root_raised_cosine(...)`.
- Use `blocks.vector_source_c(np.ascontiguousarray(raw_iq, dtype=np.complex64), False)` (remove `.tolist()`).
- Set `cma_modulus = 1.0 if mod == "qpsk" else 1.32` in `digital.adaptive_algorithm_cma(const_obj, 0.0001, cma_modulus).base()`.
- Pass `periodic_tx=True` in `run_offline_dsp`.

- [ ] **Step 4: Run tests to verify all pass**

Run: `pixi run pytest tests/test_demodulator.py tests/test_metadata.py tests/test_pipeline.py tests/test_16qam.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add qpsk_src/demodulator.py 16qam_src/demodulator.py qpsk_src/pipeline.py 16qam_src/pipeline.py common/metadata.py tools/offline_dsp.py tests/test_demodulator.py tests/test_metadata.py tests/test_16qam.py
git commit -m "fix(demod): add full-burst periodic sync, QPSK odd-PRBS tiling, and offline DSP parity fixes"
```

---

### Task 3: Phase 0 — Deterministic CSPRNG TX Sequence Generator (`common/generate_tx.py`)

**Files:**
- Modify: `common/generate_tx.py`
- Create: `tests/test_generate_tx.py`

- [ ] **Step 1: Write failing tests in `tests/test_generate_tx.py`**

```python
"""Tests for PRBS and CSPRNG TX bitstream generation."""

import json
from pathlib import Path
import pytest

from common.generate_tx import generate_csprng_bits, main as gen_main


def test_generate_csprng_deterministic_and_balanced(tmp_path: Path):
    out1 = tmp_path / "tx_csprng_1.txt"
    out2 = tmp_path / "tx_csprng_2.txt"
    meta1 = generate_csprng_bits(num_bits=16384, seed=2026, file_path=out1)
    meta2 = generate_csprng_bits(num_bits=16384, seed=2026, file_path=out2)

    assert out1.read_bytes() == out2.read_bytes()
    assert len(out1.read_bytes()) == 16384
    assert set(out1.read_text(encoding="utf-8")) == {"0", "1"}
    assert meta1["sha256"] == meta2["sha256"]
    assert 0.45 < meta1["zeros_fraction"] < 0.55

    sidecar = Path(f"{out1}.txmeta.json")
    assert sidecar.exists()
    parsed = json.loads(sidecar.read_text(encoding="utf-8"))
    assert parsed["mode"] == "csprng"
    assert parsed["num_bits"] == 16384
    assert parsed["seed"] == 2026


def test_generate_csprng_rejects_non_multiple_of_4(tmp_path: Path):
    with pytest.raises(ValueError, match="multiple of 4"):
        generate_csprng_bits(num_bits=1001, seed=1, file_path=tmp_path / "bad.txt")


def test_cli_csprng_and_legacy_prbs(tmp_path: Path):
    out_csprng = tmp_path / "csprng.txt"
    gen_main(["--mode", "csprng", "--num-bits", "4096", "--seed", "77", "--output", str(out_csprng)])
    assert len(out_csprng.read_bytes()) == 4096

    out_prbs = tmp_path / "prbs7.txt"
    gen_main(["--order", "7", "--output", str(out_prbs)])
    assert len(out_prbs.read_bytes()) == 127
```

- [ ] **Step 2: Run test to verify failure**

Run: `pixi run pytest tests/test_generate_tx.py -v`
Expected: FAIL (`ImportError: cannot import name 'generate_csprng_bits'`).

- [ ] **Step 3: Implement `generate_csprng_bits` and `--mode csprng` in `common/generate_tx.py`**

```python
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Sequence
import numpy as np


def generate_csprng_bits(
    num_bits: int,
    seed: int,
    file_path: Path | str,
) -> Dict[str, Any]:
    """
    Generates a deterministic cryptographically random (SHAKE-256) ASCII '0'/'1' bitstream
    and writes a companion `<file_path>.txmeta.json` provenance sidecar.
    """
    if num_bits <= 0 or num_bits % 4 != 0:
        raise ValueError(f"num_bits must be a positive multiple of 4 (got {num_bits}).")

    out_path = Path(file_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_bytes = (num_bits + 7) // 8
    raw_bytes = hashlib.shake_256(f"optnet-ml-tx-v1:{seed}".encode("utf-8")).digest(n_bytes)
    bits = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8))[:num_bits]
    ascii_bytes = (bits + ord("0")).astype(np.uint8).tobytes()

    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    tmp_path.write_bytes(ascii_bytes)
    tmp_path.replace(out_path)

    sha256 = hashlib.sha256(ascii_bytes).hexdigest()
    zeros_fraction = float(np.mean(bits == 0))
    meta = {
        "mode": "csprng",
        "algorithm": "shake_256",
        "seed": int(seed),
        "num_bits": int(num_bits),
        "sha256": sha256,
        "zeros_fraction": zeros_fraction,
    }
    sidecar = Path(f"{out_path}.txmeta.json")
    sidecar.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Successfully saved {num_bits} CSPRNG bits (SHA-256: {sha256[:12]}...) to: {out_path}")
    return meta
```
Update `main(argv)` so `--mode` defaults to `"prbs"` (requiring `--order` in `prbs` mode, using `--num-bits` default `2097152` in `csprng` mode).

- [ ] **Step 4: Run test to verify pass**

Run: `pixi run pytest tests/test_generate_tx.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add common/generate_tx.py tests/test_generate_tx.py
git commit -m "feat(tx): add deterministic SHAKE-256 CSPRNG bitstream generator for ML anti-memorization"
```

---

### Task 4: Phase 1 — Honest Naming (`common/acquisition/naming.py`) & Fast Signal QC (`common/acquisition/qc.py`)

**Files:**
- Create: `common/acquisition/__init__.py`
- Create: `common/acquisition/naming.py`
- Create: `common/acquisition/qc.py`
- Modify: `qpsk_src/src/file_manager.py`, `16qam_src/src/file_manager.py`
- Create: `tests/test_acquisition_naming_qc.py`

- [ ] **Step 1: Write failing tests in `tests/test_acquisition_naming_qc.py`**

```python
"""Tests for honest collision-free capture naming and fast in-RAM signal QC."""

from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pytest

from common.acquisition.naming import build_capture_filepath, format_p_float
from common.acquisition.qc import compute_burst_qc, evaluate_qc_thresholds
from common.metadata import parse_filename_metadata


def test_format_p_float_and_roundtrip_metadata(tmp_path: Path):
    assert format_p_float(0.5) == "0p5"
    assert format_p_float(-2.5) == "-2p5"
    assert format_p_float(20.0) == "20"

    ts = datetime(2026, 11, 21, 15, 30, 0, tzinfo=timezone.utc)
    p1 = build_capture_filepath(
        out_dir=tmp_path,
        power_dbm=-2.5,
        distance_km=0.5,
        optical_noise_db=28.5,
        optical_noise_metric="otnr",
        freq_hz=650e6,
        max_sample_rate_hz=61.44e6,
        samp_rate_div=1,
        samp_sym=4,
        bits_per_symbol=2,
        snr_db=None,
        timestamp_utc=ts,
    )
    assert p1.name == "rof_-2p5dBm_0p5km_otnr28p50dB_650mhz_30p72mbps_rep001_20261121T153000Z.complex64"
    meta = parse_filename_metadata(p1.name, fallback_on_missing=True)
    assert meta["launch_power_dbm"] == pytest.approx(-2.5)
    assert meta["distance_km"] == pytest.approx(0.5)
    assert meta["osnr_db"] == pytest.approx(28.5)
    assert meta["bitrate_mbps"] == pytest.approx(30.72)


def test_naming_supports_20_identical_setpoints_without_mutating_snr(tmp_path: Path):
    ts = datetime(2026, 11, 21, 15, 30, 0, tzinfo=timezone.utc)
    paths = []
    for _ in range(20):
        p = build_capture_filepath(
            out_dir=tmp_path,
            power_dbm=0.0,
            distance_km=20.0,
            optical_noise_db=30.0,
            freq_hz=650e6,
            max_sample_rate_hz=61.44e6,
            samp_rate_div=1,
            samp_sym=4,
            bits_per_symbol=2,
            snr_db=18.25,
            timestamp_utc=ts,
        )
        p.write_bytes(b"\x00" * 8)
        paths.append(p)
        meta = parse_filename_metadata(p.name)
        assert meta["snr_db"] == pytest.approx(18.25)
    assert len({p.name for p in paths}) == 20


def test_compute_burst_qc_and_clipping_detection():
    clean = (0.25 + 0.25j) * np.ones(1000, dtype=np.complex64)
    qc_clean = compute_burst_qc(clean)
    assert qc_clean["num_samples"] == 1000
    assert qc_clean["clipping_fraction"] == 0.0
    assert qc_clean["rms_dbfs"] == pytest.approx(20 * np.log10(np.sqrt(0.125)), abs=0.05)
    assert len(qc_clean["burst_sha256"]) == 64
    ok, reasons = evaluate_qc_thresholds(qc_clean, uhd_overflows_burst=0, lo_locked=True)
    assert ok is True
    assert reasons == []

    clipped = np.full(1000, 0.99 + 0.0j, dtype=np.complex64)
    qc_clip = compute_burst_qc(clipped)
    assert qc_clip["clipping_fraction"] == pytest.approx(1.0)
    ok_c, reasons_c = evaluate_qc_thresholds(qc_clip, uhd_overflows_burst=1, lo_locked=False)
    assert ok_c is False
    assert len(reasons_c) == 3
```

- [ ] **Step 2: Run test to verify failure**

Run: `pixi run pytest tests/test_acquisition_naming_qc.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'common.acquisition'`).

- [ ] **Step 3: Implement `common/acquisition/naming.py`, `common/acquisition/qc.py`, `common/acquisition/__init__.py`, and delegate `file_manager.py`**

Create `common/acquisition/naming.py`:
```python
"""Honest, collision-free capture filename builder with deterministic repeat IDs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Optional


def format_p_float(value: float, max_decimals: int = 2, fixed_decimals: Optional[int] = None) -> str:
    """Formats a float using 'p' as decimal separator compatible with common.metadata regexes."""
    if fixed_decimals is not None:
        return f"{float(value):.{fixed_decimals}f}".replace(".", "p")
    rounded = round(float(value), max_decimals)
    if rounded == int(rounded):
        return str(int(rounded))
    text = f"{rounded:.{max_decimals}f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def _next_repeat_index(out_dir: Path, prefix: str) -> int:
    pattern = re.compile(rf"^{re.escape(prefix)}_rep(\d+)(?:_|\.)")
    max_rep = 0
    if out_dir.exists():
        for entry in out_dir.iterdir():
            m = pattern.match(entry.name)
            if m:
                max_rep = max(max_rep, int(m.group(1)))
    return max_rep + 1


def build_capture_filepath(
    out_dir: Path | str,
    power_dbm: float,
    distance_km: float,
    optical_noise_db: float,
    freq_hz: float,
    max_sample_rate_hz: float,
    samp_rate_div: int,
    samp_sym: int,
    bits_per_symbol: int,
    snr_db: Optional[float] = None,
    optical_noise_metric: str = "osnr",
    timestamp_utc: Optional[datetime] = None,
    extension: str = ".complex64",
) -> Path:
    """
    Builds a unique, deterministic capture file path without ever mutating measured SNR/OSNR.
    """
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    metric_tag = optical_noise_metric.strip().lower()
    if metric_tag not in ("osnr", "otnr"):
        raise ValueError(f"optical_noise_metric must be 'osnr' or 'otnr', got '{optical_noise_metric}'")

    pwr_p = format_p_float(power_dbm)
    dist_p = format_p_float(distance_km)
    opt_p = format_p_float(optical_noise_db, fixed_decimals=2)
    freq_p = format_p_float(freq_hz / 1e6)
    mbps = (max_sample_rate_hz / 1e6) / (samp_rate_div * samp_sym) * bits_per_symbol
    mbps_p = format_p_float(mbps, fixed_decimals=2)

    parts = [
        f"rof_{pwr_p}dBm",
        f"{dist_p}km",
        f"{metric_tag}{opt_p}dB",
        f"{freq_p}mhz",
        f"{mbps_p}mbps",
    ]
    if snr_db is not None:
        parts.append(f"snr{format_p_float(snr_db, fixed_decimals=2)}dB")

    prefix = "_".join(parts)
    ts = (timestamp_utc or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    rep = _next_repeat_index(dest_dir, prefix)
    while True:
        candidate = dest_dir / f"{prefix}_rep{rep:03d}_{ts}{extension}"
        if not candidate.exists():
            return candidate
        rep += 1
```

Create `common/acquisition/qc.py`:
```python
"""Fast in-RAM quality control metrics for raw USRP complex64 bursts."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Tuple
import numpy as np


def compute_burst_qc(
    samples: np.ndarray,
    clipping_threshold: float = 0.98,
) -> Dict[str, Any]:
    """Computes RMS dBFS, DC offset, peak magnitude, clipping fraction, and SHA-256."""
    arr = np.ascontiguousarray(samples, dtype=np.complex64)
    n = int(arr.size)
    sha256 = hashlib.sha256(arr.tobytes()).hexdigest()
    if n == 0:
        return {
            "num_samples": 0,
            "size_bytes": 0,
            "rms_linear": 0.0,
            "rms_dbfs": float("-inf"),
            "dc_offset_i": 0.0,
            "dc_offset_q": 0.0,
            "peak_abs": 0.0,
            "clipping_fraction": 0.0,
            "burst_sha256": sha256,
        }

    re = arr.real.astype(np.float64, copy=False)
    im = arr.imag.astype(np.float64, copy=False)
    mean_power = float(np.mean(re * re + im * im))
    rms_lin = float(np.sqrt(mean_power))
    rms_dbfs = float(20.0 * np.log10(max(rms_lin, 1e-12)))
    peak_abs = float(np.max(np.sqrt(re * re + im * im)))
    clipped = (np.abs(re) >= clipping_threshold) | (np.abs(im) >= clipping_threshold)

    return {
        "num_samples": n,
        "size_bytes": int(arr.nbytes),
        "rms_linear": rms_lin,
        "rms_dbfs": rms_dbfs,
        "dc_offset_i": float(np.mean(re)),
        "dc_offset_q": float(np.mean(im)),
        "peak_abs": peak_abs,
        "clipping_fraction": float(np.mean(clipped)),
        "burst_sha256": sha256,
    }


def evaluate_qc_thresholds(
    qc: Dict[str, Any],
    uhd_overflows_burst: int,
    lo_locked: bool,
    max_burst_overflows: int = 0,
    max_clipping_ratio: float = 0.01,
    min_rms_dbfs: float = -70.0,
) -> Tuple[bool, List[str]]:
    """Evaluates capture health against hard lab thresholds and returns (passed, reasons)."""
    reasons: List[str] = []
    if not lo_locked:
        reasons.append("USRP LO not locked")
    if uhd_overflows_burst > max_burst_overflows:
        reasons.append(f"UHD burst overflows ({uhd_overflows_burst}) > {max_burst_overflows}")
    if qc.get("clipping_fraction", 0.0) > max_clipping_ratio:
        reasons.append(
            f"ADC clipping fraction ({qc['clipping_fraction']:.4f}) > {max_clipping_ratio}"
        )
    if qc.get("rms_dbfs", float("-inf")) < min_rms_dbfs:
        reasons.append(f"Signal RMS ({qc.get('rms_dbfs'):.1f} dBFS) < {min_rms_dbfs} dBFS")
    return len(reasons) == 0, reasons
```

Update `qpsk_src/src/file_manager.py` and `16qam_src/src/file_manager.py`: keep `get_unique_filepath(out_dir, params, avg_snr)` returning exact legacy string when unused (preserving `tests/test_16qam.py::test_file_manager_4bits_per_symbol_mbps`!), and on collision use deterministic `_repNNN` suffix instead of mutating `avg_snr` by `±0.01..±0.03 dB` (and never returning `None`!). Also respect `params.get("max_sample_rate", 15e6)` in `qpsk_src/src/file_manager.py` too.

- [ ] **Step 4: Run tests to verify pass**

Run: `pixi run pytest tests/test_acquisition_naming_qc.py tests/test_16qam.py::test_file_manager_4bits_per_symbol_mbps -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add common/acquisition/ qpsk_src/src/file_manager.py 16qam_src/src/file_manager.py tests/test_acquisition_naming_qc.py
git commit -m "feat(acquisition): add collision-free honest naming and fast in-RAM burst QC"
```

---

### Task 5: Phase 1 — Optional `experiment.toml`, Campaign Snapshot, `captures.jsonl`, and `sync-readme` (`common/acquisition/campaign.py`)

**Files:**
- Create: `common/acquisition/campaign.py`
- Create: `tests/test_campaign.py`

- [ ] **Step 1: Write failing tests in `tests/test_campaign.py`**

```python
"""Tests for optional experiment.toml validation, captures.jsonl logging, and README sync."""

import json
from pathlib import Path
import pytest

from common.acquisition.campaign import (
    AUTO_INVENTORY_END,
    AUTO_INVENTORY_START,
    append_capture_jsonl,
    init_campaign_toml,
    load_campaign_config,
    sync_campaign_readme,
    write_campaign_snapshot,
)


def test_init_and_load_campaign_toml_roundtrip(tmp_path: Path):
    camp_dir = tmp_path / "rof_qpsk" / "uspl" / "demo_campaign"
    toml_path = init_campaign_toml(
        campaign_dir=camp_dir,
        technology="rof_qpsk",
        optical_source="uspl",
        operator="cesar",
    )
    assert toml_path.exists()
    cfg = load_campaign_config(toml_path)
    assert cfg.experiment.technology == "rof_qpsk"
    assert cfg.experiment.optical_source == "uspl"
    assert cfg.experiment.capture_mode == "usrp_rx_raw"
    assert cfg.rf_usrp.clock_sync == "independent"


def test_load_campaign_toml_rejects_unknown_key_outside_notes(tmp_path: Path):
    bad_toml = tmp_path / "experiment.toml"
    bad_toml.write_text(
        'schema_version = 1\n'
        '[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "dfb"\n'
        'typo_field = 123\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown keys"):
        load_campaign_config(bad_toml)


def test_snapshot_capture_log_and_sync_readme_idempotent(tmp_path: Path):
    camp_dir = tmp_path / "rof_qpsk" / "dfb" / "exp1"
    tx_file = tmp_path / "tx.txt"
    tx_file.write_text("0101" * 100, encoding="utf-8")

    toml_path = init_campaign_toml(
        campaign_dir=camp_dir,
        technology="rof_qpsk",
        optical_source="dfb",
        operator="hanna",
        tx_ref_path=str(tx_file),
    )
    cfg = load_campaign_config(toml_path)
    snap_path = write_campaign_snapshot(camp_dir, cfg, toml_path)
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert len(snap["tx_ref_sha256"]) == 64

    dist_dir = camp_dir / "0km"
    dist_dir.mkdir(parents=True)
    append_capture_jsonl(
        dist_dir / "captures.jsonl",
        {
            "filename": "rof_0dBm_0km_osnr25p00dB_650mhz_30p72mbps_rep001_20261121T120000Z.complex64",
            "setpoint": {"distance_km": 0.0, "optical_noise_db": 25.0, "power_dbm": 0.0},
            "uhd_overflows_burst": 0,
            "qc": {"clipping_fraction": 0.0, "rms_dbfs": -14.2},
            "lo_locked": True,
        },
    )

    readme = sync_campaign_readme(camp_dir)
    first_content = readme.read_text(encoding="utf-8")
    assert AUTO_INVENTORY_START in first_content
    assert AUTO_INVENTORY_END in first_content
    assert "0km" in first_content
    assert "25.00" in first_content

    # Idempotent second run preserves manual user text outside markers
    readme.write_text("# My Manual Notes\n\n" + first_content + "\nFooter note.\n", encoding="utf-8")
    sync_campaign_readme(camp_dir)
    second_content = readme.read_text(encoding="utf-8")
    assert "# My Manual Notes" in second_content
    assert "Footer note." in second_content
    assert second_content.count(AUTO_INVENTORY_START) == 1
```

- [ ] **Step 2: Run test to verify failure**

Run: `pixi run pytest tests/test_campaign.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'common.acquisition.campaign'`).

- [ ] **Step 3: Implement `common/acquisition/campaign.py`**

Implement frozen dataclasses (`ExperimentMeta`, `OpticalBenchConfig`, `RfUsrpConfig`, `TxReferenceConfig`, `CampaignConfig`), strict key validation (ignoring unknown keys only inside `[notes]`), `init_campaign_toml()` writing clean documented TOML with sensible defaults (all `[optical_bench]` fields optional), `get_git_provenance()` (gracefully returning `"unknown"` if git unavailable), `write_campaign_snapshot()`, `append_capture_jsonl()` (open `"a"`, write JSON line, `flush()`, `os.fsync()`), and `sync_campaign_readme()` updating the `<!-- OPTNET:AUTO-INVENTORY:START -->` … `<!-- OPTNET:AUTO-INVENTORY:END -->` block in `<campaign_dir>/README.md` from `experiment.toml` + `<distance>/captures.jsonl` or `<archive>.manifest.json`.

- [ ] **Step 4: Run test to verify pass**

Run: `pixi run pytest tests/test_campaign.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add common/acquisition/campaign.py tests/test_campaign.py
git commit -m "feat(acquisition): add optional experiment.toml schema, captures.jsonl, and sync-readme"
```

---

### Task 6: Phase 1 — Subprocess-Isolated Raw USRP Worker (`common/acquisition/uhd_worker.py`)

**Files:**
- Create: `common/acquisition/uhd_worker.py`
- Create: `tests/test_uhd_worker.py`

- [ ] **Step 1: Write failing tests in `tests/test_uhd_worker.py`**

```python
"""Unit tests for uhd_worker.py arg sanitization, exit codes, atomic write, and mocked backends."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest

from common.acquisition.uhd_worker import (
    EXIT_CLI_ERROR,
    EXIT_OK,
    EXIT_QC_FAILED,
    EXIT_UHD_ERROR,
    build_usrp_device_args,
    run_worker_from_args,
)


def test_build_usrp_device_args_never_has_leading_comma():
    assert build_usrp_device_args("") == "num_recv_frames=1024"
    assert build_usrp_device_args("serial=318A1B2") == "serial=318A1B2,num_recv_frames=1024"
    assert build_usrp_device_args("serial=318A1B2,num_recv_frames=512") == "serial=318A1B2,num_recv_frames=512"


def test_worker_atomic_output_and_exit_codes(tmp_path: Path, monkeypatch):
    iq_out = tmp_path / "burst.complex64"
    meta_out = tmp_path / "burst.meta.json"
    clean_burst = (0.2 + 0.2j) * np.ones(1024, dtype=np.complex64)

    def fake_capture(**kwargs):
        return clean_burst, {
            "uhd_backend": "uhd",
            "lo_locked": True,
            "usrp_serial": "318A1B2",
            "coerced_rf": {"samp_rate_hz": 61.44e6, "center_freq_hz": 650e6, "gain_db": 40.0},
            "uhd_overflows_warmup": 0,
            "uhd_overflows_burst": 0,
        }

    monkeypatch.setattr("common.acquisition.uhd_worker.capture_burst", fake_capture)
    rc = run_worker_from_args(
        [
            "--freq-hz", "650e6",
            "--samp-rate-hz", "61.44e6",
            "--gain-db", "40",
            "--n-skip-samples", "512",
            "--n-save-samples", "1024",
            "--output-iq", str(iq_out),
            "--telemetry-out", str(meta_out),
        ]
    )
    assert rc == EXIT_OK
    assert iq_out.exists() and iq_out.stat().st_size == 1024 * 8
    assert meta_out.exists()
    meta = json.loads(meta_out.read_text(encoding="utf-8"))
    assert meta["datatype"] == "cf32_le"
    assert meta["lo_locked"] is True
    assert meta["qc"]["num_samples"] == 1024


def test_worker_returns_exit_11_on_burst_overflow(tmp_path: Path, monkeypatch):
    iq_out = tmp_path / "burst_ovf.complex64"
    meta_out = tmp_path / "burst_ovf.meta.json"
    clean_burst = (0.2 + 0.2j) * np.ones(1024, dtype=np.complex64)

    monkeypatch.setattr(
        "common.acquisition.uhd_worker.capture_burst",
        lambda **kw: (
            clean_burst,
            {
                "uhd_backend": "uhd",
                "lo_locked": True,
                "usrp_serial": "318A1B2",
                "coerced_rf": {},
                "uhd_overflows_warmup": 0,
                "uhd_overflows_burst": 2,
            },
        ),
    )
    rc = run_worker_from_args(
        [
            "--freq-hz", "650e6",
            "--samp-rate-hz", "61.44e6",
            "--n-save-samples", "1024",
            "--output-iq", str(iq_out),
            "--telemetry-out", str(meta_out),
        ]
    )
    assert rc == EXIT_QC_FAILED
    assert meta_out.exists()
    meta = json.loads(meta_out.read_text(encoding="utf-8"))
    assert meta["qc_passed"] is False


def test_worker_returns_exit_10_on_uhd_runtime_error(tmp_path: Path, monkeypatch):
    def fake_fail(**kwargs):
        raise RuntimeError("LookupError: No devices found")

    monkeypatch.setattr("common.acquisition.uhd_worker.capture_burst", fake_fail)
    rc = run_worker_from_args(
        [
            "--freq-hz", "650e6",
            "--samp-rate-hz", "61.44e6",
            "--n-save-samples", "1024",
            "--output-iq", str(tmp_path / "fail.complex64"),
            "--telemetry-out", str(tmp_path / "fail.meta.json"),
        ]
    )
    assert rc == EXIT_UHD_ERROR
```

- [ ] **Step 2: Run test to verify failure**

Run: `pixi run pytest tests/test_uhd_worker.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'common.acquisition.uhd_worker'`).

- [ ] **Step 3: Implement `common/acquisition/uhd_worker.py`**

Key implementation contracts:
- Typed exit codes: `EXIT_OK = 0`, `EXIT_CLI_ERROR = 2`, `EXIT_UHD_ERROR = 10`, `EXIT_QC_FAILED = 11`.
- `build_usrp_device_args(usrp_args: str, num_recv_frames: int = 1024) -> str` (splits on `,`, strips empty tokens, appends `num_recv_frames=1024` only if absent).
- Primary backend `_capture_via_python_uhd(...)`:
  - Verifies `from uhd.usrp import MultiUSRP` and `import uhd`.
  - Sets `set_rx_rate`, `set_rx_freq`, `set_rx_gain`, `set_rx_antenna`, optional `set_rx_bandwidth`; calls `set_time_now(uhd.types.TimeSpec(0.0))` when `clock_sync == "independent"`.
  - Polls `"lo_locked"` if present in `usrp.get_rx_sensor_names(0)` up to 1.0 s.
  - Opens `get_rx_stream(uhd.usrp.StreamArgs("fc32", "sc16"))` and loops `streamer.recv(chunk_buf, rx_md, timeout=3.0, one_packet=False)` with `chunk_buf = np.empty(262144, dtype=np.complex64)` (never `recv_num_samps()`).
  - Discards `n_skip_samples` counting `uhd_overflows_warmup`, copies `n_save_samples` into pre-allocated `burst_buf` counting `uhd_overflows_burst` on any non-`none` error code (`overflow`, `late`, `broken_chain`, `timeout`).
  - Issues `STREAM_MODE_STOP_CONT` before returning.
- Fallback backend `_capture_via_gr_uhd(...)`:
  - Uses `gnuradio.uhd.usrp_source`, `set_time_now`, `get_sensor("lo_locked", 0)`, coerced readback (`get_samp_rate`, `get_center_freq`, `get_gain`, `get_usrp_info`).
  - Uses `blocks.vector_sink_c(1, n_save_samples)` for bursts `<= 256 MiB` (checking `snk.tags()` for extra `rx_time` tags), falling back to `blocks.file_sink` for larger bursts.
- Writes `.complex64.tmp -> os.replace()` and `--telemetry-out .tmp -> os.replace()` with SigMF-aligned fields (`datatype: "cf32_le"`, `sample_rate`, `frequency`, `datetime`, `hw`) + OptNET telemetry + QC.

- [ ] **Step 4: Run unit test + host `/usr/bin/python3` CLI smoke test**

Run: `pixi run pytest tests/test_uhd_worker.py -v && /usr/bin/python3 -m common.acquisition.uhd_worker --help`
Expected: PASS and prints full worker CLI help.

- [ ] **Step 5: Commit**

```bash
git add common/acquisition/uhd_worker.py tests/test_uhd_worker.py
git commit -m "feat(acquisition): add subprocess-isolated dual-backend UHD raw burst worker"
```

---

### Task 7: Phase 1 — Harden `common/runner.py`, Unified Capture CLI (`common/acquisition/cli.py`), and Legacy `src/main.py` Fixes

**Files:**
- Modify: `common/runner.py`
- Modify: `qpsk_src/src/runner.py`, `16qam_src/src/runner.py`
- Modify: `qpsk_src/src/main.py`, `16qam_src/src/main.py`
- Create: `common/acquisition/cli.py`
- Modify: `tests/test_usrp_runner.py`

- [ ] **Step 1: Write failing tests in `tests/test_usrp_runner.py`**

Append to `tests/test_usrp_runner.py`:
```python
def test_reset_usrp_usb_refuses_broadcast_on_multi_usrp_host(tmp_path: Path):
    """If >1 Ettus/NI USRP is present and no serial/port is pinned, refuse broadcast reset."""
    dev1 = tmp_path / "1-4.1"
    dev2 = tmp_path / "1-4.2"
    for idx, dev in enumerate((dev1, dev2), start=1):
        dev.mkdir()
        (dev / "idVendor").write_text("2500\n")
        (dev / "busnum").write_text("1\n")
        (dev / "devnum").write_text(f"{idx}\n")
        (dev / "serial").write_text(f"SER00{idx}\n")

    with patch("glob.glob", return_value=[str(dev1 / "idVendor"), str(dev2 / "idVendor")]), \
         patch("fcntl.ioctl") as mock_ioctl:
        assert reset_usrp_usb() is False
        assert not mock_ioctl.called


def test_reset_usrp_usb_targets_specific_serial_or_usb_port(tmp_path: Path):
    dev1 = tmp_path / "1-4.1"
    dev2 = tmp_path / "1-4.2"
    for idx, dev in enumerate((dev1, dev2), start=1):
        dev.mkdir()
        (dev / "idVendor").write_text("2500\n")
        (dev / "busnum").write_text("1\n")
        (dev / "devnum").write_text(f"{idx}\n")
        (dev / "serial").write_text(f"00ABC{idx}\n")

    fake_usb = tmp_path / "fake_usb"
    fake_usb.write_bytes(b"")
    orig_open = open
    opened_usb = []

    def fake_open(path, *args, **kwargs):
        if str(path).startswith("/dev/bus/usb"):
            opened_usb.append(str(path))
            return orig_open(fake_usb, *args, **kwargs)
        return orig_open(path, *args, **kwargs)

    with patch("glob.glob", return_value=[str(dev1 / "idVendor"), str(dev2 / "idVendor")]), \
         patch("os.path.exists", return_value=True), \
         patch("builtins.open", side_effect=fake_open), \
         patch("fcntl.ioctl") as mock_ioctl:
        assert reset_usrp_usb(target_serial="abc2") is True
        assert opened_usb == ["/dev/bus/usb/001/002"]
        assert mock_ioctl.call_count == 1


def test_run_capture_subprocess_startup_timeout_prevents_hang():
    from common.runner import run_capture_subprocess

    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    res = run_capture_subprocess(
        cmd,
        mode="finite_burst",
        startup_timeout=0.3,
        wall_timeout=0.4,
    )
    assert res.timed_out is True
    assert res.returncode != 0


def test_run_capture_subprocess_counts_uhd_overflows_and_typed_exit_codes():
    from common.runner import run_capture_subprocess

    cmd = [sys.executable, "-c", "import sys; sys.stderr.write('OOOD'); sys.stderr.flush(); sys.exit(11)"]
    res = run_capture_subprocess(cmd, mode="finite_burst", startup_timeout=2.0, wall_timeout=5.0)
    assert res.returncode == 11
    assert res.uhd_overflow_markers >= 3
    assert res.device_error_detected is False
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pixi run pytest tests/test_usrp_runner.py -v`
Expected: FAIL (`ImportError: cannot import name 'run_capture_subprocess'`, `reset_usrp_usb` unexpected keyword argument `target_serial`, broadcast reset allowed).

- [ ] **Step 3: Implement hardened `common/runner.py`, clean `runner.py` shims, `common/acquisition/cli.py`, and fix legacy `src/main.py`**

In `common/runner.py`:
- Add `@dataclass class CaptureRunResult(returncode, snr_samples, device_error_detected, timed_out, uhd_overflow_markers, output_tail)`.
- Upgrade `reset_usrp_usb(target_serial: Optional[str] = None, target_usb_port: Optional[str] = None, allow_reset_all: bool = False) -> bool`:
  - Enumerate all sysfs devices with `idVendor in USRP_VENDOR_IDS`.
  - Filter by `target_usb_port` (sysfs dir basename) or normalized `target_serial` (`s.strip().lstrip("0").lower()`).
  - If `len(all_usrps) > 1` and neither target is given and `not allow_reset_all`: log error and return `False`.
- Implement `run_capture_subprocess(command, *, mode="finite_burst", num_samples=30, inactivity_timeout=0.5, startup_timeout=20.0, wall_timeout=120.0) -> CaptureRunResult` using `start_new_session=True`, `selectors.DefaultSelector`, raw `os.read(fd, 4096)`, `time.monotonic()`, UHD marker counter for unbuffered `'O'`/`'D'`/`'U'`/`'L'` stderr bursts, and clean `os.killpg` teardown.
- Classify exit codes: `rc == 2` never sets `device_error_detected`; `rc == 10` (or matched UHD device error in `snr_heartbeat`) sets `device_error_detected = True`; `rc == 11` sets `device_error_detected = False` (retryable without USB reset).
- Keep `run_grc_capture(...)` and `run_grc_capture_with_retry(..., capture_fn=None, reset_fn=None, target_serial=None, target_usb_port=None, reset_cooldown_seconds=5.0)` backward compatible, and update `qpsk_src/src/runner.py` & `16qam_src/src/runner.py` to pass `capture_fn=run_grc_capture, reset_fn=reset_usrp_usb` without mutating globals.
- Create `common/acquisition/cli.py` with subcommands:
  - `init-campaign -d <dir> [--technology rof_qpsk|rof_16qam] [--optical-source dfb|uspl] [--operator ...]`
  - `capture-raw`: works with OR without `--campaign-dir` (`experiment.toml` supplies defaults; CLI flags override), resolves `--uhd-python` / `OPTNET_UHD_PYTHON` (auto-probing `sys.executable` then `/usr/bin/python3`), orchestrates `--repeat`, retries on exit `10` (with scoped USB reset + `>=5s` cooldown) and `11` (without USB reset), aborts on exit `2`, prints concise QC summary per capture, and appends to `<dist>/captures.jsonl`.
  - `sync-readme -d <campaign_dir>`
- Fix `qpsk_src/src/main.py` and `16qam_src/src/main.py`: move `os.makedirs("./logs")` + `logging.basicConfig(...)` inside `main()`, change `--distance`/`--power` to `type=float`, add `--grc-script`, `--max-sample-rate`, `--gain` to `qpsk_src/src/main.py`, forward `--max-sample-rate` and `--gain` unconditionally, fail loudly (`return False`) when file move fails.

- [ ] **Step 4: Run tests to verify pass**

Run: `pixi run pytest tests/test_usrp_runner.py tests/test_16qam.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add common/runner.py common/acquisition/cli.py qpsk_src/src/runner.py 16qam_src/src/runner.py qpsk_src/src/main.py 16qam_src/src/main.py tests/test_usrp_runner.py
git commit -m "feat(acquisition): harden USRP runner with timeouts, safe USB reset, and unified raw capture CLI"
```

---

### Task 8: Phase 1 — Streaming ZIP64 `ZIP_STORED` `.npz` + External `.manifest.json` & Pipeline Mode Guard

**Files:**
- Modify: `common/compressor.py`
- Modify: `qpsk_src/pipeline.py:95-115`
- Modify: `16qam_src/pipeline.py:104-124`
- Modify: `tests/test_compressor.py`, `tests/test_pipeline.py`

- [ ] **Step 1: Write failing tests in `tests/test_compressor.py` and `tests/test_pipeline.py`**

Add to `tests/test_compressor.py`:
```python
def test_streaming_npz_writes_external_manifest_and_exact_pread_offsets(tmp_path: Path):
    import json, os, zipfile

    dist_dir = tmp_path / "rof_qpsk" / "uspl" / "stream_exp" / "0km"
    dist_dir.mkdir(parents=True)

    sig1 = np.arange(100, dtype=np.float32).astype(np.complex64) + 1j * np.arange(100, dtype=np.float32)
    sig2 = np.linspace(-1, 1, 64, dtype=np.float32).astype(np.complex64) - 0.5j
    f1 = dist_dir / "cap1.complex64"
    f2 = dist_dir / "cap2.complex64"
    sig1.tofile(f1)
    sig2.tofile(f2)
    (dist_dir / "cap1.meta.json").write_text(json.dumps({"sps": 4, "lo_locked": True}), encoding="utf-8")

    npz_path = compress_distance_folder(dist_dir, capture_mode="usrp_rx_raw")
    assert npz_path is not None
    manifest_path = npz_path.with_suffix(".manifest.json")
    assert manifest_path.exists()

    # NPZ must be ZIP_STORED, pure .npy members (no embedded JSON), and loadable with allow_pickle=False
    with zipfile.ZipFile(npz_path, "r") as zf:
        for info in zf.infolist():
            assert info.compress_type == zipfile.ZIP_STORED
            assert info.filename.endswith(".npy")
    with np.load(npz_path, allow_pickle=False) as data:
        assert set(data.files) == {"cap1", "cap2"}
        np.testing.assert_array_equal(data["cap1"], sig1)
        np.testing.assert_array_equal(data["cap2"], sig2)

    # Verify exact data_byte_offset in manifest via os.pread
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["signal_domain"] == "raw_iq"
    assert manifest["members"]["cap1"]["meta"]["lo_locked"] is True

    fd = os.open(npz_path, os.O_RDONLY)
    try:
        m1 = manifest["members"]["cap1"]
        raw_bytes = os.pread(fd, m1["size_bytes"], m1["data_byte_offset"])
        recovered = np.frombuffer(raw_bytes, dtype=np.complex64)
        np.testing.assert_array_equal(recovered, sig1)
    finally:
        os.close(fd)


def test_compressor_rejects_corrupt_truncated_complex64(tmp_path: Path):
    dist_dir = tmp_path / "exp" / "0km"
    dist_dir.mkdir(parents=True)
    (dist_dir / "truncated.complex64").write_bytes(b"\x00" * 13)
    with pytest.raises(ValueError, match="multiple of 8"):
        compress_distance_folder(dist_dir)
```

Add to `tests/test_pipeline.py`:
```python
def test_qpsk_pipeline_rejects_raw_iq_archive(tmp_path: Path):
    from common.compressor import compress_distance_folder
    from qpsk_src.pipeline import run_pipeline

    dist_dir = tmp_path / "rof_qpsk" / "uspl" / "raw_exp" / "0km"
    dist_dir.mkdir(parents=True)
    np.ones(64, dtype=np.complex64).tofile(dist_dir / "cap1.complex64")
    compress_distance_folder(dist_dir, capture_mode="usrp_rx_raw")

    tx_ref = tmp_path / "tx.txt"
    tx_ref.write_text("0101" * 16, encoding="utf-8")

    with pytest.raises(ValueError, match="raw_iq|usrp_rx_raw"):
        run_pipeline(dataset_dir=dist_dir.parent, tx_ref_path=tx_ref)
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pixi run pytest tests/test_compressor.py tests/test_pipeline.py::test_qpsk_pipeline_rejects_raw_iq_archive -v`
Expected: FAIL (missing `.manifest.json`, compressed ZIP instead of `ZIP_STORED`, no raw-mode rejection).

- [ ] **Step 3: Implement streaming ZIP64 `.npz` + external `.manifest.json` in `common/compressor.py` and mode guards in pipelines**

In `common/compressor.py`:
- Add `manifest_path_for_npz(npz_path: Path) -> Path` returning `npz_path.with_suffix(".manifest.json")`.
- Add `load_archive_manifest(npz_path: Path) -> Optional[dict]`.
- Rewrite `compress_distance_folder(...)`:
  - Check freshness against manifest (`{source_filename: (size_bytes, mtime_ns)}`) when both `.npz` and `.manifest.json` exist and `not force`.
  - Validate every `.complex64` has `st_size > 0` and `st_size % 8 == 0`.
  - Stream into `tmp_npz = target_npz_path.with_name(f"{target_npz_path.name}.tmp")` using `zipfile.ZipFile(tmp_npz, "w", compression=zipfile.ZIP_STORED, allowZip64=True)` and `zf.open(f"{stem}.npy", "w", force_zip64=True)`:
    - Serialize NPY 2.0 header via `io.BytesIO()` + `numpy.lib.format.write_array_header_2_0(buf, {"descr": "<c8", "fortran_order": False, "shape": (num_samples,)})` so `npy_header_bytes = len(header_bytes)`.
    - Stream file in 4 MiB chunks updating `hashlib.sha256()`.
    - Fold `<file_path.stem>.meta.json` if present.
  - After closing `zf`, read each member's local header at `zinfo.header_offset + 26` (`struct.unpack("<HH", ...)`) to compute exact `data_byte_offset = zinfo.header_offset + 30 + local_name_len + local_extra_len + npy_header_bytes`.
  - Write `tmp_manifest -> os.replace()` and `tmp_npz -> os.replace()`.
- Add `assert_symbol_domain_archive(npz_path: Path) -> None` helper used by `qpsk_src/pipeline.py` and `16qam_src/pipeline.py` (raises `ValueError` if manifest `signal_domain == "raw_iq"` or filename starts with `usrp_rx_raw_`). Also before calling `compress_distance_folder(dist_folder)` in `pipeline.py`, check if a `usrp_rx_raw_*.npz` or raw `.meta.json` exists and raise `ValueError` instead of creating a duplicate `usrp_rx_gui_*.npz`.

- [ ] **Step 4: Run tests to verify pass**

Run: `pixi run pytest tests/test_compressor.py tests/test_pipeline.py tests/test_16qam.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add common/compressor.py qpsk_src/pipeline.py 16qam_src/pipeline.py tests/test_compressor.py tests/test_pipeline.py
git commit -m "feat(compressor): stream O(1)-RAM ZIP64 ZIP_STORED npz with external manifest and raw-mode guard"
```

---

### Task 9: Phase 1 — Deduplicated Verified GITA Uploader (`common/uploader.py`, `common/cli.py`, `pixi.toml`)

**Files:**
- Modify: `common/uploader.py`
- Modify: `common/cli.py`
- Modify: `pixi.toml`
- Modify: `tests/test_uploader.py`, `tests/test_cli_compress_upload.py`

- [ ] **Step 1: Write failing tests in `tests/test_uploader.py` and `tests/test_cli_compress_upload.py`**

Update `tests/test_uploader.py`:
- Update `test_upload_dataset_to_gita_success_with_audit_log` to compress via `compress_distance_folder` (producing `.npz` + `.manifest.json`), verify default `include_raw=False` passes `--exclude=*.complex64` and `--skip-compress=npz/complex64/h5` (and omits `-z` / `--progress`), and reports `1 .npz, 0 .complex64`.
- Add `test_upload_dataset_to_gita_include_raw_opt_in` asserting `include_raw=True` uploads both `.npz` and `.complex64` without `--exclude=*.complex64`.
- Add `test_upload_dataset_to_gita_aborts_on_unarchived_complex64` asserting that when `.complex64` exists without a covering `.npz` + `.manifest.json` and `include_raw=False`, `upload_dataset_to_gita` returns `(False, ...)` with an actionable message mentioning `compress-dataset` / `--include-raw`.
- Add `test_upload_dataset_to_gita_aborts_when_no_npz_found` asserting that uploading an empty directory with `include_raw=False` and `dry_run=False` fails fast instead of silently uploading 0 files.
- Update `tests/test_cli_compress_upload.py` to test `--include-raw` opt-in vs default archive-only upload.

- [ ] **Step 2: Run tests to verify failure**

Run: `pixi run pytest tests/test_uploader.py tests/test_cli_compress_upload.py -v`
Expected: FAIL (default `include_raw` still `True`, no pre-flight guard, `-avz` still used).

- [ ] **Step 3: Implement verified archive-only default in `common/uploader.py`, tri-state flags in `common/cli.py`, and Pixi tasks in `pixi.toml`**

In `common/uploader.py`:
- Add `verify_archive_coverage(dataset_path: Path) -> Tuple[bool, str]` checking:
  1. At least one `*.npz` exists under `dataset_path`.
  2. For every folder containing `*.complex64`, a sibling `*.npz` + `*.manifest.json` exists whose `members` cover 100% of those `.complex64` filenames with matching `size_bytes`.
- Change `upload_dataset_to_gita(..., include_raw: bool = False, ...)`:
  - When `not include_raw`, run `verify_archive_coverage(local_path)` (fail fast on unarchived `.complex64` even in `dry_run=True`, and fail on zero `.npz` when `not dry_run`).
  - Use `rsync -av --partial --skip-compress=npz/complex64/h5 --chmod=Dg+s,ug+rwX,o-rwx` (no `-z`, no `--progress` when `capture_output=True`).
  - When `not include_raw`, exclude `*.complex64`, `*.COMPLEX64`, and loose `*.meta.json` (preserving `*.manifest.json`!).
  - Wrap remote `upload_log.jsonl` append with `flock` (`if command -v flock >/dev/null 2>&1; then ( flock -x 200; printf ... >> log ) 200>>log.lock; else printf ... >> log; fi`).

In `common/cli.py`:
- Add mutually exclusive `--include-raw` (opt-in) / `--exclude-raw` (default) flags to `add_upload_arguments(parser)`, retaining `--npz-only` as a deprecated alias for `--exclude-raw`.
- Pass `include_raw=bool(getattr(args, "include_raw", False))` into `upload_dataset_to_gita`.

In `pixi.toml` `[tasks]`:
```toml
init-campaign = "python3 -m common.acquisition.cli init-campaign"
capture-raw = "python3 -m common.acquisition.cli capture-raw"
sync-readme = "python3 -m common.acquisition.cli sync-readme"
```

- [ ] **Step 4: Run tests to verify pass**

Run: `pixi run pytest tests/test_uploader.py tests/test_cli_compress_upload.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add common/uploader.py common/cli.py pixi.toml tests/test_uploader.py tests/test_cli_compress_upload.py
git commit -m "feat(uploader): default to verified npz+manifest GITA uploads with --include-raw opt-in"
```

---

### Task 10: Phase 1 — Researcher-Facing Documentation & Full Suite Verification

**Files:**
- Modify: `README.md`
- Modify: `docs/usrp_capture_hardware.md`
- Modify: `docs/gita_datasets_workflow.md`
- Modify: `docs/experiment_readme_template.md`
- Modify: `qpsk_src/README.md`
- Modify: `16qam_src/README.md`

- [ ] **Step 1: Update all 6 researcher-facing docs to reflect Phase 0 & Phase 1 workflows**
  - `README.md`: Add `init-campaign`, `capture-raw`, `sync-readme` to Pixi Task Summary & Quick Workflows; remove stale `utils/` from Repository Architecture; document verified `.npz + .manifest.json` GITA default + `--include-raw` opt-in.
  - `docs/usrp_capture_hardware.md`: Write step-by-step lab runbook for both zero-config ad-hoc `pixi run capture-raw` and optional `experiment.toml` (`init-campaign` → `capture-raw` → `sync-readme`), explaining QC output, `--rx-serial` / `--rx-usb-port` safe resets on dual-USRP benches, and `generate_tx.py --mode csprng`.
  - `docs/gita_datasets_workflow.md`: Document ZIP64 `ZIP_STORED` `.npz`, external `.manifest.json` schema, pre-flight coverage check, and default archive-only upload (`--include-raw` opt-in).
  - `docs/experiment_readme_template.md`: Add `<!-- OPTNET:AUTO-INVENTORY:START -->` / `<!-- OPTNET:AUTO-INVENTORY:END -->` block in Section 5 with `pixi run sync-readme` instructions.
  - `qpsk_src/README.md` & `16qam_src/README.md`: Align CLI flags (`float` `--distance`/`--power`, `--grc-script`, `--max-sample-rate`, `--gain`) and point raw capture to `pixi run capture-raw`.

- [ ] **Step 2: Run full regression suite and CLI help smoke checks**

Run:
```bash
pixi run test && pixi run python3 -m common.acquisition.cli --help && pixi run python3 -m common.cli --help
```
Expected: 100% tests pass, zero errors, clean CLI help output.

- [ ] **Step 3: Commit**

```bash
git add README.md docs/usrp_capture_hardware.md docs/gita_datasets_workflow.md docs/experiment_readme_template.md qpsk_src/README.md 16qam_src/README.md
git commit -m "docs: document automated USRP raw capture suite, CSPRNG TX, and archive-only GITA uploads"
```
