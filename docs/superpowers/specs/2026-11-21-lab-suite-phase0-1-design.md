# OptNET ML — Phase 0 & Phase 1 Design Specification: Stability Fixes, Automated USRP Lab Suite, Provenance & Scalable Archival

**Date:** 2026-11-21  
**Scope:** Phase 0 (critical bug fixes & hygiene) and Phase 1 (hardened, self-documented USRP raw capture suite, SigMF-aligned provenance, streaming ZIP64 `.npz` archival, and verified deduplicated GITA upload).  
**Deferred to Phase 2 & 3 (out of scope for this spec):** Modular `common/dsp/` pipeline with `qpsk_grc_v2` (from `qpsk_src/grc/qpsk_rx_v2_burst.grc`) & `qpsk_offline_v1` presets, `windowing.py`, ML equalizer integration, and optional Pixi `[feature.dsp-gr]` (`gnuradio-core`) setup.

---

## 1. Goals & Confirmed Constraints

1. **Fix active P0/P1 scientific and runtime defects** before collecting new laboratory campaigns.
2. **Automate `usrp_rx_raw` laboratory acquisition** with direct hardware telemetry, immediate in-RAM quality checks, safe USB fault recovery on dual-USRP hosts, and zero data loss/falsification.
3. **Eliminate undocumented experimental context** via declarative `experiment.toml` campaign manifests, atomic per-capture `.meta.json` sidecars, append-only `captures.jsonl`, and automated `README.md` inventory synchronization.
4. **Scale archival & GITA uploads** to multi-GB raw sweeps (3–8+ GB/distance) with O(1) RAM streaming ZIP64 `ZIP_STORED` `.npz`, external `.manifest.json` sidecars, and verified archive-only GITA uploads (`--include-raw` opt-in).
5. **Prevent ML PRBS memorization without interrupting TX:** Support continuous single-file CSPRNG TX bitstreams (e.g., 2–4 Mbits) in `common/generate_tx.py` while keeping legacy 131,075-bit `tx.txt` files frozen and tracked by `tx_ref_sha256`.
6. **Hardware reality:** TX and RX NI USRP-2904 devices run on independent clocks (`clock_sync = "independent"`, no 10 MHz/PPS reference). Host `/usr/bin/python3` has GNU Radio `3.10.12.0` and `python-uhd 4.9.0`; Pixi runs Python `3.14.7` without UHD/GR.

---

## 2. Phase 0 — Immediate Bug Fixes & Scientific Hygiene

### 2.1 Cross-Python Compatibility & Plotting Fixes
- **`qpsk_src/plotter.py`:**
  - Add `from __future__ import annotations`, import `Tuple` in `typing`, and import `numpy as np` at module top (eliminates `NameError: name 'np' is not defined` on Python 3.10–3.13 hosts currently masked by Python 3.14 PEP 649).
  - In `generate_ber_plots` and `generate_evm_plots`, only append a PNG path to `generated_files` when the plot was actually generated (prevents returning non-existent file paths when `snr_db` is all-NaN in `usrp_rx_raw` datasets).

### 2.2 16-QAM Polar EVM Mathematical Fix
- **`16qam_src/diagnostics.py` (`compute_polar_evm`):**
  - Replace unweighted `evm_theta_pct = sqrt(mean(delta_theta**2)) * 100.0` with radius-weighted tangential error:
    ```python
    e_theta = r_tx * delta_theta
    evm_theta_pct = float(np.sqrt(np.mean(e_theta**2) / p_ref) * 100.0)
    ```
  - Eliminates the false `+2.76 dB` bias toward "Laser Phase Noise" on 3-ring 16-QAM while remaining algebraically identical for constant-modulus QPSK (`r_tx ≡ 1`).

### 2.3 Full-Burst Periodic Synchronization & Odd-PRBS Tiling
- **`qpsk_src/pipeline.py` (`load_tx_reference`):**
  - Mirror `16qam_src/pipeline.py`'s exact periodic tiling: repeat `bits` by `2 // math.gcd(len(bits), 2)` passes so odd-length bit files (including the existing 131,075-bit `tx.txt`) produce their exact full symbol period (`131,075` symbols, covering both even and odd 2-bit pack alignments).
- **`qpsk_src/demodulator.py` & `16qam_src/demodulator.py`:**
  - Add `sync_signals_periodic(tx_period: np.ndarray, rx: np.ndarray, eps: float = 1e-9) -> Tuple[np.ndarray, np.ndarray, int]`:
    - Finds the symbol alignment offset `start_phase ∈ [0, P)` (`P = len(tx_period)`) via FFT complex cross-correlation against a contiguous slice of `rx` (at least `min(len(rx), P)` symbols, using circular correlation when `len(rx) >= P` or correlation against a 2-period tiled `tx_period` when `len(rx) < P`).
    - Constructs the full-length periodic reference `tx_aligned = tx_period[(np.arange(len(rx)) + start_phase) % P]` so **100% of captured burst symbols** (e.g., all 327,680 symbols instead of 65,538 / 131,075) are evaluated for BER and EVM.
  - Add optional `periodic_tx: bool = False` parameter to `process_signal(...)`:
    - Default `False` preserves 100% backward compatibility for synthetic finite-burst unit tests with leading/trailing zeros.
    - Pass `periodic_tx=True` from `qpsk_src/pipeline.py`, `16qam_src/pipeline.py`, `qpsk_src/cli.py`, `16qam_src/cli.py`, and `tools/offline_dsp.py` (where USRP TX always loops `repeat=True`).

### 2.4 `tools/offline_dsp.py` Immediate Fixes
- Pass contiguous `raw_iq` directly to `blocks.vector_source_c(raw_iq, False)` (remove `.tolist()`).
- Use exact `1.0 / np.sqrt(2.0)` for QPSK constellation points and call `.set_npwr(1.0)` on the 16-QAM `constellation_calcdist`.
- Pass explicit odd RRC tap count `11 * samp_sym + 1`.
- Set 16-QAM CMA modulus to `1.32` (Godard $R_2 = E[\|s\|^4]/E[\|s\|^2]$ for unit-power square 16-QAM; keep `1.0` for QPSK).

### 2.5 Security, Metadata, Dependencies & CSPRNG TX Generator
- **`qpsk_src/pipeline.py` & `16qam_src/pipeline.py`:** Replace `np.load(npz_path, allow_pickle=True)` with `allow_pickle=False`.
- **`common/metadata.py`:** Support optional leading `-` on `osnr_db` and `snr_db` (`r"osnr(-?\d+(?:[pP\.]\d+)?)dB"`, `r"(?<![oO])snr(-?\d+(?:[pP\.]\d+)?)dB"`). Also accept `otnr` as an alias for `osnr_db` when parsing optical noise tokens (`r"(?:osnr|otnr)(-?\d+(?:[pP\.]\d+)?)dB"`), keeping exact backward compatibility with existing `osnr` filenames.
- **`pixi.toml`:** Require `python = ">=3.11"` (guarantees stdlib `tomllib`) and explicitly declare `scipy = ">=1.10"`.
- **`README.md`:** Remove the stale `utils/` entry from the repository tree.
- **`common/generate_tx.py`:**
  - Keep existing LFSR PRBS CLI (`--order`) 100% backward compatible.
  - Add `--mode {prbs,csprng}` (default `prbs` when `--order` is given). In `csprng` mode (`--num-bits`, default `2097152` = 2 Mbits, validated divisible by 4; `--seed`, integer seed), generate a deterministic, cryptographically strong bitstream using `hashlib.shake_256(f"optnet-ml-tx-v1:{seed}".encode()).digest(num_bits // 8)` unpacked to ASCII `'0'`/`'1'`, and emit a companion `<output>.txmeta.json` recording `mode`, `seed`, `num_bits`, `sha256`, and `zeros_fraction` (verifying ~0.5 balance).
  - Do **not** overwrite existing `qpsk_src/data/tx.txt` or `16qam_src/data/tx.txt`.

---

## 3. Phase 1 — Automated USRP Lab Suite, Provenance & Scalable Archival

### 3.1 Package Layout
```text
common/
├── acquisition/
│   ├── __init__.py          # Public exports for campaign config, naming, QC, worker orchestration
│   ├── campaign.py          # Strict experiment.toml dataclasses + loader + frozen snapshot + README sync
│   ├── naming.py            # Collision-free deterministic filenames (_repNNN_<UTC>) + 'p' decimal formatting
│   ├── qc.py                # Fast in-RAM signal QC (RMS dBFS, DC offset, peak, clipping ratio, SHA-256)
│   ├── uhd_worker.py        # Standalone subprocess worker (python-uhd primary + gnuradio.uhd fallback)
│   └── cli.py               # Unified automated capture & sync-readme CLI
├── runner.py                # Hardened subprocess supervisor (finite_burst + snr_heartbeat, safe USB reset)
├── compressor.py            # Streaming O(1)-RAM ZIP64 ZIP_STORED .npz + external .manifest.json sidecar
├── uploader.py              # Verified archive-only GITA uploader (--include-raw opt-in, --skip-compress, flock)
└── cli.py                   # Tri-state --include-raw / --exclude-raw (--npz-only alias) + campaign commands
```

### 3.2 Campaign Provenance (`experiment.toml`, Sidecars & `sync-readme`) — Zero-Friction Researcher Ergonomics
- **100% transparent telemetry:** `<capture_stem>.meta.json`, `captures.jsonl`, `.campaign_snapshot.json`, and `<archive_stem>.manifest.json` are generated, verified, and updated **completely automatically** by the tooling. The researcher never creates or hand-edits any JSON/manifest file.
- **`experiment.toml` is optional and reduces CLI typing:**
  - Ad-hoc lab captures work directly from CLI flags without any `experiment.toml`.
  - For formal campaigns, a single `init-campaign -d <campaign_dir>` command scaffolds `experiment.toml` with sensible defaults (every `[optical_bench]` field is optional, e.g., DFB setups omit `aawg_channel`).
  - Once present, `experiment.toml` supplies defaults for fixed campaign flags (`--freq`, `--gain`, `--max-sample-rate`, `--samp-sym`, `--power`, `--usrp-args`), so during a sweep the researcher only passes the changing setpoint (e.g., `--distance 20 --osnr 28.5 --repeat 10`), and CLI flags always override TOML defaults.
1. **`experiment.toml` (optional, campaign root):** Parsed with stdlib `tomllib` into frozen dataclasses (`CampaignConfig`, `ExperimentMeta`, `OpticalBenchConfig`, `RfUsrpConfig`, `TxReferenceConfig`), rejecting typos/unknown keys outside `[notes]` while allowing optional `[optical_bench]` fields to be omitted:
   ```toml
   schema_version = 1

   [experiment]
   name = "nlna_step0p5db_370ma_650mhz_ch24"
   technology = "rof_qpsk"            # "rof_qpsk" | "rof_16qam"
   optical_source = "uspl"            # "dfb" | "uspl"
   capture_mode = "usrp_rx_raw"       # "usrp_rx_raw" | "usrp_rx_headless" | "usrp_rx_gui"
   optical_noise_metric = "otnr"      # "osnr" | "otnr"
   operator = "cesar"
   objective = "Raw I/Q RoF QPSK sweep for CMA vs ML equalizer benchmarking"

   [optical_bench]
   laser_current_ma = 370.0
   aawg_channel = "ch24"
   lna_enabled = false
   edfa_gains_db = [15.0, 12.0]
   mzm_bias_v = 2.4
   fiber_distances_km = [0.0, 20.0]
   attenuator_step_db = 0.5

   [rf_usrp]
   tx_usrp_serial = ""
   rx_usrp_serial = ""
   rx_usb_port = ""                   # Optional Linux sysfs topology e.g. "1-4.2"
   center_freq_mhz = 650.0
   max_sample_rate_mhz = 61.44
   samp_rate_div = 1
   samp_sym = 4
   rrc_beta = 0.35
   tx_gain_db = 40.0
   rx_gain_db = 40.0
   antenna = "TX/RX"
   clock_sync = "independent"         # "independent" | "10mhz_pps"

   [tx_reference]
   path = "qpsk_src/data/tx.txt"
   sequence_type = "prbs17"           # "prbs17" | "csprng" | "whitened_payload"
   ```
   - On campaign start, `campaign.py` computes `tx_ref_sha256`, `experiment_toml_sha256`, `git_commit`, `git_dirty`, and writes a frozen provenance record `.campaign_snapshot.json` in the campaign directory.
2. **Per-Capture Sidecar (`<capture_stem>.meta.json`) & Distance Log (`captures.jsonl`):**
   - Written atomically alongside each `.complex64` file with SigMF-aligned core fields (`datatype: "cf32_le"`, `sample_rate`, `frequency`, `datetime`, `hw`) plus OptNET telemetry (`capture_mode`, `signal_domain`, `sps`, `requested_rf`, `coerced_rf`, `lo_locked`, `usrp_serial`, `uhd_backend`, `uhd_overflows_warmup`, `uhd_overflows_burst`, `retries`, `usb_reset_used`, `qc`, `setpoint`, `tx_ref_sha256`, `burst_sha256`, `git_commit`).
   - Each completed capture appends one JSON line (with `flush()` + `os.fsync()`) to `<distance_dir>/captures.jsonl`.
3. **Automated Documentation (`pixi run sync-readme -d <campaign_dir>`):**
   - Reads `experiment.toml` + all `<distance>/captures.jsonl` (or `<archive>.manifest.json`) and updates a demarcated block (`<!-- OPTNET:AUTO-INVENTORY:START -->` … `<!-- OPTNET:AUTO-INVENTORY:END -->`) in `<campaign_dir>/README.md` with exact capture counts per distance, OSNR/OTNR sweep bounds, hardware readback summary, overflow/clipping anomalies, and `tx_ref_sha256`.

### 3.3 Collision-Free Honest Naming (`common/acquisition/naming.py`)
- Completely removes SNR jitter (`±0.01..±0.03 dB`) and the 7-collision silent drop bug.
- Formats `float` values (`power`, `distance`, `optical_noise`, `freq`, `bitrate`, optional `snr`) cleanly with `p` as decimal separator (`0p5km`, `-2p5dBm`), remaining 100% parseable by `common.metadata.parse_filename_metadata`.
- Filename pattern:
  - Raw mode (no live SNR): `rof_<P>dBm_<D>km_<osnr|otnr><O>dB_<F>mhz_<R>mbps_rep<NNN>_<YYYYMMDDTHHMMSSZ>.complex64`
  - Legacy SNR-probe mode: `rof_<P>dBm_<D>km_<osnr|otnr><O>dB_<F>mhz_<R>mbps_snr<S>dB_rep<NNN>_<YYYYMMDDTHHMMSSZ>.complex64`
- Uniqueness is guaranteed by monotonically incrementing `repNNN` (scanning existing files in destination) + UTC timestamp, never mutating physical measurements. If the destination write/move fails, raise an explicit error and return `False` (never silently report success).

### 3.4 Subprocess-Isolated Raw USRP Worker (`common/acquisition/uhd_worker.py`)
- Standalone Python script executed via `--uhd-python` / `OPTNET_UHD_PYTHON` (resolver probes `sys.executable`, then `/usr/bin/python3`, verifying `from uhd.usrp import MultiUSRP` or `from gnuradio import uhd`).
- **Arguments:** `--freq-hz`, `--samp-rate-hz`, `--gain-db`, `--antenna`, `--bandwidth-hz` (optional), `--n-skip-samples`, `--n-save-samples`, `--usrp-args`, `--clock-sync`, `--output-iq`, `--telemetry-out`, `--backend {auto,uhd,gr_uhd}`, `--max-burst-overflows` (default `0`), `--max-clipping-ratio` (default `0.01`).
- **Capture behavior:**
  1. **Primary (`uhd`, `python-uhd` `MultiUSRP`):**
     - Sanitizes `usrp_args` (never prepends leading `,` when empty; appends `num_recv_frames=1024` only if absent).
     - Configures rate, frequency, gain, antenna, bandwidth; calls `set_time_now(uhd.types.TimeSpec(0.0))` when `clock_sync == "independent"` (eliminates the 1–2 s `set_time_unknown_pps` stall).
     - Polls `lo_locked` (guarded via `get_rx_sensor_names(0)`) up to 1.0 s.
     - Opens `get_rx_stream(StreamArgs("fc32", "sc16"))` and loops `streamer.recv(chunk_buf, rx_md, timeout=3.0, one_packet=False)` with `chunk_buf` of `262,144` `complex64` samples (C++ UHD runs with GIL released).
     - Discards `n_skip_samples` while counting `uhd_overflows_warmup`; fills pre-allocated `burst_buf` (`n_save_samples`) while counting `uhd_overflows_burst` on any `rx_md.error_code == RXMetadataErrorCode.overflow` (or `late`/`broken_chain`).
     - Issues `STREAM_MODE_STOP_CONT` **before** running QC and disk writes.
  2. **Fallback (`gr_uhd`, `gnuradio.uhd.usrp_source`):**
     - Same UHD configuration, `set_time_now`, `lo_locked` check, and coerced RF readback.
     - Connects `usrp_source -> skiphead(n_skip) -> head(n_save) -> vector_sink_c(1, n_save)` for bursts `<= 256 MiB` (zero disk I/O jitter; counts in-window discontinuities via `max(0, len(rx_time_tags) - 1)`), falling back to `file_sink` only above `256 MiB`.
  3. **In-RAM QC & Atomic Writes (`common/acquisition/qc.py`):**
     - Computes `rms_dbfs`, `dc_offset_i`, `dc_offset_q`, `peak_abs`, `clipping_fraction` (`mean((|I|>=0.98) | (|Q|>=0.98))`), `num_samples`, and `burst_sha256`.
     - Atomically writes `.complex64.tmp -> os.replace()` and `--telemetry-out .tmp -> os.replace()`.
  4. **Typed Exit Codes:**
     - `0`: Capture succeeded and passed QC (`uhd_overflows_burst <= max_burst_overflows`, `lo_locked == True`, `clipping_fraction <= max_clipping_ratio`).
     - `2`: Invalid CLI / configuration error (**abort immediately, never retry or USB-reset**).
     - `10`: UHD/USB hardware error (`LookupError`, `RuntimeError`, timeout, missing device) → **eligible for scoped USB reset + retry**.
     - `11`: RF / QC failure (LO unlock, burst overflow, severe ADC clipping, truncated capture) → **retry without USB reset** (telemetry JSON is still written for diagnosis).

### 3.5 Hardened Subprocess Runner (`common/runner.py`)
- **Safe targeted USB reset:**
  - `reset_usrp_usb(target_serial: Optional[str] = None, target_usb_port: Optional[str] = None, allow_reset_all: bool = False) -> bool`.
  - Discovers all Ettus/NI devices (`idVendor in ("2500", "3923")`) under `/sys/bus/usb/devices/*`.
  - If `target_usb_port` is provided, resets only the matching sysfs device directory name (e.g., `1-4.2`).
  - Else if `target_serial` is provided, matches case-insensitively (stripping leading zeros) against sysfs `serial`.
  - **Hard multi-USRP safety invariant:** If `>1` Ettus/NI device is attached and neither `target_serial` nor `target_usb_port` is given, **refuses to reset and logs an actionable error** unless `allow_reset_all=True` (prevents killing the active TX USRP on shared benches).
  - Default post-reset cooldown: `reset_cooldown_seconds = 5.0` (matches NI USRP-2904 / FX3 re-enumeration latency).
- **Non-blocking `selectors` supervisor (`run_capture_subprocess`):**
  - Runs worker in its own process group (`start_new_session=True`), monitors raw stdout/stderr fd via `selectors.DefaultSelector` + `os.read(fd, 4096)` (no `O_NONBLOCK` + `TextIOWrapper.readline()` race), and tracks `time.monotonic()` against both **`startup_timeout`** (default `20.0 s`, fixes infinite hang) and **`wall_timeout`** (default `120.0 s`).
  - Counts raw UHD stderr overflow/drop characters (`O`, `D`, `U`, `L`) accurately even without trailing newlines.
  - Supports `mode="finite_burst"` (succeeds on `returncode == 0` + verified `.complex64` byte size + telemetry JSON) and `mode="snr_heartbeat"` (legacy GRC GUI/headless scripts collecting `message_debug` SNR lines).
  - Never triggers USB reset on CLI exit code `2`; triggers USB reset only on exit code `10` (or matched UHD device error pattern in legacy mode).
  - Remove thread-unsafe global monkeypatching in `qpsk_src/src/runner.py` and `16qam_src/src/runner.py` (clean wrapper delegation).
- **Fix legacy orchestrators (`qpsk_src/src/main.py`, `16qam_src/src/main.py`):**
  - Remove import-time `os.makedirs("./logs")` + `logging.basicConfig(...)` side effects (configure logging inside `main()`).
  - Change `--distance` and `--power` to `type=float`, add `--grc-script`, `--max-sample-rate`, and `--gain` to `qpsk_src/src/main.py` (parity with `16qam_src/src/main.py`), always forward `--max-sample-rate` and `--gain` unconditionally, and delegate raw captures cleanly to `common.acquisition`.

### 3.6 Streaming ZIP64 `.npz` Archiver (`common/compressor.py`) & Pipeline Mode Guard
- **Streaming O(1)-RAM `ZIP_STORED` `.npz`:**
  - Validate every `.complex64` file has `st_size > 0` and `st_size % 8 == 0` (fail fast on truncated/corrupt files instead of silently archiving garbage).
  - Stream member by member into `<target>.npz.tmp` via `zipfile.ZipFile(..., mode="w", compression=zipfile.ZIP_STORED, allowZip64=True)` and `zf.open(f"{stem}.npy", mode="w", force_zip64=True)`:
    - Write NumPy v2.0 header (`numpy.lib.format.write_array_header_2_0`) with `descr="<c8"`, `fortran_order=False`, `shape=(num_samples,)`.
    - Stream raw bytes in 4 MiB chunks while updating per-member SHA-256.
    - Record exact ZIP payload `data_byte_offset` by reading each entry's local file header (`header_offset + 26`, unpacking `<HH` for `(local_name_len, local_extra_len)` because ZIP64 local vs. central directory `extra` lengths differ) so `data_byte_offset = header_offset + 30 + local_name_len + local_extra_len + npy_header_len`, enabling future O(1) `os.pread` PyTorch window slicing on GITA.
  - Write **external sibling `<archive_stem>.manifest.json.tmp`** (never embedded inside the ZIP, preserving 100% compatibility with `np.load(..., allow_pickle=False)` and `tests/test_compressor.py`), containing:
    - `schema_version: 1`, `archive_name`, `created_utc`, `capture_mode`, `signal_domain` (`"raw_iq"` if `capture_mode == "usrp_rx_raw"` else `"recovered_symbols"`), `storage_dtype: "complex64"`, `sps` (from folded `.meta.json` / `experiment.toml` if available), `git_commit`, `member_count`, and `members: {stem: {source_filename, size_bytes, num_samples, sha256, data_byte_offset, npy_header_bytes, mtime_ns, meta: <folded .meta.json or null>}}`.
  - Atomically swap both `.npz.tmp -> .npz` and `.manifest.json.tmp -> .manifest.json` via `os.replace()`.
  - **Manifest-based freshness check:** Skip rebuild only when both `.npz` and `.manifest.json` exist, `not force`, and the directory's `*.complex64` `{filename: (size_bytes, mtime_ns)}` matches the manifest exactly.
- **Pipeline Mode Guard (`qpsk_src/pipeline.py`, `16qam_src/pipeline.py`):**
  - Before invoking 1-sps `process_signal()`, inspect the sibling `<archive_stem>.manifest.json` (or `.npz` filename prefix `usrp_rx_raw_`). If `signal_domain == "raw_iq"` (or `usrp_rx_raw`), raise an explicit `ValueError` instructing the user to run offline DSP first rather than silently producing garbage `BER ≈ 0.5` or creating a duplicate `usrp_rx_gui_*.npz`.
  - When a distance folder already contains a `usrp_rx_raw_*.npz` or `.meta.json` indicating raw mode, `run_pipeline` must never re-compress it as `usrp_rx_gui`.

### 3.7 Deduplicated, Verified GITA Uploader (`common/uploader.py` & `common/cli.py`)
- **New default (`include_raw: bool = False`):**
  - By default, `upload_dataset_to_gita` uploads `.npz`, `.manifest.json`, `experiment.toml`, `captures.jsonl`, `README.md`, and CSV/plot outputs, excluding `*.complex64` (and loose per-capture `*.meta.json` once folded into `.manifest.json`, unless `include_raw=True`).
  - Expose `--include-raw` (opt-in) and `--exclude-raw` (default) in `common/cli.py` (retaining `--npz-only` as a backward-compatible alias for `--exclude-raw`).
- **Hard Pre-Flight Integrity Gate (when `include_raw=False`):**
  - Before invoking `rsync`, verify:
    1. At least one `.npz` archive exists under `dataset_path`.
    2. For every distance folder containing `.complex64` files, a corresponding `.npz` AND `<archive>.manifest.json` exist and cover 100% of those `.complex64` filenames (matching file sizes).
  - If any `.complex64` file is unarchived or missing from a manifest, **abort immediately with an actionable message** (`Run 'pixi run compress-dataset -d ...' first, or pass --include-raw`) so an accidental `upload-dataset` can never silently upload 0 files and succeed.
- **Transfer & Concurrency Hygiene:**
  - Replace `rsync -avz --progress` with `rsync -av --partial --skip-compress=npz/complex64/h5` (drops pointless zlib compression on incompressible float32 streams and avoids buffering `--progress` output when `capture_output=True`).
  - Wrap remote `upload_log.jsonl` append with `flock` (`( flock -x 200; printf ... >> log ) 200>>log.lock` with fallback if `flock` is unavailable).
- **Tests & Docs Updates:**
  - Update `tests/test_uploader.py`, `tests/test_cli_compress_upload.py`, and `tests/test_compressor.py` to verify the new `.npz + .manifest.json` default, pre-flight guard, and `--include-raw` opt-in.

### 3.8 Researcher-Facing Documentation Deliverables
Every new capability in Phase 0 and Phase 1 ships with updated, copy-paste-ready guides so any member of LAFI/SOFA can operate the suite on day one:
- **[`README.md`](file:///home/cesar/Development/optnet_ml/README.md):** Update Quick Start, Pixi Task Summary (`init-campaign`, `capture-raw`, `sync-readme`, `compress-and-upload`), repository tree (removing stale `utils/`), and the new `.npz + .manifest.json` upload default (`--include-raw` opt-in).
- **[`docs/usrp_capture_hardware.md`](file:///home/cesar/Development/optnet_ml/docs/usrp_capture_hardware.md):** Complete step-by-step lab runbook covering both ad-hoc CLI captures and `experiment.toml` campaigns, interpreting immediate QC alerts (ADC clipping, overflows, LO lock), dual-USRP safe serial/USB-port reset configuration (`--rx-usb-port`), and generating CSPRNG TX bitstreams (`generate_tx.py --mode csprng`).
- **[`docs/gita_datasets_workflow.md`](file:///home/cesar/Development/optnet_ml/docs/gita_datasets_workflow.md):** Update upload policy (verified `.npz + .manifest.json` default, `--include-raw` opt-in, pre-flight verification behavior) and document the `.manifest.json` schema.
- **[`docs/experiment_readme_template.md`](file:///home/cesar/Development/optnet_ml/docs/experiment_readme_template.md):** Add `<!-- OPTNET:AUTO-INVENTORY:START/END -->` markers and document how `sync-readme` populates Section 5 automatically from `experiment.toml` + `captures.jsonl`.
- **[`qpsk_src/README.md`](file:///home/cesar/Development/optnet_ml/qpsk_src/README.md) & [`16qam_src/README.md`](file:///home/cesar/Development/optnet_ml/16qam_src/README.md):** Align CLI examples and flags (`float` `--distance`/`--power`, `--grc-script`, `--gain`) with actual code and point raw captures to the unified acquisition workflow.

---

## 4. Testing & Verification Strategy

1. **Unit tests (Pixi `pytest`, zero hardware required):**
   - Phase 0 regressions: Python `<3.14` static import check for `qpsk_src/plotter.py`, 16-QAM AWGN polar EVM isotropy test (`|panr_db| < 0.5 dB` under isotropic AWGN!), odd-length PRBS periodic sync evaluating 100% of a 327,680-symbol burst (both QPSK and 16-QAM), negative SNR/OSNR & `otnr` metadata parsing, `generate_tx.py --mode csprng` determinism/balance/SHA-256 test.
   - Phase 1 unit tests: `experiment.toml` strict validation (unknown key rejection, snapshot, `sync-readme` idempotency), collision-free `naming.py` (100+ repeats without mutating SNR, `p` decimal formatting), `qc.py` clipping/RMS/DC/SHA-256 math, `runner.py` startup/wall timeouts, `selectors` UHD `'O'`/`'D'` counter, typed exit code handling (`2` no reset, `10` reset, `11` retry no reset), multi-USRP safety refusal in `reset_usrp_usb()`, streaming ZIP64 `.npz` + `.manifest.json` round-trip (`allow_pickle=False`, exact `data_byte_offset` verified via `os.pread`), `pipeline.py` raw-mode guard, and `uploader.py` pre-flight check + `--include-raw` opt-in.
2. **Host GNU Radio & UHD smoke tests (system `/usr/bin/python3`, gracefully skipped when absent):**
   - `uhd_worker.py --help` and dry/mocked `uhd`/`gr_uhd` backend tests.
   - Existing `test_gnuradio_16qam_end_to_end_simulation` + `tools/offline_dsp.py` QPSK & 16-QAM (`modulus=1.32`) end-to-end BER==0 verification.
3. **Full regression gate:** `pixi run test` must pass 100% with zero warnings/regressions before any commit.
