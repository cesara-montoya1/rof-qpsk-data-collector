# OptNET ML

Repository: <https://github.com/cesara-montoya1/rof-qpsk-data-collector>  
Maintained by: **LAFI / SOFA Research Group**, Universidad de Antioquia

With **OptNET ML**, you can acquire, validate, compress, upload, demodulate, and diagnose experimental **Radio-over-Fiber (RoF)** optical signals modulated in **Quadrature Phase-Shift Keying (QPSK)** and **16-Quadrature Amplitude Modulation (16-QAM)**. It replaces ad-hoc capture scripts and manual spreadsheets with a reproducible Python and [Pixi](https://pixi.sh/) pipeline spanning Universal Software Radio Peripheral (USRP) receivers in the laboratory and High-Performance Computing (HPC) processing on the GITA cluster.

> **Scope:** OptNET ML focuses on physical-layer signal acquisition, offline digital signal processing (DSP), channel diagnostics, and centralized dataset management. It is not an optical fiber propagation simulator.

---

## Table of Contents

- [Documentation Map (Where to Find Instructions)](#documentation-map-where-to-find-instructions)
- [Key Features](#key-features)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Usage & Core Workflows](#usage--core-workflows)
  - [1. Lab Acquisition: Headless USRP TX + Raw I/Q RX](#1-lab-acquisition-headless-usrp-tx--raw-iq-rx)
  - [2. Verify a Single Capture (Raw I/Q or 1-sps Symbols)](#2-verify-a-single-capture-raw-iq-or-1-sps-symbols)
  - [3. Validate, Archive, and Upload a Dataset to GITA](#3-validate-archive-and-upload-a-dataset-to-gita)
  - [4. Batch Demodulation and Plotting](#4-batch-demodulation-and-plotting)
  - [Pixi Task Summary](#pixi-task-summary)
- [Repository Architecture](#repository-architecture)
- [Running Tests](#running-tests)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [Credits & License](#credits--license)

---

## Documentation Map (Where to Find Instructions)

Use this table as your starting index to jump directly to the exact runbook or reference for each task:

| What You Want to Do | Primary Guide & Section |
| :--- | :--- |
| **Start a lab session (discover USRP serials/USB ports + launch headless TX & raw RX)** | [`docs/usrp_capture_hardware.md` §0–§2](docs/usrp_capture_hardware.md#0-bench-pre-flight-and-launching-the-headless-usrp-transmitter) |
| **Change sample rate, `samp_sym`, modulation (`QPSK` ↔ `16-QAM`), or TX bit file** | [`docs/usrp_capture_hardware.md` §3](docs/usrp_capture_hardware.md#3-parameter-versatility-and-common-lab-adjustments) |
| **Verify a raw I/Q burst (`tools/offline_dsp.py`) or 1-sps capture (`check-signal`)** | [§2 below](#2-verify-a-single-capture-raw-iq-or-1-sps-symbols) · [`docs/usrp_capture_hardware.md` §3.4](docs/usrp_capture_hardware.md#34-bench-verification-of-raw-iq-captures) |
| **Generate ML-safe SHAKE-256 CSPRNG or PRBS TX bitstreams (`common.generate_tx`)** | [`docs/usrp_capture_hardware.md` §7](docs/usrp_capture_hardware.md#7-generating-ml-safe-csprng-tx-bitstreams-anti-memorization) |
| **Understand live QC alerts (`RMS dBFS`, clipping, overflows), exit codes & dual-USRP USB safety** | [`docs/usrp_capture_hardware.md` §4–§6](docs/usrp_capture_hardware.md#4-interpreting-live-qc-alerts-and-typed-exit-codes) |
| **Configure SSH, pack ZIP64 `.npz` + `.manifest.json`, and upload to GITA (`sofa` group)** | [`docs/gita_datasets_workflow.md` §2–§4](docs/gita_datasets_workflow.md#2-one-time-ssh-setup-private-per-researcher) |
| **Document an experiment (`experiment.toml`, Mermaid bench schematic & `sync-readme`)** | [`docs/experiment_readme_template.md`](docs/experiment_readme_template.md) · [`docs/usrp_capture_hardware.md` §2](docs/usrp_capture_hardware.md#2-option-b--full-campaign-workflow-init-campaign--capture-raw--c--sync-readme) |
| **Run batch 1-sps demodulation, BER/EVM curves & physical channel diagnostics** | [§4 below](#4-batch-demodulation-and-plotting) · [`docs/channel_diagnostics.md`](docs/channel_diagnostics.md) · [`docs/csv_metrics_reference.md`](docs/csv_metrics_reference.md) |
| **Use legacy 1-sps GRC flowgraphs (`usrp_rx_gui` / `usrp_rx_headless`) or package CLIs** | [`qpsk_src/README.md`](qpsk_src/README.md) · [`16qam_src/README.md`](16qam_src/README.md) · [`docs/usrp_capture_hardware.md` §8](docs/usrp_capture_hardware.md#8-legacy-grc-receiver-orchestrators-usrp_rx_gui--usrp_rx_headless) |

---

## Key Features

- **Modulation-agnostic core (`common/`):** Shared dataset validation, filename metadata parsing, Error Vector Magnitude (EVM) computation, atomic CSV storage with automatic `.csv.bak` rotation, PRBS and deterministic SHAKE-256 CSPRNG TX bitstream generation (`common/generate_tx.py --mode csprng`) for ML anti-memorization, and scoped USRP USB auto-recovery shared by both QPSK and 16-QAM packages.
- **Automated raw USRP acquisition & campaign workflow (`common/acquisition/`):** Run zero-config ad-hoc bursts (`pixi run capture-raw -o ...`) or full `experiment.toml` campaigns (`pixi run init-campaign` → `pixi run capture-raw -c ...` → `pixi run sync-readme`) with dual-backend capture (`python-uhd` primary + `gnuradio.uhd` fallback), live in-RAM QC (`RMS dBFS`, clipping, overflows, LO lock), typed retry exit codes, and dual-USRP-safe scoped USB resets (`ioctl(USBDEVFS_RESET)`).
- **Streaming O(1)-RAM ZIP64 archival + external manifests:** Packs `.complex64` captures into uncompressed ZIP64 (`ZIP_STORED`) self-contained archives (`<capture_mode>_<technology>_<source>_<scenario>_<distance>.npz`) alongside external `<archive>.manifest.json` sidecars with SHA-256 checksums, folded `.meta.json` telemetry, `signal_domain`, and exact `data_byte_offset` offsets for O(1) `os.pread` ML slicing.
- **Verified archive-only GITA uploads over SSH/rsync:** Uploads verified `.npz` + `.manifest.json` archives (plus campaign metadata/CSVs/README) to GITA's `sofa` UNIX group by default—excluding loose `.complex64` and per-capture `.meta.json` unless `--include-raw` is passed—with a pre-flight archive coverage guard, mandatory personal SSH identity (`-i` / `OPTNET_GITA_KEY`), `flock`-protected `upload_log.jsonl` auditing, and campus Wi-Fi port-block detection (`VisitanteUdeA` / `SoyUdeA`).
- **Offline DSP & physical diagnostics:** FFT-accelerated time/phase synchronization, 4-rotation Bit Error Rate (BER) search, optional Gray-coded differential encoding/decoding (`--differential`, cycle-slip-immune for both QPSK and 16-QAM), RMS/peak/best-window EVM, polar amplitude-vs-phase breakdown, error Power Spectral Density (PSD), 2D constellation density, burst error profiles, and a raw-mode guard preventing accidental 1-sps demodulation of `usrp_rx_raw` captures.

---

## Prerequisites

- **Linux (x86_64)** with [Pixi](https://pixi.sh/) installed (manages Python `>=3.11`, NumPy, SciPy, Pandas, Matplotlib, Seaborn, tqdm, and Pytest).
- **For live USRP signal capture only:** System `python-uhd` and/or GNU Radio 3.10+ (`gnuradio.uhd`) accessible via `/usr/bin/python3` (auto-probed or overridden via `--uhd-python` / `OPTNET_UHD_PYTHON`), plus a connected Ettus/NI USRP device.
- **For dataset uploads to GITA:** `rsync`, `ssh`, membership in the GITA `sofa` group, a personal SSH private key, a private `Host gita` alias in `~/.ssh/config`, and a **wired Ethernet** connection on campus.

---

## Quick Start

Follow these steps to clone the repository, install dependencies, and verify your environment for the first time:

```bash
# 1. Clone outside any cloud-synced LAFI folder
git clone git@github.com:cesara-montoya1/rof-qpsk-data-collector.git ~/Development/optnet_ml
cd ~/Development/optnet_ml

# 2. Install the reproducible Pixi environment
pixi install

# 3. Verify your installation by running the test suite
pixi run test
```

Once `pixi run test` finishes with all tests passing, your local environment is ready for offline demodulation, diagnostics, compression, and dataset uploads.

---

## Usage & Core Workflows

### 1. Lab Acquisition: Headless USRP TX + Raw I/Q RX

Run the headless continuous transmitter (with Root-Raised-Cosine pulse shaping) in **Terminal 1** and capture raw oversampled ADC I/Q bursts (`usrp_rx_raw`, zero inline RX DSP, `>= 327,680` symbols per burst) in **Terminal 2**. Every capture writes a SigMF-aligned `.meta.json` sidecar, appends to `captures.jsonl`, and passes live in-RAM QC:

```bash
# Optional: generate a deterministic SHAKE-256 CSPRNG TX bitstream for ML anti-memorization
# (also writes <output>.txmeta.json with SHA-256 and seed metadata)
pixi run python3 -m common.generate_tx \
    --mode csprng \
    --num-bits 2097152 \
    --seed 2026 \
    --output qpsk_src/data/tx_csprng.txt

# Terminal 1 — Headless USRP Transmitter (uses host /usr/bin/python3 with gnuradio + uhd; Hz units)
# Switch to 16qam_src/grc/16qam_tx_burst.py for 16-QAM; pass --file-tx for custom bit files
/usr/bin/python3 qpsk_src/grc/qpsk_tx_v2_burst.py \
    --freq 650e6 \
    --max-sample-rate 61.44e6 \
    --samp-rate-div 1 \
    --samp-sym 4 \
    --gain 50 \
    --file-tx qpsk_src/data/tx.txt \
    --args "serial=<TX_SERIAL>"

# Terminal 2 (Option A) — Zero-config ad-hoc raw RX capture (MHz units; no experiment.toml required)
pixi run capture-raw \
    -o ./rof_qpsk/dfb/quick_check/0km \
    --distance 0 \
    --osnr 30.0 \
    --freq 650 \
    --max-sample-rate 61.44 \
    --samp-sym 4 \
    --usrp-args "serial=<RX_SERIAL>" \
    --repeat 5

# Terminal 2 (Option B) — Full campaign mode (auto-creates <dist>km/ folders & syncs README.md)
pixi run init-campaign \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --technology rof_qpsk \
    --optical-source uspl \
    --operator <your_gita_user>

pixi run capture-raw \
    -c rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --distance 20 \
    --osnr 28.5 \
    --repeat 10 \
    --sync-readme
```

See [USRP Capture Hardware & Automatic Recovery](docs/usrp_capture_hardware.md) for changing sample rates/`samp_sym`/modulations/TX files (§3), QC exit codes (§4), dual-USRP bench safety (§5), and the host UHD/GNU Radio Python bridge (§6).

### 2. Verify a Single Capture (Raw I/Q or 1-sps Symbols)

Verify timing/carrier lock, delay, BER, and EVM right on the bench before running a full sweep:

```bash
# Raw oversampled I/Q capture (usrp_rx_raw -> runs RRC + AGC + Gardner + CMA + carrier sync offline)
/usr/bin/python3 tools/offline_dsp.py \
    --mod qpsk \
    --input path/to/raw_capture.complex64 \
    --samp-rate 61.44e6 \
    --samp-sym 4

# 1-sps symbol capture (usrp_rx_gui / usrp_rx_headless, or -o output from tools/offline_dsp.py)
pixi run check-signal path/to/symbols_1sps.complex64

# 16-QAM 1-sps symbol capture (headless mode with warm-up skip and best-window EVM)
pixi run check-signal-16qam path/to/symbols_1sps.complex64 \
    --skip-initial-symbols 1000 \
    --best-window-symbols 5000 \
    --no-show \
    -o /tmp/check_16qam.png
```

### 3. Validate, Archive, and Upload a Dataset to GITA

Campaign captures are automatically organized into `<technology>/<optical_source>/<experiment>/<distance>km/`. At the end of a session, archive and upload using your personal SSH key. By default, uploads transfer verified **`.npz` + `.manifest.json`** archives (plus campaign metadata/CSVs/README) and exclude loose `.complex64` and per-capture `.meta.json` files (`--include-raw` is opt-in):

> **Capture Mode Flag:** Pass **`--capture-mode usrp_rx_raw`** whenever archiving raw I/Q (`capture-raw`) datasets so archives are named `usrp_rx_raw_*.npz` and tagged `signal_domain: "raw_iq"` (omitting `--capture-mode` defaults to `usrp_rx_gui` for legacy 1-sps GRC captures).

```bash
# Validate distance folder layout
pixi run validate-dataset -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24

# Dry-run: archive raw I/Q locally and preview the exact rsync target without transferring to GITA
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    -i ~/.ssh/id_ed25519_gita \
    --dry-run

# Archive in O(1) RAM to ZIP64 .npz + .manifest.json and upload verified archives to GITA
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    -i ~/.ssh/id_ed25519_gita

# Opt-in: also include loose .complex64 and per-capture .meta.json files
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    -i ~/.ssh/id_ed25519_gita \
    --include-raw

# On a shared lab PC, pass your GITA username explicitly for attribution
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    --ssh-user <your_gita_user> \
    -i ~/.ssh/<your_key>
```

> **Campus Network Note:** `VisitanteUdeA` and `SoyUdeA` Wi-Fi networks block GITA's SSH port. The uploader automatically detects them and aborts early; switch to wired **Ethernet** before uploading.

### 4. Batch Demodulation and Plotting

```bash
# Demodulate a QPSK dataset (writes results_<experiment>.csv with incremental backfill)
pixi run demodulate-qpsk -d /export2/camontoya/sofa_datasets/rof_qpsk/uspl/<experiment>

# Demodulate a 16-QAM dataset
pixi run demodulate-16qam -d /export2/camontoya/sofa_datasets/rof_16qam/dfb/<experiment>

# Generate BER and EVM curves vs. SNR/OSNR
pixi run plot-results -d /export2/camontoya/sofa_datasets/rof_qpsk/uspl/<experiment>

# Run QPSK demodulation on GITA via SLURM
srun --partition=full-gpu ./run_qpsk_demodulation.sh \
    /export2/camontoya/sofa_datasets/rof_qpsk/uspl/<experiment>
```

### Pixi Task Summary

| Task | Command | Purpose |
| :--- | :--- | :--- |
| `init-campaign` | `pixi run init-campaign -d <dir>` | Scaffold a validated `experiment.toml` campaign configuration. |
| `tx-raw` | `pixi run tx-raw --mod qpsk --args "serial=<TX>"` | Pre-buffered zero-underrun RAM USRP transmitter (`--differential` optional). |
| `capture-raw` | `pixi run capture-raw -o <dir> --distance <km> --osnr <dB>` | Acquire raw `complex64` USRP bursts (`-o` ad-hoc or `-c` campaign) with in-RAM QC and scoped USB recovery. |
| `offline-dsp` | `pixi run offline-dsp --mod qpsk -i <file.complex64>` | Run offline GNU Radio DSP (RRC, Gardner, CMA, carrier recovery) on raw I/Q captures. |
| `sync-readme` | `pixi run sync-readme -d <dir>` | Populate the auto-generated dataset inventory and QC anomaly block in a campaign `README.md`. |
| `check-signal` | `pixi run check-signal <file.complex64>` | Quick QPSK constellation, BER, and EVM check. |
| `check-signal-16qam` | `pixi run check-signal-16qam <file.complex64>` | Quick 16-QAM constellation, BER, and EVM check. |
| `diagnostics-qpsk` | `pixi run diagnostics-qpsk --rx <file.complex64>` | Generate QPSK channel diagnostics (polar EVM, error PSD, density, burst profile, BER vs EVM). |
| `diagnostics-16qam` | `pixi run diagnostics-16qam --rx <file.complex64>` | Generate 16-QAM channel diagnostics (polar EVM, error PSD, density, burst profile, BER vs EVM). |
| `validate-dataset` | `pixi run validate-dataset -d <dir>` | Verify distance subfolder structure (`0km`, `2km`, `20km`, ...). |
| `compress-dataset` | `pixi run compress-dataset -d <dir>` | Stream `.complex64` files in O(1) RAM into ZIP64 `ZIP_STORED` `.npz` archives + external `.manifest.json` sidecars. |
| `compress-and-upload` | `pixi run compress-and-upload -d <dir> -i <key>` | Archive `.complex64` captures into `.npz` + `.manifest.json` and upload verified archives to GITA (archive-only by default; `--include-raw` opt-in). |
| `upload-dataset` | `pixi run upload-dataset -d <dir> -i <key>` | Upload verified `.npz` + `.manifest.json` archives (plus campaign metadata/CSVs/README) to GITA with pre-flight coverage check (`--include-raw` opt-in). |
| `demodulate-qpsk` | `pixi run demodulate-qpsk -d <dir>` | Run full QPSK demodulation pipeline and write CSV metrics (guards against `usrp_rx_raw`). |
| `demodulate-16qam` | `pixi run demodulate-16qam -d <dir>` | Run full 16-QAM demodulation pipeline and write CSV metrics (guards against `usrp_rx_raw`). |
| `plot-results` | `pixi run plot-results -d <dir>` | Generate QPSK BER/EVM curves with dispersion shading (alias of `plot-results-qpsk`). |
| `plot-results-qpsk` | `pixi run plot-results-qpsk -d <dir>` | Generate QPSK BER/EVM curves (pass `--include-diagnostics` for BER vs EVM). |
| `plot-results-16qam` | `pixi run plot-results-16qam -d <dir>` | Generate 16-QAM BER/EVM curves (pass `--include-diagnostics` for BER vs EVM). |
| `test` | `pixi run test` | Execute the full Pytest unit and integration test suite. |

---

## Repository Architecture

```text
optnet_ml/
├── README.md                  # Project overview and quick start
├── pixi.toml                  # Reproducible dependencies and CLI tasks
├── run_qpsk_demodulation.sh   # Local and SLURM wrapper for GITA execution
├── common/                    # Modulation-agnostic shared package
│   ├── cli.py                 # Unified dataset CLI (validate, compress, upload)
│   ├── compressor.py          # Streaming O(1)-RAM ZIP64 ZIP_STORED NPZ + .manifest.json builder
│   ├── uploader.py            # GITA rsync/SSH uploader, coverage guard, Wi-Fi guard & flock log
│   ├── validation.py          # Distance folder validation and numeric sorting
│   ├── metadata.py            # Regex metadata parser for signal filenames (OSNR/OTNR, SNR, etc.)
│   ├── storage.py             # Atomic CSV persistence with .bak rotation
│   ├── evm.py                 # RMS, dB, peak, and best-window EVM calculations
│   ├── runner.py              # GRC/UHD subprocess runner with scoped USRP USB ioctl reset
│   ├── generate_tx.py         # Maximal-length PRBS LFSR & deterministic SHAKE-256 CSPRNG generator
│   └── acquisition/           # Raw USRP acquisition, QC, naming & campaign management
│       ├── campaign.py        # Optional experiment.toml schema, snapshot, captures.jsonl & README sync
│       ├── naming.py          # Collision-free _repNNN capture naming without parameter mutation
│       ├── qc.py              # In-RAM burst QC metrics (RMS dBFS, clipping, DC offset, SHA-256)
│       ├── uhd_worker.py      # Subprocess-isolated dual-backend (uhd / gr_uhd) raw I/Q worker
│       └── cli.py             # Unified acquisition CLI (init-campaign, capture-raw, sync-readme)
├── qpsk_src/                  # QPSK demodulator, pipeline, plots, diagnostics & GRC flowgraphs
├── 16qam_src/                 # 16-QAM demodulator, pipeline, plots, diagnostics & GRC flowgraphs
├── tools/                     # Standalone offline DSP utilities (tools/offline_dsp.py for raw I/Q)
├── tests/                     # Automated unit and GNU Radio integration tests
└── docs/                      # Detailed workflow, hardware, metrics, and diagnostics guides
```

---

## Running Tests

Run the full test suite from the repository root:

```bash
pixi run test
```

The suite validates constellation geometry, modulation/demodulation round-trips, EVM math, atomic CSV backfill, raw USRP acquisition naming/QC/campaign workflows, streaming ZIP64 NPZ + manifest archival, GITA uploader archive-coverage and Wi-Fi/identity checks, scoped USRP USB recovery, and end-to-end GNU Radio 16-QAM simulation (when GNU Radio is installed on the host).

---

## Documentation

- **[USRP Capture Hardware & Automatic Recovery](docs/usrp_capture_hardware.md)** — Lab runbook for zero-config ad-hoc (`capture-raw -o`) and campaign (`init-campaign` / `capture-raw -c` / `sync-readme`) acquisition, live QC alerts, typed exit codes, dual-USRP bench safety, host UHD/GNU Radio Python bridge, and ML-safe CSPRNG TX generation.
- **[Dataset Naming, Compression, and GITA Upload Workflow](docs/gita_datasets_workflow.md)** — Private SSH setup, `sofa` group permissions, streaming ZIP64 `.npz` + `.manifest.json` format, archive-only upload defaults (`--include-raw` opt-in), pre-flight coverage guard, raw-mode demodulation guard, `flock`-protected `upload_log.jsonl`, and `rclone-bisync` maintenance.
- **[Experiment README & Experimental Design Template](docs/experiment_readme_template.md)** — Standard per-campaign README format with Mermaid optical/RF bench schematic, operationalized variables, bias control, replication, uncertainty reporting, and `sync-readme` auto-inventory markers.
- **[Advanced Channel Diagnostics Guide](docs/channel_diagnostics.md)** — Physical interpretation of BER vs. theoretical AWGN EVM, polar amplitude/phase EVM decomposition, error PSD, 2D constellation density, and error burst profiles.
- **[CSV Metrics & Backfill Reference](docs/csv_metrics_reference.md)** — Exact schema, units, and incremental backfill semantics for `results_*.csv`.
- **Package-specific guides:** [`qpsk_src/README.md`](qpsk_src/README.md) · [`16qam_src/README.md`](16qam_src/README.md)

---

## Contributing

1. Create a topic branch from `main` using `feature/<name>`, `fix/<name>`, or `refactor/<name>`.
2. Keep modulation-agnostic logic inside `common/` and modulation-specific DSP inside `qpsk_src/` or `16qam_src/`.
3. Never commit private hostnames, IP addresses, SSH ports, private keys, or raw dataset binaries (`.complex64`, `.npz`).
4. Ensure `pixi run test` passes cleanly before opening a pull request.

---

## Credits & License

Developed by the **LAFI / SOFA Research Group** at Universidad de Antioquia.  
Licensed under the **MIT License** — see [`qpsk_src/LICENSE`](qpsk_src/LICENSE) and [`16qam_src/LICENSE`](16qam_src/LICENSE).
