# 16-QAM Signal Processing & RoF Automation Package (`16qam_src`)

Part of **[OptNET ML](../README.md)** · Maintained by the **LAFI / SOFA Research Group**

This package provides GNU Radio Companion (GRC) 3.10 flowgraphs, high-throughput burst capture orchestration, offline FFT-synchronized 16-QAM demodulation, and physical-layer diagnostics for Radio-over-Fiber (RoF) experiments using dual NI USRP-2904 radios (separate TX and RX). Modulation-agnostic utilities live in [`common/`](../common/) and are re-exported here for backward compatibility.

---

## Architecture Overview

### 1. GNU Radio Flowgraphs (`16qam_src/grc/`)
- [`16qam_tx.grc`](grc/16qam_tx.grc) / [`16qam_tx.py`](grc/16qam_tx.py): Interactive Qt GUI transmitter (`15 MS/s` streaming rate, `sps=16`, live spectrum sink).
- [`16qam_tx_burst.grc`](grc/16qam_tx_burst.grc) / [`16qam_tx_burst.py`](grc/16qam_tx_burst.py): Headless high-rate continuous burst transmitter (`61.44 MS/s` 1-channel rate, `sps=4`, `--gain` CLI parameter).
- [`16qam_rx.grc`](grc/16qam_rx.grc) / [`16qam_rx.py`](grc/16qam_rx.py): Interactive Qt GUI receiver (`15 MS/s`) with Gardner symbol sync, 15-tap CMA linear equalizer, decision-directed carrier/phase recovery, and SNR probe.
- [`16qam_rx_burst_test.grc`](grc/16qam_rx_burst_test.grc) / [`16qam_rx_burst_test.py`](grc/16qam_rx_burst_test.py): Live Qt GUI alignment/diagnostics viewer at `61.44 MS/s` (`sps=4`, file sink bypassed).
- [`16qam_rx_burst.grc`](grc/16qam_rx_burst.grc) / [`16qam_rx_burst.py`](grc/16qam_rx_burst.py): Headless burst capture (`61.44 MS/s`, `sps=4`, auto-terminates after skipping `n_skip` warm-up symbols and saving `n_save` symbols).
- [`16qam_rx_burst_raw.grc`](grc/16qam_rx_burst_raw.grc) / [`16qam_rx_burst_raw.py`](grc/16qam_rx_burst_raw.py): Legacy GRC raw IQ burst capture flowgraph (`--capture-mode usrp_rx_raw`). For new raw I/Q acquisitions with live in-RAM QC, SigMF-aligned `.meta.json` telemetry, and dual-USRP-safe recovery, prefer **`pixi run capture-raw`** (see [`docs/usrp_capture_hardware.md`](../docs/usrp_capture_hardware.md)).

### 2. NI USRP-2904 Data Rates (16-QAM = 4 bits/symbol)
- **Continuous Streaming (`15 MS/s` max base rate):**
  - `sps = 16` → `0.9375 MSym/s` → **`3.75 Mbps`**
  - `sps = 4` → `3.75 MSym/s` → **`15.0 Mbps`**
  - `sps = 1` → `15.0 MSym/s` → **`60.0 Mbps`** (unfiltered Nyquist limit)
- **Single-Channel Headless Burst (`61.44 MS/s` peak 1-CH rate):**
  - `sps = 4` → `15.36 MSym/s` → **`61.44 Mbps`** raw bit rate

### 3. Offline Python DSP & Diagnostics (`16qam_src/`)
- `demodulator.py`: Gray-coded unit-average-power 16-QAM (`1/sqrt(10)` grid, thresholds at `0` and `±2/sqrt(10)`), FFT complex cross-correlation delay sync, scale-normalized 4-rotation BER search, and RMS/peak/best-window EVM.
- `pipeline.py`: Batch dataset processing into structured CSV telemetry; tiles reference bitstreams cleanly by multiples of 4 when `len(tx_bits) % 4 != 0`.
- `diagnostics.py`: Theoretical Gray 16-QAM AWGN BER vs. EVM bound, 2D density heatmaps, polar EVM breakdown, error PSD, and temporal burst profiles.

---

## CLI Usage

> **Raw I/Q Acquisitions (`usrp_rx_raw`):** For oversampled raw I/Q burst captures with live in-RAM QC, SigMF-aligned `.meta.json` sidecars, `captures.jsonl` logging, and dual-USRP-safe recovery, use **`pixi run capture-raw`** (`--technology rof_16qam`) instead of `16qam_src.src.main` — see [`docs/usrp_capture_hardware.md`](../docs/usrp_capture_hardware.md).

```bash
# Generate an ML-safe deterministic SHAKE-256 CSPRNG TX bitstream (multiple of 4 bits)
pixi run python3 -m common.generate_tx \
    --mode csprng --num-bits 2097152 --seed 2026 \
    --output 16qam_src/data/tx_csprng_2026.txt

# Offline 16-QAM demodulation + EVM analysis on a 1-sps dataset directory
# (guards against usrp_rx_raw datasets that require offline DSP symbol recovery first)
pixi run demodulate-16qam \
    --dataset-dir /export2/camontoya/sofa_datasets/rof_16qam/dfb/<experiment> \
    --skip-initial-symbols 1000 \
    --best-window-symbols 5000

# Quick check on a single 1-sps .complex64 capture
pixi run check-signal-16qam path/to/capture.complex64 \
    --skip-initial-symbols 1000 \
    --best-window-symbols 5000 \
    --no-show

# Diagnostics and plotting
pixi run python3 -m 16qam_src.cli diagnostics --csv-path ./results_16qam.csv --rx path/to/capture.complex64
pixi run python3 -m 16qam_src.cli plot --csv-path ./results_16qam.csv --output-dir ./plots_16qam

# Automated headless GRC burst capture (float distance/power, scoped USRP USB recovery)
python3 -m 16qam_src.src.main \
    --osnr 28.0 --distance 25.0 --power 0.0 --freq 650 \
    --samp-sym 4 --max-sample-rate 61.44 --gain 40.0 \
    --usrp-args "serial=<RX_SERIAL>" \
    --grc-script 16qam_src/grc/16qam_rx_burst.py \
    --repeat 10 --cooldown 2.0 --retries 3 \
    --move ./rof_16qam/dfb/my_experiment/25km

# Archive (raw mode) into ZIP64 .npz + .manifest.json and upload verified archives to GITA
# (excludes loose .complex64/.meta.json by default; pass --include-raw to include them)
pixi run compress-and-upload \
    -d ./rof_16qam/dfb/my_experiment \
    --capture-mode usrp_rx_raw \
    -i ~/.ssh/id_ed25519_gita
```

---

## Capture Filename Convention

`rof_{Power}dBm_{Dist}km_osnr{OSNR}dB_{Freq}mhz_{Mbps}mbps_snr{MeasuredSNR}dB.complex64`

Fractional values use `p`-notation (e.g., `2p5km`, `-1p5dBm`). When a capture produces an identical filename to an existing file in the destination folder, `file_manager.py` (via `common.acquisition.naming.build_legacy_filepath`) appends deterministic `_rep002`, `_rep003`, ... (`_repNNN`) suffixes **without mutating the measured SNR value**.

---

## Capture Parameters (`16qam_src.src.main`)

| Parameter | Type / Default | Description |
| :--- | :--- | :--- |
| `--freq` | `float` (**Required**) | RF carrier frequency in MHz (e.g., `650`, `900`, `1200`). |
| `--osnr` | `float` (**Required**) | Nominal OSNR setpoint in dB. |
| `--distance` | `float` (**Required**) | Optical fiber length in km (supports fractional values, e.g., `2.5`). |
| `--power` | `float` (**Required**) | Optical launch power in dBm (supports negative/fractional values, e.g., `-1.5`). |
| `--samples` | `int` (`30`) | Number of SNR heartbeat samples averaged per capture. |
| `--repeat` | `int` (`1`) | Number of consecutive captures per run. |
| `--cooldown` | `float` (`2.0`) | Pause in seconds between captures and retries. |
| `--retries` | `int` (`3`) | Maximum recovery retries with software USB reset on USRP device errors. |
| `--usrp-args` | `str` (`""`) | Additional UHD device arguments (e.g., `"serial=..."`; used for scoped USB reset). |
| `--grc-script` | `str` (`""`) | Optional path to a custom compiled GRC RX Python script (e.g., `16qam_src/grc/16qam_rx_burst.py`; default: auto-locates `16qam_src/grc/16qam_rx.py`). |
| `--max-sample-rate` | `float` (`15.0`) | Maximum USRP base sample rate in MHz (set `61.44` for 1-CH headless bursts). |
| `--samp-rate-div` | `int` (`1`) | Decimation divisor applied to `--max-sample-rate`. |
| `--samp-sym` | `int` (`16`) | Samples per symbol (set `4` for 61.44 MS/s headless bursts). |
| `--gain` | `float` (`None`) | Optional RX gain in dB (forwarded to the GRC script when provided). |
| `--file-rx` | `str` (`./data/16qam.complex64`) | Temporary RX capture output path before moving. |
| `--zmq-addr` | `str` (`tcp://0.0.0.0:18305`) | ZMQ endpoint for SNR heartbeat messages. |
| `--move` | `str` (`""`) | Destination folder for renamed captures. |

For raw I/Q acquisition (`pixi run capture-raw`), see [`docs/usrp_capture_hardware.md`](../docs/usrp_capture_hardware.md). For dataset naming standards, streaming ZIP64 archival, SSH setup, and GITA upload troubleshooting, see [`docs/gita_datasets_workflow.md`](../docs/gita_datasets_workflow.md).
