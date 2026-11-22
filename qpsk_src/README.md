# QPSK Signal Processing & RoF Automation Package (`qpsk_src`)

Part of **[OptNET ML](../README.md)** · Maintained by the **LAFI / SOFA Research Group**

This package provides QPSK-specific GNU Radio Companion (GRC) flowgraphs, live USRP capture orchestration, offline FFT-synchronized demodulation, BER/EVM plotting, and channel diagnostics. Modulation-agnostic utilities (`acquisition`, `compressor`, `uploader`, `validation`, `metadata`, `storage`, `evm`, `runner`, `generate_tx`) live in [`common/`](../common/) and are re-exported here for backward compatibility.

---

## Package Layout

```text
qpsk_src/
├── cli.py              # QPSK CLI entrypoint (run, plot, diagnostics, constellation, compress, validate)
├── demodulator.py      # Gray QPSK constellation, FFT delay sync, 4-rotation BER search
├── pipeline.py         # Batch .npz/.complex64 demodulation with incremental CSV backfill
├── plotter.py          # BER/EVM vs. SNR/OSNR curves and constellation plots
├── diagnostics.py      # Polar EVM, error PSD, 2D density, burst profile, AWGN bound
├── data/tx.txt         # Reference PRBS transmission bitstream
├── grc/                # GNU Radio Companion flowgraphs (.grc) and compiled .py scripts
├── src/                # Live USRP capture orchestrator (main.py, file_manager.py)
└── tools/              # Standalone single-file analyzer (ber_count_qpsk.py)
```

---

## Quick Usage

> **Raw I/Q Acquisitions (`usrp_rx_raw`):** For oversampled raw I/Q burst captures with live in-RAM QC, SigMF-aligned `.meta.json` telemetry, `captures.jsonl` logging, and dual-USRP-safe recovery, use **`pixi run capture-raw`** instead of `qpsk_src.src.main` — see [`docs/usrp_capture_hardware.md`](../docs/usrp_capture_hardware.md).

```bash
# Generate a PRBS17 transmission reference bitstream
pixi run python3 -m common.generate_tx --mode prbs --order 17 --output qpsk_src/data/tx.txt

# Or generate an ML-safe deterministic SHAKE-256 CSPRNG bitstream (anti-memorization)
pixi run python3 -m common.generate_tx \
    --mode csprng --num-bits 2097152 --seed 2026 \
    --output qpsk_src/data/tx_csprng_2026.txt

# Automated GRC capture (10 repetitions, float distance/power, scoped USRP USB recovery)
python3 -m qpsk_src.src.main \
    --osnr 32.5 --distance 20.0 --power 0.0 --freq 650 \
    --max-sample-rate 15.0 --gain 40.0 \
    --usrp-args "serial=<RX_SERIAL>" \
    --repeat 10 --cooldown 2.0 --retries 3 \
    --move ./rof_qpsk/dfb/my_experiment/20km

# Quick single-file constellation + BER/EVM check (1-sps recovered symbols)
pixi run check-signal path/to/capture.complex64

# Batch demodulation and plotting (refuses usrp_rx_raw without offline DSP first)
pixi run demodulate-qpsk -d /export2/camontoya/sofa_datasets/rof_qpsk/uspl/<experiment>
pixi run plot-results -d /export2/camontoya/sofa_datasets/rof_qpsk/uspl/<experiment>

# Standalone exploratory report on a single capture
python3 qpsk_src/tools/ber_count_qpsk.py \
    --tx qpsk_src/data/tx.txt \
    --rx path/to/capture.complex64 \
    --skip-initial-symbols 500 \
    --best-window-symbols 5000 \
    --output /tmp/qpsk_report.png
```

---

## Capture Filename Convention

`rof_{Power}dBm_{Dist}km_osnr{OSNR}dB_{Freq}mhz_{Mbps}mbps_snr{MeasuredSNR}dB.complex64`

Fractional values use `p`-notation (e.g., `2p5km`, `-1p5dBm`). If a capture produces an identical filename to an existing file in the same directory, `file_manager.py` (via `common.acquisition.naming.build_legacy_filepath`) appends deterministic `_rep002`, `_rep003`, ... (`_repNNN`) suffixes **without mutating the measured SNR value**, ensuring both collision safety and physical measurement integrity.

---

## Capture Parameters (`qpsk_src.src.main`)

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
| `--grc-script` | `str` (`""`) | Optional path to a custom compiled GRC RX Python script (default: auto-locates `qpsk_src/grc/qpsk_rx.py`). |
| `--max-sample-rate` | `float` (`15.0`) | Maximum USRP base sample rate in MHz. |
| `--samp-rate-div` | `int` (`1`) | Decimation divisor applied to `--max-sample-rate`. |
| `--samp-sym` | `int` (`16`) | Samples per symbol (SPS). |
| `--gain` | `float` (`None`) | Optional RX gain in dB (forwarded to the GRC script when provided). |
| `--file-rx` | `str` (`./data/qpsk.complex64`) | Temporary RX capture output path before moving. |
| `--zmq-addr` | `str` (`tcp://0.0.0.0:18305`) | ZMQ endpoint for SNR heartbeat messages. |
| `--move` | `str` (`""`) | Destination folder for renamed captures. |

For raw I/Q acquisition (`pixi run capture-raw`), see [`docs/usrp_capture_hardware.md`](../docs/usrp_capture_hardware.md). For streaming ZIP64 archival, self-contained NPZ naming, and GITA uploads, see [`docs/gita_datasets_workflow.md`](../docs/gita_datasets_workflow.md).
