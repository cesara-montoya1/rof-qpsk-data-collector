# USRP Capture Hardware & Automatic Recovery Runbook

Practical laboratory runbook for headless USRP transmission (TX) and raw I/Q burst acquisition (`usrp_rx_raw`), parameter versatility (rates, `samp_sym`, modulation, TX bit files), bench verification, live quality control (QC), dual-USRP bench safety, host UHD/GNU Radio bridging, and legacy GRC sweeps in **OptNET ML**.

The shared acquisition stack lives in [`common/acquisition/`](../common/acquisition/) (`cli.py`, `uhd_worker.py`, `qc.py`, `naming.py`, `campaign.py`) on top of [`common/runner.py`](../common/runner.py).

## Table of Contents

- [0. Bench Pre-Flight and Launching the Headless USRP Transmitter](#0-bench-pre-flight-and-launching-the-headless-usrp-transmitter)
- [1. Option A — Zero-Config Ad-Hoc Raw Capture (`pixi run capture-raw -o ...`)](#1-option-a--zero-config-ad-hoc-raw-capture-pixi-run-capture-raw--o-)
- [2. Option B — Full Campaign Workflow (`init-campaign` → `capture-raw -c` → `sync-readme`)](#2-option-b--full-campaign-workflow-init-campaign--capture-raw--c--sync-readme)
- [3. Parameter Versatility and Common Lab Adjustments](#3-parameter-versatility-and-common-lab-adjustments)
  - [3.1 Changing Sample Rate or Samples per Symbol (`samp_sym`)](#31-changing-sample-rate-or-samples-per-symbol-samp_sym)
  - [3.2 Switching Modulation Format (`QPSK` vs. `16-QAM`)](#32-switching-modulation-format-qpsk-vs-16-qam)
  - [3.3 Changing the Transmitted Bit File (`tx.txt`, CSPRNG, or Custom File)](#33-changing-the-transmitted-bit-file-txtxt-csprng-or-custom-file)
  - [3.4 Bench Verification of Raw I/Q Captures](#34-bench-verification-of-raw-iq-captures)
  - [3.5 Post-Capture Organization and One-Command GITA Upload](#35-post-capture-organization-and-one-command-gita-upload)
- [4. Interpreting Live QC Alerts and Typed Exit Codes](#4-interpreting-live-qc-alerts-and-typed-exit-codes)
- [5. Dual-USRP Bench Safety (Protecting an Active TX USRP)](#5-dual-usrp-bench-safety-protecting-an-active-tx-usrp)
- [6. Host UHD / GNU Radio Python Bridge and Dual Backend](#6-host-uhd--gnu-radio-python-bridge-and-dual-backend)
- [7. Generating ML-Safe CSPRNG TX Bitstreams (Anti-Memorization)](#7-generating-ml-safe-csprng-tx-bitstreams-anti-memorization)
- [8. Legacy GRC Receiver Orchestrators (`usrp_rx_gui` / `usrp_rx_headless`)](#8-legacy-grc-receiver-orchestrators-usrp_rx_gui--usrp_rx_headless)

---

## 0. Bench Pre-Flight and Launching the Headless USRP Transmitter

In headless raw acquisition (`usrp_rx_raw`), the **transmitter (TX)** applies Root-Raised-Cosine (RRC, roll-off $\beta = 0.35$, `11 * samp_sym + 1` taps) pulse shaping continuously while the **receiver (RX)** records oversampled baseband `complex64` samples straight from the USRP ADC with **zero inline DSP** (saving `327,680` symbols = `655,360` raw QPSK bits / `1,310,720` raw 16-QAM bits per burst by default, well above 100k reconstructible bits). TX and RX USRPs run with independent clocks (`--clock-sync independent`).

### Step 1: Identify TX and RX USRP Serials & USB Ports

```bash
# List connected Ettus / NI USRP serial numbers
uhd_find_devices

# List Linux sysfs USB ports alongside serials (useful if both TX and RX share one PC)
for f in /sys/bus/usb/devices/*/idVendor; do
    v=$(cat "$f" 2>/dev/null)
    if [ "$v" = "2500" ] || [ "$v" = "3923" ]; then
        d=$(dirname "$f")
        echo "port=$(basename "$d") vendor=$v serial=$(cat "$d/serial" 2>/dev/null || echo '<none>')"
    fi
done
```

### Step 2: Launch the Continuous Headless Transmitter (Terminal 1)

Use the host Python interpreter (`/usr/bin/python3`, where `gnuradio` and `uhd` are installed) and leave this terminal running throughout your sweep (`Press Enter to quit` stops transmission cleanly):

```bash
# QPSK headless burst transmitter (61.44 MS/s, sps=4 -> 15.36 MSym/s = 30.72 Mbps)
/usr/bin/python3 qpsk_src/grc/qpsk_tx_v2_burst.py \
    --freq 650e6 \
    --max-sample-rate 61.44e6 \
    --samp-rate-div 1 \
    --samp-sym 4 \
    --gain 50 \
    --file-tx qpsk_src/data/tx.txt \
    --args "serial=<TX_SERIAL>"

# 16-QAM headless burst transmitter (61.44 MS/s, sps=4 -> 15.36 MSym/s = 61.44 Mbps)
/usr/bin/python3 16qam_src/grc/16qam_tx_burst.py \
    --freq 650e6 \
    --max-sample-rate 61.44e6 \
    --samp-rate-div 1 \
    --samp-sym 4 \
    --gain 50 \
    --file-tx 16qam_src/data/tx.txt \
    --args "serial=<TX_SERIAL>"
```

> **Unit Note (TX vs. RX CLI):** Compiled GNU Radio TX scripts (`qpsk_tx_v2_burst.py`, `16qam_tx_burst.py`) take `--freq` and `--max-sample-rate` in **Hz** (e.g., `650e6`, `61.44e6`), whereas `pixi run capture-raw` and `experiment.toml` take `--freq` and `--max-sample-rate` in **MHz** (e.g., `650`, `61.44`).

Then open **Terminal 2** to capture raw RX bursts using either **Option A** (ad-hoc, Section 1) or **Option B** (campaign mode, Section 2).

---

## 1. Option A — Zero-Config Ad-Hoc Raw Capture (`pixi run capture-raw -o ...`)

Use ad-hoc mode for quick bench checks, alignment tests, or one-off sweeps when you do **not** want to create an `experiment.toml` file. Even without a campaign file, `capture-raw` still enforces:

- Collision-free filenames (`rof_{power}dBm_{dist}km_{osnr|otnr}{val}dB_{freq}mhz_{mbps}mbps_rep{NNN}_{UTC}.complex64`) without mutating physical parameters.
- Per-capture SigMF-aligned telemetry sidecars (`<capture>.meta.json`) containing coerced RF settings, LO lock, overflow counts, QC metrics, TX SHA-256, and Git commit hash.
- Append-only JSONL capture logs (`<output_dir>/captures.jsonl`) with `fsync`.
- Live in-RAM QC and scoped USB recovery.

```bash
# Quick 5-burst raw I/Q capture at 0 km B2B, 30.0 dB OSNR, 650 MHz (no experiment.toml needed)
pixi run capture-raw \
    -o ./rof_qpsk/dfb/quick_check/0km \
    --distance 0 \
    --osnr 30.0 \
    --power 0.0 \
    --technology rof_qpsk \
    --freq 650 \
    --max-sample-rate 61.44 \
    --samp-sym 4 \
    --gain 40.0 \
    --usrp-args "serial=3187ABC" \
    --repeat 5

# USPL 16-QAM ad-hoc capture using OTNR label and fractional distance (2.5 km)
pixi run capture-raw \
    -o ./rof_16qam/uspl/bench_test/2p5km \
    --distance 2.5 \
    --optical-noise 24.5 \
    --optical-noise-metric otnr \
    --technology rof_16qam \
    --freq 650 \
    --max-sample-rate 61.44 \
    --samp-sym 4 \
    --gain 38.0 \
    --usrp-args "serial=3187ABC" \
    --rx-usb-port 1-4.2 \
    --repeat 5
```

> **Defaults when no `experiment.toml` is present:** `--power 0.0`, `--optical-noise-metric osnr`, `--technology rof_qpsk`, `--freq 650.0` MHz, `--max-sample-rate 61.44` MHz, `--samp-rate-div 1`, `--samp-sym 4`, `--gain 40.0` dB, `--antenna TX/RX`, `--clock-sync independent`, `--n-skip-symbols 655360`, `--n-save-symbols 327680`, `--repeat 1`, `--retries 3`, `--cooldown 1.0` s, `--reset-cooldown 5.0` s.

---

## 2. Option B — Full Campaign Workflow (`init-campaign` → `capture-raw -c` → `sync-readme`)

For multi-distance or multi-OSNR/OTNR campaigns, initialize an optional `experiment.toml` once at the campaign root. This eliminates repetitive CLI flags during sweeps, pins your RX USRP serial/USB port once for the entire session, writes a provenance snapshot (`.campaign_snapshot.json` with SHA-256 digests of `experiment.toml`, TX bitstream, and Git HEAD), routes captures automatically into `<campaign_dir>/<distance>km/` (e.g., `0km`, `2p5km`, `20km`), and populates the campaign `README.md` automatically.

### Step 1: Initialize `experiment.toml`

```bash
pixi run init-campaign \
    -d rof_16qam/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --technology rof_16qam \
    --optical-source uspl \
    --operator <your_gita_user> \
    --objective "Evaluate 16-QAM raw I/Q equalization over 0-20 km SSMF without RF LNA"
```

*(`--optical-noise-metric` defaults automatically to `otnr` when `--optical-source uspl` and `osnr` when `--optical-source dfb`; `--capture-mode` defaults to `usrp_rx_raw`. Pass `--tx-ref <path>` to record a custom TX bitstream, or `--overwrite` to replace an existing `experiment.toml`.)*

### Step 2: Review / Fill Bench Settings in `experiment.toml`

Edit `rof_16qam/uspl/nlna_step0p5db_370ma_650mhz_ch24/experiment.toml` to record your fixed bench settings—especially `[rf_usrp]` (`rx_usrp_serial`, `rx_usb_port`, `rx_gain_db`, `center_freq_mhz`, `max_sample_rate_mhz`, `samp_sym`) and optional `[optical_bench]` metadata. You can also set `power_dbm = 0.0` under `[notes]` to avoid passing `--power` on every command. Any CLI flag passed to `capture-raw` overrides `experiment.toml` for that run (`CLI > experiment.toml > fallback`).

### Step 3: Run Sweep Captures with `-c`

```bash
# Distance folder (20km/) is created automatically under the campaign root
pixi run capture-raw \
    -c rof_16qam/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --distance 20 \
    --osnr 28.5 \
    --repeat 10

# Next OTNR setpoint (pass --sync-readme to refresh README.md right after the sweep)
pixi run capture-raw \
    -c rof_16qam/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --distance 20 \
    --osnr 28.0 \
    --repeat 10 \
    --sync-readme
```

### Step 4: Sync Campaign `README.md` Inventory & Anomalies

Run at any time (works both with `experiment.toml` and on ad-hoc folders containing `captures.jsonl` or `*.manifest.json`):

```bash
pixi run sync-readme -d rof_16qam/uspl/nlna_step0p5db_370ma_650mhz_ch24
```

This atomically updates the demarcated `<!-- OPTNET:AUTO-INVENTORY:START -->` … `<!-- OPTNET:AUTO-INVENTORY:END -->` block in `<campaign_dir>/README.md` (or `--readme <path>`) with per-distance capture counts, OSNR/OTNR ranges, overflow totals, clipping alerts, LO-unlocked counts, median RMS dBFS, and an anomaly list—while leaving all manual prose outside the markers untouched.

---

## 3. Parameter Versatility and Common Lab Adjustments

All RF, symbol-rate, modulation, and TX reference parameters can be adjusted from the CLI or `experiment.toml` without modifying source code (`CLI > experiment.toml > fallback`).

### 3.1 Changing Sample Rate or Samples per Symbol (`samp_sym`)

The effective USRP baseband sample rate and symbol rate are:

$$f_s = \frac{\text{max\_sample\_rate}}{\text{samp\_rate\_div}}, \qquad R_s = \frac{f_s}{\text{samp\_sym}}, \qquad R_b = R_s \cdot \log_2(M)$$

- **Automatic burst length scaling:** Because `--n-save-symbols` (default `327680`) and `--n-skip-symbols` (default `655360`) are specified in **symbols**, changing `--samp-sym` (e.g., `4` → `8` or `16`) automatically adjusts `n_save_samples = n_save_symbols * samp_sym` so you always capture the same symbol/bit budget (`>645k` usable QPSK bits / `>1.29M` usable 16-QAM bits).
- **Automatic filename & hardware telemetry:** `capture-raw` recalculates the `<mbps>mbps` filename token automatically and logs the exact hardware-coerced USRP sample rate, frequency, and gain under `coerced_rf` in `<capture>.meta.json`.
- **Keep TX, RX, and offline DSP matched:** Whenever you change `--max-sample-rate`, `--samp-rate-div`, `--samp-sym`, or `--freq`, pass the matching values to the TX script (in Hz), `capture-raw` / `experiment.toml` (in MHz), and `tools/offline_dsp.py` (`--samp-rate` in Hz, `--samp-sym`). Both TX scripts automatically recompute their RRC filter length (`11 * samp_sym + 1`).

```bash
# Example: lower rate to 15.0 MS/s with sps=8 (1.875 MSym/s -> 3.75 Mbps QPSK)
# Terminal 1 (TX):
/usr/bin/python3 qpsk_src/grc/qpsk_tx_v2_burst.py \
    --freq 650e6 --max-sample-rate 15e6 --samp-rate-div 1 --samp-sym 8 --gain 50 \
    --args "serial=<TX_SERIAL>"

# Terminal 2 (RX):
pixi run capture-raw \
    -c rof_qpsk/dfb/low_rate_test \
    --distance 0 --osnr 30.0 \
    --freq 650 --max-sample-rate 15.0 --samp-rate-div 1 --samp-sym 8 \
    --repeat 5
```

### 3.2 Switching Modulation Format (`QPSK` vs. `16-QAM`)

- **Receiver (`capture-raw`):** Because `uhd_worker.py` records raw ADC I/Q samples without inline DSP, the RX capture path is modulation-agnostic. Set `--technology rof_qpsk` (2 bits/sym) or `--technology rof_16qam` (4 bits/sym) in `init-campaign` or `capture-raw` to update filename bitrate tags, default TX reference hashing, and GITA destination routing (`rof_qpsk/...` vs. `rof_16qam/...`).
- **Transmitter:** Run `qpsk_src/grc/qpsk_tx_v2_burst.py` for QPSK or `16qam_src/grc/16qam_tx_burst.py` for 16-QAM.

### 3.3 Changing the Transmitted Bit File (`tx.txt`, CSPRNG, or Custom File)

Any plain ASCII file containing `'0'` and `'1'` characters (with no newlines, ideally a multiple of 4 bits) can be transmitted:

1. **Generate or select the bit file** (see Section 7 for ML-safe `--mode csprng`).
2. **On TX:** pass `--file-tx path/to/custom_bits.txt` to `qpsk_tx_v2_burst.py` or `16qam_tx_burst.py`.
3. **On RX (`experiment.toml` provenance):** pass `--tx-ref path/to/custom_bits.txt` to `pixi run init-campaign` (or edit `[tx_reference]` in `experiment.toml`). `capture-raw -c` will automatically record that exact file's SHA-256 digest in `.campaign_snapshot.json`, every `.meta.json`, and `captures.jsonl`. *(Note: zero-config ad-hoc `capture-raw -o` without `experiment.toml` hashes the default `<pkg>/data/tx.txt`; use `init-campaign --tx-ref ...` whenever changing the TX file.)*
4. **Offline DSP:** pass `--tx-ref path/to/custom_bits.txt` to `tools/offline_dsp.py`.
5. **Optional Gray-coded differential encoding (`--differential`):** to make transmissions immune to 90° phase ambiguities and mid-burst cycle slips (Gray-DQPSK for QPSK, Gray quadrant-differential for 16-QAM), pass `--differential` to the pre-buffered TX (`pixi run tx-raw --differential` or `/usr/bin/python3 -m common.acquisition.uhd_tx --differential`), `pixi run init-campaign --differential` (sets `differential_encoding = true` in `experiment.toml` and `.meta.json`), `tools/offline_dsp.py --differential`, and `qpsk_src`/`16qam_src` CLIs (`run`, `constellation`, `diagnostics`). Non-differential mode (`differential = false`) remains the default.

### 3.4 Bench Verification of Raw I/Q Captures

To verify symbol recovery, carrier lock, delay alignment, BER, and EVM on a single `usrp_rx_raw` `.complex64` file right on the lab PC (and optionally export 1-sps recovered symbols for constellation plotting):

```bash
# Run offline RRC + AGC + Gardner + 15-tap CMA + Costas/decision-directed carrier recovery
/usr/bin/python3 tools/offline_dsp.py \
    --mod qpsk \
    --input rof_qpsk/uspl/my_campaign/0km/rof_0dBm_0km_otnr30dB_650mhz_30p72mbps_rep001_<UTC>.complex64 \
    --samp-rate 61.44e6 \
    --samp-sym 4 \
    --tx-ref qpsk_src/data/tx.txt \
    --output-symbols /tmp/recovered_1sps.complex64

# Optional: inspect the recovered 1-sps constellation PNG
pixi run check-signal /tmp/recovered_1sps.complex64 --no-show -o /tmp/constellation_check.png
```

*(For 16-QAM, pass `--mod 16qam` to `tools/offline_dsp.py` and use `pixi run check-signal-16qam`.)*

### 3.5 Post-Capture Organization and One-Command GITA Upload

When capturing with `-c <campaign_dir>`, distance folders (`0km/`, `2p5km/`, `20km/`), `.meta.json` sidecars, and `captures.jsonl` are organized automatically. At the end of the lab session:

```bash
# 1. Refresh the auto-inventory & QC summary block in <campaign_dir>/README.md
pixi run sync-readme -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24

# 2. Stream all .complex64 bursts into ZIP64 .npz + .manifest.json and upload verified archives to GITA
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    -i ~/.ssh/id_ed25519_gita
```

Always include **`--capture-mode usrp_rx_raw`** so archives are prefixed `usrp_rx_raw_*.npz` and marked `signal_domain: "raw_iq"`. Full archival and SSH details are in [`docs/gita_datasets_workflow.md`](gita_datasets_workflow.md).

---

## 4. Interpreting Live QC Alerts and Typed Exit Codes

After every passing burst, `capture-raw` prints a one-line QC summary:

```text
[OK] rof_0dBm_20km_otnr28p50dB_650mhz_61p44mbps_rep001_20261121T153012Z.complex64 | RMS=-18.42 dBFS | clipping=0.000% | overflows=0 (stderr=0) | LO=LOCKED
```

### Live QC Metrics & Threshold Flags

Every burst is checked **in RAM before touching disk**. If any check fails, the `.complex64` file is **not** written (`output_iq_written: false`), while `.meta.json` records `status: "qc_failed"` and `qc_reasons` for diagnostics.

| Metric | Telemetry Key | CLI Threshold Flag (Default) | What It Detects & Lab Action |
| :--- | :--- | :--- | :--- |
| **RMS level** | `qc.rms_dbfs` | `--min-rms-dbfs` (`-70.0` dBFS) | Signal too weak (disconnected cable, dark fiber, TX stopped, or RX gain too low). Check optical power meter, TX USRP, and `--gain`. |
| **ADC clipping** | `qc.clipping_fraction` | `--max-clipping-ratio` (`0.01` = 1%) | Fraction of samples with `|I| >= 0.98` or `|Q| >= 0.98`. Lower `--gain` or insert RF attenuation to avoid nonlinear ADC saturation. |
| **In-burst overflows** | `uhd_overflows_burst` *(plus `runner_stderr_overflows`)* | `--max-burst-overflows` (`0`) | Dropped USB 3.0 packets during the saved burst (`uhd_overflows_warmup` during `--n-skip-symbols` is logged separately and does **not** fail QC). Check USB 3.0 port, host CPU load, or lower sample rate. |
| **LO lock** | `lo_locked` | Always required (`True`) | RX PLL synthesizer failed to lock (`LO=UNLOCKED`). Verify frequency range and external clock if using `--clock-sync 10mhz_pps`. |
| **Sample integrity** | `qc.is_finite`, `qc.num_samples` | Always required | Rejects `NaN`/`Inf` values or truncated bursts whose length differs from `n_save_symbols * samp_sym`. |

### Typed Worker Exit Codes & Orchestrator Retry Policy

`uhd_worker.py` and `common/runner.py` use typed exit codes so `capture-raw` never resets USB hardware for CLI typos or RF clipping:

| Exit Code | Constant | Meaning | Orchestrator Behavior (`capture-raw`) |
| :---: | :--- | :--- | :--- |
| **`0`** | `EXIT_OK` | Capture succeeded and passed all QC checks | Enriches `.meta.json`, appends `captures.jsonl`, prints `[OK]` summary. |
| **`2`** | `EXIT_CLI_ERROR` | Invalid CLI arguments or configuration | **Aborts immediately** with exit code `2` — no retry, no USB reset. |
| **`10`** | `EXIT_UHD_ERROR` | UHD/USRP hardware, driver, or stream error *(also triggered on `--startup-timeout` / `--wall-timeout` or `LookupError`)* | Runs **scoped `reset_usrp_usb()`**, sleeps `max(--cooldown, --reset-cooldown)` (default `5.0` s), and retries up to `--retries`. |
| **`11`** | `EXIT_QC_FAILED` | RF/QC threshold failure (clipping, low RMS, overflows, LO unlocked, NaN/Inf, truncation) | Logs `qc_reasons`, sleeps `--cooldown` (default `1.0` s), and retries **without** a USB reset. |

---

## 5. Dual-USRP Bench Safety (Protecting an Active TX USRP)

In RoF experiments where **both TX and RX USRPs** (Ettus `idVendor=2500` or NI `idVendor=3923`) are plugged into the same lab host, an unscoped USB reset would terminate the running TX flowgraph.

`common.runner.reset_usrp_usb()` enforces strict multi-device protection:

- **Automatic broadcast-reset guard:** When **more than 1** Ettus/NI USRP USB device is connected and neither a target serial nor a target USB port is specified, `reset_usrp_usb()` **refuses to perform a broadcast reset** and logs an error unless `--allow-reset-all` is explicitly passed.
- **Pin by UHD serial (`--usrp-args` / `rx_usrp_serial`):** Pass `--usrp-args "serial=3187ABC"` (or set `rx_usrp_serial = "3187ABC"` under `[rf_usrp]` in `experiment.toml`). `capture-raw` extracts the serial and resets only that device.
- **Pin by physical Linux sysfs USB port (`--rx-usb-port` / `rx_usb_port`):** Pass `--rx-usb-port 1-4.2` (or set `rx_usb_port = "1-4.2"` in `experiment.toml`). **USB port pinning takes precedence over serial matching** when both are supplied and works even if a hung USRP temporarily stops exposing its USB serial descriptor.

### Discovering Your RX USRP Serial and Physical USB Port

```bash
# 1. List UHD serial numbers (identifies TX vs. RX USRP)
uhd_find_devices

# 2. List Linux sysfs USB topology ports and serials for all Ettus (2500) / NI (3923) USRPs
for f in /sys/bus/usb/devices/*/idVendor; do
    v=$(cat "$f" 2>/dev/null)
    if [ "$v" = "2500" ] || [ "$v" = "3923" ]; then
        d=$(dirname "$f")
        echo "port=$(basename "$d") vendor=$v serial=$(cat "$d/serial" 2>/dev/null || echo '<none>')"
    fi
done
```

Pass the RX entry directly to `capture-raw` or save both `rx_usrp_serial` and `rx_usb_port` in `experiment.toml`:

```bash
pixi run capture-raw \
    -o ./rof_qpsk/dfb/dual_usrp_test/0km \
    --distance 0 --osnr 30.0 \
    --usrp-args "serial=3187ABC" \
    --rx-usb-port 1-4.2
```

*(Only pass `--allow-reset-all` if you intentionally want recovery to reset every attached Ettus/NI USRP on the host.)*

---

## 6. Host UHD / GNU Radio Python Bridge and Dual Backend

Pixi isolates the scientific Python environment (`numpy`, `scipy`, `pandas`, `pytest`), while UHD (`python-uhd`) and GNU Radio (`gnuradio.uhd`) are typically installed via OS packages under `/usr/bin/python3`. `capture-raw` bridges this cleanly by launching `common/acquisition/uhd_worker.py` in an isolated subprocess.

### Python Interpreter Resolution (`resolve_uhd_python`)

Precedence order:

1. Explicit **`--uhd-python /path/to/python3`** CLI flag.
2. **`OPTNET_UHD_PYTHON`** environment variable (e.g., `export OPTNET_UHD_PYTHON=/usr/bin/python3` in `~/.bashrc`).
3. Auto-probe current `sys.executable`, then **`/usr/bin/python3`**, selecting the first interpreter that can import the requested backend.
4. Fallback to `sys.executable`.

### Dual Capture Backend (`--backend auto|uhd|gr_uhd`)

- **`uhd` (primary, tried first under `--backend auto`):** Calls `uhd.usrp.MultiUSRP` directly (`fc32` host / `sc16` wire), automatically injects `num_recv_frames=1024` unless already present in `--usrp-args`, polls `lo_locked`, and classifies `RXMetadata` errors precisely into `uhd_overflows_warmup` vs. `uhd_overflows_burst`.
- **`gr_uhd` (automatic fallback when `python-uhd` is unavailable):** Builds a minimal headless `gnuradio.uhd.usrp_source -> blocks.skiphead -> blocks.head -> vector_sink_c` flowgraph (automatically spilling to a temporary `file_sink` for bursts > 256 MiB) and tracks in-window `rx_time` tag discontinuities alongside parent `runner.py` stderr `O`/`D`/`U`/`L` marker monitoring.

```bash
# Force a specific host interpreter and backend if needed
pixi run capture-raw \
    -c rof_qpsk/dfb/my_campaign \
    --distance 0 --osnr 30.0 \
    --uhd-python /usr/bin/python3 \
    --backend auto
```

---

## 7. Generating ML-Safe CSPRNG TX Bitstreams (Anti-Memorization)

Standard maximal-length PRBS sequences (e.g., PRBS-17, length $2^{17} - 1 = 131\,071$ bits) repeat rapidly enough that deep-learning equalizers or channel models can memorize bit transitions instead of learning physical fiber/RF impairments.

Use `common.generate_tx --mode csprng` to generate deterministic, reproducible **SHAKE-256** bitstreams:

```bash
pixi run python3 -m common.generate_tx \
    --mode csprng \
    --num-bits 2097152 \
    --seed 2026 \
    --output qpsk_src/data/tx_csprng.txt
```

Key properties:

- **Symbol-alignment safe:** `--num-bits` (default `2097152`) must be a positive multiple of `4`, so both QPSK (2 bits/symbol) and 16-QAM (4 bits/symbol) wrap cleanly with zero symbol-phase slippage.
- **Companion provenance file:** Atomically writes both `<output>` (ASCII `0`/`1`) and `<output>.txmeta.json` recording `mode`, `algorithm` (`"shake_256"`), `seed`, `num_bits`, `sha256`, and `zeros_fraction`.
- **Safe alongside active TX:** Both files are written via sibling temp files + `fsync` + `os.replace`. Generate new bitstreams to a versioned filename (such as `tx_csprng.txt`) so an ongoing TX session reading `tx.txt` is **never interrupted**, then switch the transmitter between campaigns and record the new `path`, `sequence_type = "csprng"`, `sha256`, and `num_bits` under `[tx_reference]` in `experiment.toml`.
- **Legacy PRBS mode:** Still supported via `pixi run python3 -m common.generate_tx --mode prbs --order 17 --output qpsk_src/data/tx.txt` (`--order` choices: `7`, `9`, `11`, `15`, `17`, `23`, `31`).

---

## 8. Legacy GRC Receiver Orchestrators (`usrp_rx_gui` / `usrp_rx_headless`)

When capturing 1-sps recovered symbols using existing GNU Radio Companion receiver flowgraphs (`qpsk_src/grc/qpsk_rx.py`, `16qam_src/grc/16qam_rx.py`, or `16qam_src/grc/16qam_rx_burst.py`), avoid external bash loops and use the built-in `--repeat`, `--cooldown`, `--retries`, and `--usrp-args` orchestrator flags:

```bash
# QPSK GRC receiver: 10 consecutive captures at 650 MHz, 32.5 dB OSNR, 20 km fiber
python3 -m qpsk_src.src.main \
    --osnr 32.5 \
    --distance 20.0 \
    --power 0.0 \
    --freq 650 \
    --usrp-args "serial=3187ABC" \
    --repeat 10 \
    --cooldown 2.0 \
    --retries 3 \
    --move ./rof_qpsk/dfb/my_experiment/20km

# 16-QAM headless GRC burst receiver at 61.44 MS/s (sps=4)
python3 -m 16qam_src.src.main \
    --osnr 28.0 \
    --distance 25.0 \
    --power 0.0 \
    --freq 650 \
    --samp-sym 4 \
    --max-sample-rate 61.44 \
    --gain 40.0 \
    --usrp-args "serial=3187ABC" \
    --grc-script 16qam_src/grc/16qam_rx_burst.py \
    --repeat 10 \
    --cooldown 2.0 \
    --retries 3 \
    --move ./rof_16qam/dfb/my_experiment/25km
```

- Both legacy orchestrators extract `serial=...` from `--usrp-args` for scoped USB reset protection and use collision-free `_repNNN` naming without mutating measured SNR.
- For **raw I/Q (`usrp_rx_raw`)** datasets, always prefer **`pixi run capture-raw`** (Sections 0–6 above).
