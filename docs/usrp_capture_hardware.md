# USRP Capture Hardware & Automatic Recovery Runbook

Practical laboratory runbook for raw I/Q USRP burst acquisition (`usrp_rx_raw`), live quality control (QC), dual-USRP bench safety, host UHD/GNU Radio bridging, ML-safe TX bitstream generation, and legacy GRC automated sweeps in **OptNET ML**.

The shared acquisition stack lives in [`common/acquisition/`](../common/acquisition/) (`cli.py`, `uhd_worker.py`, `qc.py`, `naming.py`, `campaign.py`) on top of [`common/runner.py`](../common/runner.py).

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

## 3. Interpreting Live QC Alerts & Typed Exit Codes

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

## 4. Dual-USRP Bench Safety (Protecting an Active TX USRP)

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

## 5. Host UHD / GNU Radio Python Bridge & Dual Backend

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

## 6. Generating ML-Safe CSPRNG TX Bitstreams (Anti-Memorization)

Standard maximal-length PRBS sequences (e.g., PRBS-17, length $2^{17} - 1 = 131\,071$ bits) repeat rapidly enough that deep-learning equalizers or channel models can memorize bit transitions instead of learning physical fiber/RF impairments.

Use `common.generate_tx --mode csprng` to generate deterministic, reproducible **SHAKE-256** bitstreams:

```bash
pixi run python3 -m common.generate_tx \
    --mode csprng \
    --num-bits 2097152 \
    --seed 2026 \
    --output qpsk_src/data/tx_csprng_2026.txt
```

Key properties:

- **Symbol-alignment safe:** `--num-bits` (default `2097152`) must be a positive multiple of `4`, so both QPSK (2 bits/symbol) and 16-QAM (4 bits/symbol) wrap cleanly with zero symbol-phase slippage.
- **Companion provenance file:** Atomically writes both `<output>` (ASCII `0`/`1`) and `<output>.txmeta.json` recording `mode`, `algorithm` (`"shake_256"`), `seed`, `num_bits`, `sha256`, and `zeros_fraction`.
- **Safe alongside active TX:** Both files are written via sibling temp files + `fsync` + `os.replace`. Generate new bitstreams to a versioned filename (such as `tx_csprng_2026.txt`) so an ongoing TX session reading `tx.txt` is **never interrupted**, then switch the transmitter between campaigns and record the new `path`, `sequence_type = "csprng"`, `sha256`, and `num_bits` under `[tx_reference]` in `experiment.toml`.
- **Legacy PRBS mode:** Still supported via `pixi run python3 -m common.generate_tx --mode prbs --order 17 --output qpsk_src/data/tx.txt` (`--order` choices: `7`, `9`, `11`, `15`, `17`, `23`, `31`).

---

## 7. Legacy GRC Receiver Orchestrators (`usrp_rx_gui` / `usrp_rx_headless`)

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
- For **raw I/Q (`usrp_rx_raw`)** datasets, always prefer **`pixi run capture-raw`** (Sections 1–5 above).
