# Dataset Naming, Compression, and GITA Upload Workflow

Complete operational guide for managing experimental Radio-over-Fiber (RoF) datasets across **GitHub**, **GITA (`sofa` group)**, and **Google Drive LAFI**.

## Table of Contents

- [1. Storage Architecture (Where Everything Lives)](#1-storage-architecture-where-everything-lives)
- [2. One-Time SSH Setup (Private Per Researcher)](#2-one-time-ssh-setup-private-per-researcher)
- [3. Directory Structure & Self-Contained NPZ Naming](#3-directory-structure--self-contained-npz-naming)
- [4. Common CLI Examples (`pixi run`)](#4-common-cli-examples-pixi-run)
  - [4.1 Validate Distance Folder Structure](#41-validate-distance-folder-structure)
  - [4.2 Archive Only (Local, No Upload)](#42-archive-only-local-no-upload)
  - [4.3 Archive and Upload to GITA (`rsync` over SSH)](#43-archive-and-upload-to-gita-rsync-over-ssh)
  - [4.4 Upload an Already-Archived Dataset](#44-upload-an-already-archived-dataset)
  - [4.5 Demodulate Directly on GITA & Copy Lightweight CSV to Google Drive](#45-demodulate-directly-on-gita--copy-lightweight-csv-to-google-drive)
- [5. Checking Upload Attribution & Group Permissions on GITA](#5-checking-upload-attribution--group-permissions-on-gita)
- [6. Updating Lab PCs (`rclone-bisync`)](#6-updating-lab-pcs-rclone-bisync)
- [7. Troubleshooting](#7-troubleshooting)

---

## 1. Storage Architecture (Where Everything Lives)

| Asset Type | Location | Policy |
| :--- | :--- | :--- |
| **Source code (`optnet_ml`)** | GitHub (`rof-qpsk-data-collector`), cloned locally outside Google Drive LAFI (e.g., `~/Development/optnet_ml`) | Never store `.pixi/` or raw datasets inside Google Drive LAFI. |
| **Heavy datasets (`.npz`, `.manifest.json`, optional `.complex64`) & spectra** | GITA: `/export2/camontoya/sofa_datasets/` | Shared via UNIX group **`sofa`** (`chmod 2770`, SGID). Uploads verified `.npz` + `.manifest.json` archives (plus campaign metadata/CSVs/README) by default; loose `.complex64`/`.meta.json` are opt-in via `--include-raw`. |
| **Lab docs, characterizations & lightweight results** | Google Drive LAFI (`caracterizaciones/`, `documentos/`, `misc/`, `resultados/`) | Synced automatically via `rclone-bisync`. `filters-lafi.txt` strictly blocks `*.npz`, `*.complex64`, and `/espectros/**`. |

---

## 2. One-Time SSH Setup (Private Per Researcher)

Server domain/IP and SSH port are kept private in each researcher's local `~/.ssh/config` (never committed to Git).

1. **Generate a personal SSH key (if you do not have one yet):**
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_gita -C "your.name@udea.edu.co"
   ```
2. **Add the private `gita` alias to `~/.ssh/config`** (request the actual hostname and port from the lab coordinator):
   ```sshconfig
   Host gita
       HostName <GITA_HOST>
       Port <GITA_SSH_PORT>
       User <your_gita_username>
       IdentityFile ~/.ssh/id_ed25519_gita
       IdentitiesOnly yes
   ```
3. **Optional — set your default key via environment variable** (in `~/.bashrc` or `~/.zshrc`) so you do not have to pass `-i` on every upload from your personal laptop:
   ```bash
   export OPTNET_GITA_KEY="$HOME/.ssh/id_ed25519_gita"
   ```
   *(On shared lab PCs, do **not** export a shared key — always pass `-i` and `--ssh-user` explicitly so file ownership and `upload_log.jsonl` attribute every upload to the exact researcher.)*

---

## 3. Directory Structure & Self-Contained NPZ Naming

Datasets are grouped by **technology** and **optical setup** (lowercase `snake_case`, no spaces or accents):

```text
/export2/camontoya/sofa_datasets/
├── rof_qpsk/
│   ├── dfb/
│   │   ├── baseline_650mhz/
│   │   ├── snr18db_650mhz/
│   │   ├── dh_step0p4db_650mhz/
│   │   └── dh_step0p4db_900mhz/
│   └── uspl/
│       ├── baseline_650mhz/
│       ├── baseline_650mhz_calibrated_osnr/
│       ├── dh_650mhz/
│       ├── prbs23_650mhz/
│       ├── nlna_step0p5db_370ma_650mhz_ch24/
│       └── nlna_step1p0db_650mhz_ch24/
├── rof_16qam/
├── espectros/
├── archived_history/
└── upload_log.jsonl
```

### Self-Contained `.npz` Filename Format

```text
<capture_mode>_<technology>_<source>_<scenario>_<distance>.npz
```

Supported `--capture-mode` prefixes:
- `usrp_rx_gui` *(default)*: Captures generated with the GNU Radio GUI receiver flowgraph.
- `usrp_rx_headless`: Captures generated with the headless GNU Radio flowgraph.
- `usrp_rx_raw`: Raw IQ captures without GNU Radio DSP, intended for offline DSP pipelines.

**Example:**
- Folder: `rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24/0km/`
- Generated archive: `usrp_rx_gui_rof_qpsk_uspl_nlna_step0p5db_370ma_650mhz_ch24_0km.npz`
- External manifest sidecar: `usrp_rx_gui_rof_qpsk_uspl_nlna_step0p5db_370ma_650mhz_ch24_0km.manifest.json`
- Results CSV (at experiment root): `results_nlna_step0p5db_370ma_650mhz_ch24.csv`

*(Internal keys inside `.npz` archives and the `filename` column of CSVs preserve the original capture stem so `common.metadata.parse_filename_metadata` works without changes.)*

### Streaming ZIP64 `ZIP_STORED` Archive & External `<archive>.manifest.json` Format

`common/compressor.py` builds archives using a streaming **O(1)-RAM** writer (4 MiB chunks) into **ZIP64 `ZIP_STORED`** (uncompressed, supporting archives larger than 4 GiB) with NPY v2.0 `<c8` headers and atomic temp-file + `fsync` + `os.replace` commits. Every `.npz` is paired with an external sibling **`<archive>.manifest.json`** (`schema_version: 1`) containing:

- **Archive-level provenance:** `archive_name`, `created_utc`, `capture_mode`, `signal_domain` (`"raw_iq"` for `usrp_rx_raw`, `"recovered_symbols"` for `usrp_rx_gui`/`usrp_rx_headless`), `storage_dtype` (`"complex64"`), `sps` (inferred when consistent across member sidecars), `git_commit`, and `member_count`.
- **Per-member metadata (`members[<stem>]`):**
  - `source_filename`, `size_bytes`, `num_samples`, `mtime_ns`, and `npy_header_bytes`.
  - `sha256`: SHA-256 hex digest of the raw `.complex64` bytes computed while streaming.
  - `data_byte_offset`: Exact byte offset inside the `.npz` file immediately after the ZIP local file header and NPY header—enabling zero-copy **O(1) `os.pread`** random slicing directly inside PyTorch / ML `Dataset` workers on GITA without decompressing or loading the full archive into RAM.
  - `meta`: Full JSON contents of any sibling `<stem>.meta.json` capture sidecar folded directly into the manifest (so loose per-capture `.meta.json` files do not need to be uploaded separately).

**Manifest-based freshness check:** Re-running `pixi run compress-dataset` skips archiving if both `.npz` and `.manifest.json` exist, parse cleanly, and match all current `.complex64` filenames, byte sizes, `mtime_ns`, `capture_mode`, and ZIP member entries. Pass `--force` to rebuild unconditionally.

---

## 4. Common CLI Examples (`pixi run`)

All dataset validation, archival, and upload tasks live in the shared `common` package and work identically for **QPSK**, **16-QAM**, and future modulation schemes.

### 4.1 Validate Distance Folder Structure
```bash
pixi run validate-dataset -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24
```

### 4.2 Archive Only (Local, No Upload)
```bash
# Default capture mode (usrp_rx_gui) -> writes <archive>.npz + <archive>.manifest.json:
pixi run compress-dataset -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24

# Raw IQ captures for offline DSP / ML (marks signal_domain="raw_iq" in manifest):
pixi run compress-dataset -d rof_16qam/dfb/test_650mhz --capture-mode usrp_rx_raw

# Force re-archiving even if an up-to-date .npz + .manifest.json already exists:
pixi run compress-dataset -d rof_qpsk/dfb/baseline_650mhz --force
```

### 4.3 Archive and Upload to GITA (`rsync` over SSH)

> **Network Warning:** Campus Wi-Fi networks **`VisitanteUdeA`** and **`SoyUdeA`** block GITA's SSH port. The uploader automatically detects these SSIDs and aborts with a warning unless wired Ethernet is active. Connect via **Ethernet cable** before uploading.

**Default Upload Policy (Verified Archives Only):**
Both `compress-and-upload` and `upload-dataset` upload verified **`.npz` + `.manifest.json`** archives (along with campaign-level files such as `experiment.toml`, `.campaign_snapshot.json`, `captures.jsonl`, `results_*.csv`, `plots/`, and `README.md`) and **exclude loose `.complex64` and per-capture `.meta.json` files by default**.
- Pass **`--include-raw`** if you explicitly want to upload loose `.complex64` and `.meta.json` files as well.
- **`--exclude-raw`** (explicit default) and **`--npz-only`** (deprecated alias for `--exclude-raw`) remain supported and are mutually exclusive with `--include-raw`.

**Pre-Flight Archive Coverage Guard (`verify_archive_coverage`):**
Whenever `--include-raw` is not set, the uploader verifies locally *before* invoking `rsync` that:
1. Every `.complex64` file under the dataset directory is covered by a valid sibling `.npz` + `.manifest.json` matching its exact current `size_bytes`.
2. At least one `.npz` archive exists under the target directory (enforced on all non-`--dry-run` uploads).

If any `.complex64` file is unarchived or modified since the last archive—or no `.npz` exists—the uploader **aborts loudly** instead of silently transferring zero signal files.

```bash
# 1. Dry-run first (raw I/Q campaign -> pass --capture-mode usrp_rx_raw):
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    -i ~/.ssh/id_ed25519_gita \
    --dry-run

# 2. Standard upload for raw I/Q campaign (verified .npz + .manifest.json + campaign metadata):
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    -i ~/.ssh/id_ed25519_gita

# 3. Upload a legacy 1-sps GRC dataset (omitting --capture-mode defaults to usrp_rx_gui):
pixi run compress-and-upload \
    -d rof_qpsk/dfb/baseline_650mhz \
    -i ~/.ssh/id_ed25519_gita

# 4. Upload from a shared lab PC (explicit user + personal SSH key for attribution):
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    --ssh-user hanna.colorado \
    -i ~/.ssh/id_ed25519_hanna

# 5. Upload a flat local folder into a specific technology path on GITA:
pixi run compress-and-upload \
    -d ~/captures/nlna_step0p5db_370ma_650mhz_ch29 \
    --capture-mode usrp_rx_raw \
    --tech-subdir rof_qpsk/uspl \
    -i ~/.ssh/id_ed25519_gita

# 6. Opt-in: also upload loose .complex64 and per-capture .meta.json files alongside archives:
pixi run compress-and-upload \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    --capture-mode usrp_rx_raw \
    -i ~/.ssh/id_ed25519_gita \
    --include-raw
```

### 4.4 Upload an Already-Archived Dataset
```bash
# Default: runs pre-flight archive coverage guard and uploads .npz + .manifest.json + metadata
pixi run upload-dataset \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    -i ~/.ssh/id_ed25519_gita

# Optional: include loose .complex64 and .meta.json files
pixi run upload-dataset \
    -d rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24 \
    -i ~/.ssh/id_ed25519_gita \
    --include-raw
```

### 4.5 Demodulate Directly on GITA & Copy Lightweight CSV to Google Drive
```bash
# On GITA (SLURM interactive or batch):
srun --partition=full-gpu ./run_qpsk_demodulation.sh \
    /export2/camontoya/sofa_datasets/rof_qpsk/uspl/nlna_step0p5db_370ma_650mhz_ch24

# For 16-QAM:
pixi run demodulate-16qam -d /export2/camontoya/sofa_datasets/rof_16qam/dfb/<experiment>
```

> **Raw-Mode Pipeline Guard (`usrp_rx_raw`):** Both `demodulate-qpsk` and `demodulate-16qam` expect **1-sps recovered symbols** (`signal_domain == "recovered_symbols"`). Before processing each distance folder, the pipelines inspect `.npz` prefixes (`usrp_rx_raw_*`), `.manifest.json`, and `.meta.json` sidecars and **refuse to demodulate `usrp_rx_raw` (`signal_domain == "raw_iq"`) captures directly** (`ValueError: ... Run offline DSP symbol recovery before 1-sps demodulation.`). Run offline DSP symbol recovery (matched filtering, timing/carrier sync, equalization) first before feeding raw I/Q datasets to the 1-sps demodulator.

Once `results_<experiment>.csv` and `plots/` are generated, copy **only** those lightweight files into `GoogleDriveLAFI/resultados/<technology>/<setup>/<experiment>/` if quick access via Drive is needed.

---

## 5. Checking Upload Attribution & Group Permissions on GITA

Every successful upload sets group-writable SGID permissions (`--chmod=Dg+s,ug+rwX,o-rwx`) and appends an audit record to `/export2/camontoya/sofa_datasets/upload_log.jsonl`. Concurrent remote appends are serialized with **`flock`** (`upload_log.jsonl.lock`, falling back gracefully if `flock` is unavailable) and log `ssh_user`, `researcher`, `source_host`, `capture_mode`, `include_raw`, `npz_count`, `manifest_count`, `complex64_count`, and `total_bytes`.

```bash
# View recent uploads (who uploaded what, from which host, and file counts):
ssh gita "tail -n 10 /export2/camontoya/sofa_datasets/upload_log.jsonl"

# Inspect filesystem owner & group (owner = GITA user who published; group = sofa):
ssh gita "ls -la /export2/camontoya/sofa_datasets/rof_qpsk/uspl/"
```

---

## 6. Updating Lab PCs (`rclone-bisync`)

To keep Google Drive lightweight on laboratory machines (`lab18305pc2`, etc.):
1. Copy `GoogleDriveLAFI/misc/filters.txt` to `~/.config/rclone/filters-lafi.txt`.
2. Run a one-time baseline resync after major remote cleanups:
   ```bash
   rclone bisync ~/Cloud/GoogleDriveLAFI lafi:/ \
       --filter-from ~/.config/rclone/filters-lafi.txt \
       --compare modtime,size --modify-window 2s \
       --drive-export-formats link.html --fix-case \
       --resync --resilient --recover
   ```

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `Se requiere especificar tu archivo de identidad SSH personal...` | Neither `-i/--identity` nor `OPTNET_GITA_KEY` was provided. | Pass `-i ~/.ssh/<your_key>` (or export `OPTNET_GITA_KEY`). |
| `ADVERTENCIA DE RED: Estás conectado a la red Wi-Fi 'VisitanteUdeA' / 'SoyUdeA'` | Campus Wi-Fi blocks GITA's SSH port. | Plug in wired **Ethernet** cable (or pass `--ignore-wifi-check` only if routing through an active VPN). |
| `Unarchived or out-of-date .complex64 files in ...` or `No .npz archive found under ...` | Pre-flight archive coverage guard blocked an archive-only upload to prevent silently uploading zero or stale signal files. | Run `pixi run compress-dataset -d <dir>` (with `--capture-mode usrp_rx_raw` if raw I/Q) first, or pass `--include-raw` if you intend to transfer loose `.complex64` files. |
| `... contains raw I/Q captures (usrp_rx_raw). Run offline DSP symbol recovery before 1-sps demodulation.` | Raw-mode pipeline guard prevented 1-sps demodulation (`demodulate-qpsk` / `demodulate-16qam`) from running directly on oversampled raw I/Q samples. | Run offline DSP symbol recovery first, or use a `usrp_rx_gui` / `usrp_rx_headless` dataset for direct 1-sps demodulation. |
| `Permission denied` on GITA folder | User not yet in group `sofa` or old session cached groups. | Run `id` on GITA to confirm `sofa` is listed; log out and back in if recently added. |
