"""Tests for optional experiment.toml campaign schema, snapshots, JSONL logging, and README sync."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

optnet_ml_dir = Path(__file__).resolve().parent.parent
if str(optnet_ml_dir) not in sys.path:
    sys.path.insert(0, str(optnet_ml_dir))

from common.acquisition import (
    AUTO_INVENTORY_END,
    AUTO_INVENTORY_START,
    CAMPAIGN_SCHEMA_VERSION,
    DEFAULT_CAMPAIGN_FILENAME,
    CampaignConfig,
    append_capture_jsonl,
    compute_file_sha256,
    get_git_provenance,
    init_campaign_toml,
    load_campaign_config,
    sync_campaign_readme,
    write_campaign_snapshot,
)


def test_init_and_load_roundtrip_qpsk_uspl(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "uspl_ch24_nlna"
    toml_path = init_campaign_toml(
        campaign_dir,
        technology="rof_qpsk",
        optical_source="uspl",
        operator="alice",
        objective="Evaluate USPL Ch24 without LNA",
    )

    assert toml_path == campaign_dir / DEFAULT_CAMPAIGN_FILENAME
    assert toml_path.is_file()

    cfg = load_campaign_config(toml_path)
    assert isinstance(cfg, CampaignConfig)
    assert cfg.schema_version == CAMPAIGN_SCHEMA_VERSION
    assert cfg.experiment.name == "uspl_ch24_nlna"
    assert cfg.experiment.technology == "rof_qpsk"
    assert cfg.experiment.optical_source == "uspl"
    assert cfg.experiment.capture_mode == "usrp_rx_raw"
    assert cfg.experiment.optical_noise_metric == "otnr"
    assert cfg.experiment.operator == "alice"
    assert cfg.experiment.objective == "Evaluate USPL Ch24 without LNA"

    # All optical bench fields default to unset/empty
    assert cfg.optical_bench.laser_current_ma is None
    assert cfg.optical_bench.aawg_channel is None
    assert cfg.optical_bench.lna_enabled is None
    assert cfg.optical_bench.edfa_gains_db == ()
    assert cfg.optical_bench.mzm_bias_v is None
    assert cfg.optical_bench.fiber_distances_km == ()
    assert cfg.optical_bench.attenuator_step_db is None

    # Default RF/USRP and TX reference settings
    assert cfg.rf_usrp.center_freq_mhz == pytest.approx(650.0)
    assert cfg.rf_usrp.max_sample_rate_mhz == pytest.approx(61.44)
    assert cfg.rf_usrp.samp_rate_div == 1
    assert cfg.rf_usrp.samp_sym == 4
    assert cfg.rf_usrp.rrc_beta == pytest.approx(0.35)
    assert cfg.rf_usrp.clock_sync == "independent"
    assert cfg.tx_reference.path == "qpsk_src/data/tx.txt"
    assert cfg.tx_reference.sequence_type == "prbs17"
    assert cfg.tx_reference.num_bits is None
    assert cfg.tx_reference.differential_encoding is False
    assert cfg.notes == {}

    with pytest.raises(FrozenInstanceError):
        cfg.experiment.name = "mutated"  # type: ignore[misc]


def test_init_and_load_roundtrip_16qam_dfb(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "dfb_16qam_baseline"
    toml_path = init_campaign_toml(
        campaign_dir,
        technology="rof_16qam",
        optical_source="dfb",
        capture_mode="usrp_rx_headless",
    )

    cfg = load_campaign_config(toml_path)
    assert cfg.experiment.technology == "rof_16qam"
    assert cfg.experiment.optical_source == "dfb"
    assert cfg.experiment.capture_mode == "usrp_rx_headless"
    assert cfg.experiment.optical_noise_metric == "osnr"
    assert cfg.tx_reference.path == "16qam_src/data/tx.txt"


def test_init_and_load_differential_encoding_flag(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "diff_campaign"
    toml_path = init_campaign_toml(
        campaign_dir,
        technology="rof_16qam",
        optical_source="uspl",
        differential_encoding=True,
    )
    cfg = load_campaign_config(toml_path)
    assert cfg.tx_reference.differential_encoding is True


def test_init_campaign_toml_overwrite_guard_and_escaping(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "overwrite_test"
    first = init_campaign_toml(campaign_dir, operator="alice")
    assert first.is_file()

    with pytest.raises(FileExistsError):
        init_campaign_toml(campaign_dir, operator="bob")

    second = init_campaign_toml(
        campaign_dir,
        operator='bob "lab" \\ lead',
        objective="Line 1\nLine 2 — µW check",
        overwrite=True,
    )
    assert second == first
    cfg = load_campaign_config(second)
    assert cfg.experiment.operator == 'bob "lab" \\ lead'
    assert cfg.experiment.objective == "Line 1\nLine 2 — µW check"


def test_load_campaign_config_optional_fields_and_arbitrary_notes(tmp_path: Path) -> None:
    toml_file = tmp_path / "experiment.toml"
    toml_file.write_text(
        """
schema_version = 1

[experiment]
name = "full_bench_test"
technology = "rof_qpsk"
optical_source = "uspl"
capture_mode = "usrp_rx_gui"
optical_noise_metric = "otnr"
operator = "carol"
objective = "Verify full bench parsing"

[optical_bench]
laser_current_ma = 370.5
aawg_channel = "ch24"
lna_enabled = false
edfa_gains_db = [20.0, 15.5]
mzm_bias_v = -2.35
fiber_distances_km = [0.0, 2.0, 20.0]
attenuator_step_db = 0.5

[rf_usrp]
tx_usrp_serial = "TX12345"
rx_usrp_serial = "RX67890"
rx_usb_port = "usb3-2"
center_freq_mhz = 900.0
max_sample_rate_mhz = 30.72
samp_rate_div = 2
samp_sym = 4
rrc_beta = 0.25
tx_gain_db = 35.0
rx_gain_db = 42.5
antenna = "RX2"
clock_sync = "10mhz_pps"

[tx_reference]
path = "qpsk_src/data/tx.txt"
sequence_type = "csprng"
sha256 = "deadbeef"
num_bits = 131071

[notes]
room_temp_c = 22.4
custom_flag = true
measurement_date = 2026-11-21
free_text = "Replaced fiber patch cord before 20km run"
spools = ["SMF28-A", "SMF28-B"]
""".lstrip(),
        encoding="utf-8",
    )

    cfg = load_campaign_config(toml_file)
    assert cfg.optical_bench.laser_current_ma == pytest.approx(370.5)
    assert cfg.optical_bench.aawg_channel == "ch24"
    assert cfg.optical_bench.lna_enabled is False
    assert cfg.optical_bench.edfa_gains_db == (20.0, 15.5)
    assert cfg.optical_bench.mzm_bias_v == pytest.approx(-2.35)
    assert cfg.optical_bench.fiber_distances_km == (0.0, 2.0, 20.0)
    assert cfg.optical_bench.attenuator_step_db == pytest.approx(0.5)

    assert cfg.rf_usrp.clock_sync == "10mhz_pps"
    assert cfg.rf_usrp.samp_rate_div == 2
    assert cfg.tx_reference.sequence_type == "csprng"
    assert cfg.tx_reference.num_bits == 131071

    assert cfg.notes["room_temp_c"] == pytest.approx(22.4)
    assert cfg.notes["custom_flag"] is True
    assert cfg.notes["free_text"] == "Replaced fiber patch cord before 20km run"
    assert cfg.notes["spools"] == ["SMF28-A", "SMF28-B"]


@pytest.mark.parametrize(
    "extra_toml",
    [
        'unknown_top_key = "typo"\n',
        "[experiment]\nunknown_exp_key = 1\n",
        "[optical_bench]\nedfa_gain = 15.0\n",
        "[rf_usrp]\ncenter_freq = 650.0\n",
        '[tx_reference]\nbit_file = "tx.txt"\n',
    ],
)
def test_load_campaign_config_rejects_unknown_keys(
    tmp_path: Path, extra_toml: str
) -> None:
    base = (
        "schema_version = 1\n\n"
        "[experiment]\n"
        'name = "strict_test"\n'
        'technology = "rof_qpsk"\n'
        'optical_source = "dfb"\n'
    )
    if extra_toml.startswith("[experiment]"):
        content = base + extra_toml.removeprefix("[experiment]\n")
    elif extra_toml.startswith("["):
        content = base + "\n" + extra_toml
    else:
        content = extra_toml + base

    toml_file = tmp_path / "bad_unknown.toml"
    toml_file.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown keys"):
        load_campaign_config(toml_file)


@pytest.mark.parametrize(
    "toml_body",
    [
        # Invalid schema_version
        'schema_version = 2\n[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "dfb"\n',
        'schema_version = 0\n[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "dfb"\n',
        'schema_version = true\n[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "dfb"\n',
        # Invalid enums
        'schema_version = 1\n[experiment]\nname = "x"\ntechnology = "rof_64qam"\noptical_source = "dfb"\n',
        'schema_version = 1\n[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "led"\n',
        'schema_version = 1\n[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "dfb"\ncapture_mode = "invalid"\n',
        'schema_version = 1\n[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "dfb"\noptical_noise_metric = "cnr"\n',
        'schema_version = 1\n[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "dfb"\n[rf_usrp]\nclock_sync = "gps"\n',
        'schema_version = 1\n[experiment]\nname = "x"\ntechnology = "rof_qpsk"\noptical_source = "dfb"\n[tx_reference]\nsequence_type = "prbs7"\n',
    ],
)
def test_load_campaign_config_rejects_invalid_enums_and_schema_version(
    tmp_path: Path, toml_body: str
) -> None:
    toml_file = tmp_path / "invalid_enum.toml"
    toml_file.write_text(toml_body, encoding="utf-8")
    with pytest.raises(ValueError):
        load_campaign_config(toml_file)


@pytest.mark.parametrize(
    "section_snippet",
    [
        "[rf_usrp]\ncenter_freq_mhz = true\n",
        "[rf_usrp]\nmax_sample_rate_mhz = false\n",
        "[rf_usrp]\nsamp_rate_div = true\n",
        "[rf_usrp]\nsamp_sym = true\n",
        "[rf_usrp]\ntx_gain_db = true\n",
        "[rf_usrp]\ncenter_freq_mhz = 0.0\n",
        "[rf_usrp]\nmax_sample_rate_mhz = -10.0\n",
        "[rf_usrp]\nsamp_rate_div = 0\n",
        "[rf_usrp]\nsamp_sym = -4\n",
        "[rf_usrp]\nsamp_rate_div = 1.5\n",
        "[optical_bench]\nlaser_current_ma = true\n",
        "[optical_bench]\nedfa_gains_db = [15.0, true]\n",
        "[tx_reference]\nnum_bits = true\n",
    ],
)
def test_load_campaign_config_rejects_booleans_and_nonpositive_numerics(
    tmp_path: Path, section_snippet: str
) -> None:
    toml_file = tmp_path / "invalid_numeric.toml"
    toml_file.write_text(
        'schema_version = 1\n[experiment]\nname = "num_test"\n'
        'technology = "rof_qpsk"\noptical_source = "dfb"\n\n'
        + section_snippet,
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_campaign_config(toml_file)


def test_write_campaign_snapshot_computes_hashes(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "snap_campaign"
    campaign_dir.mkdir()

    tx_bytes = b"0110100101011100\n"
    tx_file = campaign_dir / "custom_tx.txt"
    tx_file.write_bytes(tx_bytes)

    toml_path = init_campaign_toml(
        campaign_dir,
        technology="rof_qpsk",
        optical_source="uspl",
        tx_ref_path="custom_tx.txt",
    )
    cfg = load_campaign_config(toml_path)

    snap_path = write_campaign_snapshot(campaign_dir, cfg, toml_path=toml_path)
    assert snap_path == campaign_dir / ".campaign_snapshot.json"
    assert snap_path.is_file()

    payload = json.loads(snap_path.read_text(encoding="utf-8"))
    expected_tx_hash = hashlib.sha256(tx_bytes).hexdigest()
    expected_toml_hash = hashlib.sha256(toml_path.read_bytes()).hexdigest()

    assert payload["schema_version"] == CAMPAIGN_SCHEMA_VERSION
    assert payload["tx_ref_sha256"] == expected_tx_hash
    assert payload["experiment_toml_sha256"] == expected_toml_hash
    assert isinstance(payload["snapshot_utc"], str) and payload["snapshot_utc"]
    assert "git_commit" in payload
    assert "git_dirty" in payload
    assert payload["config"]["experiment"]["name"] == "snap_campaign"

    # Missing file returns None from compute_file_sha256
    assert compute_file_sha256(campaign_dir / "missing.bin") is None


def test_get_git_provenance_graceful_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _raise_oserror(*args, **kwargs):
        raise OSError("git unavailable")

    monkeypatch.setattr(subprocess, "run", _raise_oserror)
    assert get_git_provenance(tmp_path) == {"git_commit": "unknown", "git_dirty": None}


def test_append_capture_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "campaign" / "0km" / "captures.jsonl"

    rec1 = {
        "filename": "rof_0dBm_0km_osnr25p00dB_650mhz_30p72mbps_rep001.complex64",
        "osnr_db": 25.0,
        "uhd_overflows_burst": 0,
        "lo_locked": True,
        "clipping_fraction": 0.0,
        "rms_dbfs": -21.5,
    }
    rec2 = {
        "filename": "rof_0dBm_0km_osnr20p00dB_650mhz_30p72mbps_rep001.complex64",
        "osnr_db": 20.0,
        "uhd_overflows_burst": 1,
        "lo_locked": False,
        "clipping_fraction": 0.02,
        "rms_dbfs": -19.0,
        "note": "µW drift — λ=1550 nm",
    }

    assert append_capture_jsonl(log_path, rec1) == log_path
    assert append_capture_jsonl(log_path, rec2) == log_path

    raw_lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2
    assert json.loads(raw_lines[0]) == rec1
    assert json.loads(raw_lines[1]) == rec2
    assert "µW drift — λ=1550 nm" in raw_lines[1]


def test_sync_campaign_readme_table_anomalies_and_idempotency(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "uspl_sweep"
    campaign_dir.mkdir()
    (campaign_dir / "tx_local.txt").write_text("01010101", encoding="utf-8")

    toml_path = init_campaign_toml(
        campaign_dir,
        technology="rof_qpsk",
        optical_source="uspl",
        operator="dana",
        tx_ref_path="tx_local.txt",
    )
    cfg = load_campaign_config(toml_path)
    write_campaign_snapshot(campaign_dir, cfg, toml_path=toml_path)

    # Create distance directories in non-sorted order to verify numeric sorting
    for d in ("20km", "0km", "2km"):
        (campaign_dir / d).mkdir()

    # 0km via captures.jsonl (2 clean + 1 overflow & clipped anomaly)
    append_capture_jsonl(
        campaign_dir / "0km" / "captures.jsonl",
        {
            "filename": "rof_0dBm_0km_otnr20p00dB_650mhz_30p72mbps_rep001.complex64",
            "optical_noise_db": 20.0,
            "uhd_overflows_burst": 0,
            "lo_locked": True,
            "clipping_fraction": 0.0,
            "rms_dbfs": -24.0,
        },
    )
    append_capture_jsonl(
        campaign_dir / "0km" / "captures.jsonl",
        {
            "filename": "rof_0dBm_0km_otnr25p50dB_650mhz_30p72mbps_rep001.complex64",
            "optical_noise_db": 25.5,
            "uhd_overflows_burst": 2,
            "lo_locked": True,
            "clipping_fraction": 0.025,
            "rms_dbfs": -18.0,
        },
    )
    append_capture_jsonl(
        campaign_dir / "0km" / "captures.jsonl",
        {
            "filename": "rof_0dBm_0km_otnr22p00dB_650mhz_30p72mbps_rep001.complex64",
            "optical_noise_db": 22.0,
            "uhd_overflows_burst": 0,
            "lo_locked": True,
            "clipping_fraction": 0.005,
            "rms_dbfs": -22.0,
        },
    )

    # 2km via captures.jsonl (1 LO unlocked anomaly)
    append_capture_jsonl(
        campaign_dir / "2km" / "captures.jsonl",
        {
            "filename": "rof_0dBm_2km_otnr19p00dB_650mhz_30p72mbps_rep001.complex64",
            "optical_noise_db": 19.0,
            "uhd_overflows_burst": 0,
            "lo_locked": False,
            "clipping_fraction": 0.0,
            "rms_dbfs": -26.5,
        },
    )

    # 20km via manifest fallback only (no captures.jsonl)
    manifest_20km = {
        "schema_version": 1,
        "members": [
            {
                "filename": "rof_0dBm_20km_otnr15p00dB_650mhz_30p72mbps_rep001.complex64",
                "uhd_overflows_burst": 0,
                "lo_locked": True,
                "qc": {
                    "clipping_fraction": 0.0,
                    "rms_dbfs": -30.0,
                },
            }
        ],
    }
    (campaign_dir / "20km" / "usrp_rx_raw_uspl_sweep_20km.manifest.json").write_text(
        json.dumps(manifest_20km), encoding="utf-8"
    )

    readme_path = sync_campaign_readme(campaign_dir)
    assert readme_path == campaign_dir / "README.md"
    first_text = readme_path.read_text(encoding="utf-8")

    assert AUTO_INVENTORY_START in first_text
    assert AUTO_INVENTORY_END in first_text
    assert "`uspl_sweep`" in first_text
    assert "`rof_qpsk`" in first_text
    assert "`uspl`" in first_text
    assert "`usrp_rx_raw`" in first_text
    assert "`OTNR`" in first_text
    assert "61.44 MS/s @ 650 MHz (4 sps)" in first_text
    expected_tx_sha = hashlib.sha256(b"01010101").hexdigest()
    assert expected_tx_sha in first_text

    assert (
        "| Distance | Captures | OSNR/OTNR Range (dB) | Overflows (burst) | "
        "Clipped (>1%) | LO Unlocked | Median RMS (dBFS) |"
    ) in first_text

    row_0km = "| `0km` | 3 | 20.00 - 25.50 | 2 | 1 | 0 | -22.00 |"
    row_2km = "| `2km` | 1 | 19.00 | 0 | 0 | 1 | -26.50 |"
    row_20km = "| `20km` | 1 | 15.00 | 0 | 0 | 0 | -30.00 |"
    assert row_0km in first_text
    assert row_2km in first_text
    assert row_20km in first_text
    assert first_text.index(row_0km) < first_text.index(row_2km) < first_text.index(row_20km)

    # Anomalies section lists both anomalous captures
    assert "0km/rof_0dBm_0km_otnr25p50dB_650mhz_30p72mbps_rep001.complex64" in first_text
    assert "uhd_overflows_burst=2" in first_text
    assert "clipping_fraction=0.0250" in first_text
    assert "2km/rof_0dBm_2km_otnr19p00dB_650mhz_30p72mbps_rep001.complex64" in first_text
    assert "lo_locked=False" in first_text

    # Idempotency check
    sync_campaign_readme(campaign_dir)
    second_text = readme_path.read_text(encoding="utf-8")
    assert second_text == first_text


def test_sync_campaign_readme_preserves_manual_text_and_appends_cleanly(
    tmp_path: Path,
) -> None:
    campaign_dir = tmp_path / "manual_preserve"
    init_campaign_toml(campaign_dir)
    append_capture_jsonl(
        campaign_dir / "0km" / "captures.jsonl",
        {
            "filename": "rof_0dBm_0km_osnr30p00dB_650mhz_30p72mbps_rep001.complex64",
            "osnr_db": 30.0,
            "uhd_overflows_burst": 0,
            "lo_locked": True,
            "clipping_fraction": 0.0,
            "rms_dbfs": -20.0,
        },
    )

    # Case 1: Existing README with markers — preserve text before and after verbatim
    before = "# Custom Campaign Title\n\nManual intro paragraph.\n\n"
    after = "\n\n## Manual Discussion\n\nDo not touch these notes.\n"
    readme_file = campaign_dir / "README.md"
    readme_file.write_text(
        f"{before}{AUTO_INVENTORY_START}\nSTALE CONTENT\n{AUTO_INVENTORY_END}{after}",
        encoding="utf-8",
    )

    sync_campaign_readme(campaign_dir)
    updated = readme_file.read_text(encoding="utf-8")
    assert updated.startswith(before + AUTO_INVENTORY_START)
    assert updated.endswith(AUTO_INVENTORY_END + after)
    assert "STALE CONTENT" not in updated
    assert "- None detected." in updated

    # Case 2: Existing README without markers — append cleanly and stay idempotent
    plain_readme = campaign_dir / "PLAIN.md"
    plain_readme.write_text("# Lab Notes\n\nMeasured on Tuesday.\n", encoding="utf-8")
    sync_campaign_readme(campaign_dir, readme_path=plain_readme)
    appended_once = plain_readme.read_text(encoding="utf-8")
    assert appended_once.startswith("# Lab Notes\n\nMeasured on Tuesday.\n\n" + AUTO_INVENTORY_START)

    sync_campaign_readme(campaign_dir, readme_path=plain_readme)
    assert plain_readme.read_text(encoding="utf-8") == appended_once

    # Case 3: Malformed single marker raises ValueError
    broken_readme = campaign_dir / "BROKEN.md"
    broken_readme.write_text(f"# Broken\n{AUTO_INVENTORY_START}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed auto-inventory markers"):
        sync_campaign_readme(campaign_dir, readme_path=broken_readme)


def test_sync_campaign_readme_adhoc_without_experiment_toml(tmp_path: Path) -> None:
    # Subcase A: ad-hoc folder with standard 0km/captures.jsonl and no experiment.toml
    adhoc_jsonl_dir = tmp_path / "adhoc_jsonl"
    append_capture_jsonl(
        adhoc_jsonl_dir / "0km" / "captures.jsonl",
        {
            "filename": "rof_0dBm_0km_osnr28p00dB_650mhz_30p72mbps_rep001.complex64",
            "osnr_db": 28.0,
            "uhd_overflows_burst": 0,
            "lo_locked": True,
            "clipping_fraction": 0.0,
            "rms_dbfs": -21.25,
        },
    )

    readme_a = sync_campaign_readme(adhoc_jsonl_dir)
    text_a = readme_a.read_text(encoding="utf-8")
    assert "# adhoc_jsonl" in text_a
    assert "no `experiment.toml`" in text_a
    assert "| `0km` | 1 | 28.00 | 0 | 0 | 0 | -21.25 |" in text_a
    assert "- None detected." in text_a
    sync_campaign_readme(adhoc_jsonl_dir)
    assert readme_a.read_text(encoding="utf-8") == text_a

    # Subcase B: ad-hoc non-km folder with dict-keyed *.manifest.json only
    adhoc_manifest_dir = tmp_path / "adhoc_manifest"
    run_dir = adhoc_manifest_dir / "bench_run"
    run_dir.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "members": {
            "rof_0dBm_0km_osnr24p50dB_650mhz_30p72mbps_rep001": {
                "uhd_overflows_burst": 0,
                "lo_locked": True,
                "clipping_fraction": 0.002,
                "rms_dbfs": -23.0,
            }
        },
    }
    (run_dir / "archive.manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    readme_b = sync_campaign_readme(adhoc_manifest_dir)
    text_b = readme_b.read_text(encoding="utf-8")
    assert "| `bench_run` | 1 | 24.50 | 0 | 0 | 0 | -23.00 |" in text_b
    assert "- None detected." in text_b
