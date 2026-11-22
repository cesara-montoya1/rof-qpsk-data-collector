"""Shared acquisition naming, burst quality-control, and campaign utilities."""

from .campaign import (
    AUTO_INVENTORY_END,
    AUTO_INVENTORY_START,
    CAMPAIGN_SCHEMA_VERSION,
    DEFAULT_CAMPAIGN_FILENAME,
    CampaignConfig,
    ExperimentMeta,
    OpticalBenchConfig,
    RfUsrpConfig,
    TxReferenceConfig,
    append_capture_jsonl,
    compute_file_sha256,
    get_git_provenance,
    init_campaign_toml,
    load_campaign_config,
    sync_campaign_readme,
    write_campaign_snapshot,
)
from .naming import build_capture_filepath, format_p_float
from .qc import compute_burst_qc, evaluate_qc_thresholds

__all__ = [
    "AUTO_INVENTORY_END",
    "AUTO_INVENTORY_START",
    "CAMPAIGN_SCHEMA_VERSION",
    "CampaignConfig",
    "DEFAULT_CAMPAIGN_FILENAME",
    "ExperimentMeta",
    "OpticalBenchConfig",
    "RfUsrpConfig",
    "TxReferenceConfig",
    "append_capture_jsonl",
    "build_capture_filepath",
    "compute_burst_qc",
    "compute_file_sha256",
    "evaluate_qc_thresholds",
    "format_p_float",
    "get_git_provenance",
    "init_campaign_toml",
    "load_campaign_config",
    "sync_campaign_readme",
    "write_campaign_snapshot",
]
