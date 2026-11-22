"""Backward-compatible re-export shim for shared USRP GRC runner."""

import common.runner as _common_runner
from common.runner import (
    EXIT_CLI_ERROR,
    EXIT_OK,
    EXIT_QC_FAILED,
    EXIT_UHD_ERROR,
    USBDEVFS_RESET,
    USRP_VENDOR_IDS,
    CaptureRunResult,
    extract_serial_from_usrp_args,
    reset_usrp_usb,
    run_capture_subprocess,
    run_grc_capture,
)


def run_grc_capture_with_retry(*args, **kwargs):
    """Delegate to common.runner while honoring local monkeypatches thread-safely."""
    kwargs.setdefault("capture_fn", run_grc_capture)
    kwargs.setdefault("reset_fn", reset_usrp_usb)
    return _common_runner.run_grc_capture_with_retry(*args, **kwargs)


__all__ = [
    "CaptureRunResult",
    "EXIT_CLI_ERROR",
    "EXIT_OK",
    "EXIT_QC_FAILED",
    "EXIT_UHD_ERROR",
    "USBDEVFS_RESET",
    "USRP_VENDOR_IDS",
    "extract_serial_from_usrp_args",
    "reset_usrp_usb",
    "run_capture_subprocess",
    "run_grc_capture",
    "run_grc_capture_with_retry",
]
