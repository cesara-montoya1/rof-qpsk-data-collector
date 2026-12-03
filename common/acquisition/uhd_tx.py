"""Pre-buffered zero-underrun headless USRP transmitter for QPSK and 16-QAM.

Pre-modulates a reference ASCII bitstream (``tx.txt`` or ``tx_csprng.txt``) and
applies circular Root-Raised-Cosine (RRC) pulse shaping once in RAM, then
streams contiguous ``complex64`` slices directly to ``uhd.usrp.MultiUSRP`` with
zero per-chunk allocations or real-time FIR overhead.
"""

from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path
import signal
import sys
import time
from typing import Optional, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def design_rrc_taps(sps: int, beta: float = 0.35, span_symbols: int = 11) -> np.ndarray:
    """Design unit-energy Root-Raised-Cosine (RRC) FIR filter taps.

    Matches ``gnuradio.filter.firdes.root_raised_cosine`` with
    ``ntaps = span_symbols * sps + 1`` (odd symmetric filter).
    """
    if sps < 2:
        raise ValueError(f"sps must be >= 2, got {sps}")
    if not (0.0 < beta <= 1.0):
        raise ValueError(f"beta must be in (0, 1], got {beta}")

    ntaps = span_symbols * sps + 1
    half = ntaps // 2
    t = (np.arange(ntaps, dtype=np.float64) - half) / float(sps)
    h = np.empty(ntaps, dtype=np.float64)

    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 - beta + (4.0 * beta / math.pi)
        elif abs(abs(4.0 * beta * ti) - 1.0) < 1e-10:
            h[idx] = (beta / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * beta))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * beta))
            )
        else:
            num = math.sin(math.pi * ti * (1.0 - beta)) + (
                4.0 * beta * ti * math.cos(math.pi * ti * (1.0 + beta))
            )
            den = math.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[idx] = num / den

    norm = float(np.sqrt(np.sum(h**2)))
    if norm > 0.0:
        h /= norm
    return h


def build_rrc_waveform(
    mod: str,
    tx_ref_path: Path | str,
    samp_sym: int = 4,
    beta: float = 0.35,
    peak_amplitude: float = 0.70,
    differential: bool = False,
) -> np.ndarray:
    """Pre-modulate and circularly RRC-shape a TX bitstream into a ``complex64`` ring buffer.

    Circular convolution ensures zero edge discontinuity when the USRP
    loops continuously from the end of the buffer back to sample 0.
    """
    if mod not in ("qpsk", "16qam"):
        raise ValueError(f"Unsupported modulation: {mod!r} (expected 'qpsk' or '16qam')")
    if samp_sym < 2:
        raise ValueError(f"samp_sym must be >= 2, got {samp_sym}")
    if not (0.0 < peak_amplitude <= 0.99):
        raise ValueError(f"peak_amplitude must be in (0, 0.99], got {peak_amplitude}")

    pkg = "qpsk_src" if mod == "qpsk" else "16qam_src"
    pipeline_mod = importlib.import_module(f"{pkg}.pipeline")
    symbols = np.asarray(
        pipeline_mod.load_tx_reference(tx_ref_path, differential=differential),
        dtype=np.complex128,
    )
    if len(symbols) == 0:
        raise ValueError(f"TX reference file produced 0 symbols: {tx_ref_path}")

    n_samples = len(symbols) * samp_sym
    taps = design_rrc_taps(sps=samp_sym, beta=beta, span_symbols=11)
    if len(taps) > n_samples:
        raise ValueError(
            f"Waveform length ({n_samples} samples) is shorter than RRC filter ({len(taps)} taps)"
        )

    upsampled = np.zeros(n_samples, dtype=np.complex128)
    upsampled[::samp_sym] = symbols

    half = len(taps) // 2
    try:
        from scipy.signal import oaconvolve  # noqa: PLC0415

        padded = np.concatenate((upsampled[-half:], upsampled, upsampled[:half]))
        shaped = oaconvolve(padded, taps, mode="valid")
    except ImportError:
        # Fallback for environments without scipy: exact zero-phase circular FFT convolution
        h_circ = np.zeros(n_samples, dtype=np.float64)
        h_circ[: half + 1] = taps[half:]
        h_circ[-half:] = taps[:half]
        shaped = np.fft.ifft(np.fft.fft(upsampled) * np.fft.fft(h_circ))

    peak = float(max(np.max(np.abs(shaped.real)), np.max(np.abs(shaped.imag))))
    if peak > 0.0:
        shaped = shaped * (peak_amplitude / peak)

    return np.ascontiguousarray(shaped, dtype=np.complex64)


def _inject_send_frames(usrp_args: str, num_send_frames: int = 1024) -> str:
    cleaned = usrp_args.strip()
    if "num_send_frames" in cleaned.lower():
        return cleaned
    if cleaned:
        return f"{cleaned},num_send_frames={num_send_frames}"
    return f"num_send_frames={num_send_frames}"


def run_uhd_tx(
    waveform: np.ndarray,
    *,
    freq_hz: float,
    samp_rate_hz: float,
    gain_db: float,
    antenna: str = "TX/RX",
    bandwidth_hz: Optional[float] = None,
    usrp_args: str = "",
    duration_s: float = 0.0,
    chunk_samples: int = 65536,
) -> None:
    """Stream a pre-computed ``complex64`` waveform continuously to a USRP DAC."""
    import uhd  # noqa: PLC0415

    args_str = _inject_send_frames(usrp_args, num_send_frames=1024)
    usrp = uhd.usrp.MultiUSRP(args_str)
    usrp.set_tx_rate(float(samp_rate_hz), 0)
    usrp.set_tx_freq(uhd.types.TuneRequest(float(freq_hz)), 0)
    usrp.set_tx_gain(float(gain_db), 0)
    usrp.set_tx_antenna(antenna, 0)
    if bandwidth_hz is not None and bandwidth_hz > 0.0:
        usrp.set_tx_bandwidth(float(bandwidth_hz), 0)

    # Wait briefly for TX LO lock
    deadline = time.monotonic() + 1.5
    lo_locked = False
    while time.monotonic() < deadline:
        try:
            lo_locked = bool(usrp.get_tx_sensor("lo_locked", 0).to_bool())
            if lo_locked:
                break
        except Exception:
            break
        time.sleep(0.05)

    actual_rate = float(usrp.get_tx_rate(0))
    actual_freq = float(usrp.get_tx_freq(0))
    actual_gain = float(usrp.get_tx_gain(0))
    print(
        f"[UHD TX READY] rate={actual_rate/1e6:.3f} MS/s | freq={actual_freq/1e6:.3f} MHz | "
        f"gain={actual_gain:.2f} dB | LO={'LOCKED' if lo_locked else 'UNLOCKED'} | "
        f"buf={len(waveform)} samps ({waveform.nbytes/1e6:.1f} MB)",
        flush=True,
    )

    stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
    stream_args.channels = [0]
    tx_streamer = usrp.get_tx_stream(stream_args)

    buf_len = len(waveform)
    chunk = min(int(chunk_samples), buf_len)
    # Extended ring buffer allows zero-copy contiguous views across wrap-around
    ring = np.ascontiguousarray(np.concatenate([waveform, waveform[:chunk]]), dtype=np.complex64)

    stop_requested = False

    def _handle_signal(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_int = signal.signal(signal.SIGINT, _handle_signal)
    prev_term = signal.signal(signal.SIGTERM, _handle_signal)

    md = uhd.types.TXMetadata()
    md.start_of_burst = True
    md.end_of_burst = False
    md.has_time_spec = False

    pos = 0
    t_start = time.monotonic()
    t_end = (t_start + float(duration_s)) if duration_s > 0.0 else None

    try:
        while not stop_requested:
            if t_end is not None and time.monotonic() >= t_end:
                break
            tx_streamer.send(ring[pos : pos + chunk], md)
            md.start_of_burst = False
            pos += chunk
            if pos >= buf_len:
                pos -= buf_len
    finally:
        md.start_of_burst = False
        md.end_of_burst = True
        try:
            tx_streamer.send(np.zeros(0, dtype=np.complex64), md)
        except Exception:
            pass
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        elapsed = time.monotonic() - t_start
        print(f"[UHD TX STOPPED] elapsed={elapsed:.2f} s", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-buffered zero-underrun headless USRP transmitter (QPSK / 16-QAM)."
    )
    parser.add_argument(
        "--mod",
        choices=("qpsk", "16qam"),
        default="qpsk",
        help="Modulation format (default: qpsk).",
    )
    parser.add_argument(
        "--file-tx",
        type=str,
        default=None,
        help="Path to ASCII 0/1 TX bit file (default: <pkg>/data/tx_csprng.txt).",
    )
    parser.add_argument(
        "--freq",
        type=float,
        default=650e6,
        help="RF center frequency in Hz (default: 650e6).",
    )
    parser.add_argument(
        "--max-sample-rate",
        type=float,
        default=50e6,
        help="USRP base sample rate in Hz (default: 50e6).",
    )
    parser.add_argument(
        "--samp-rate-div",
        type=int,
        default=1,
        help="Sample rate divisor (default: 1).",
    )
    parser.add_argument(
        "--samp-sym",
        type=int,
        default=2,
        help="Samples per symbol (default: 2).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.35,
        help="RRC roll-off factor (default: 0.35).",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=55.0,
        help="USRP TX gain in dB (default: 55.0).",
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.70,
        help="Peak baseband I/Q amplitude in (0, 0.99] (default: 0.70).",
    )
    parser.add_argument(
        "--antenna",
        type=str,
        default="TX/RX",
        help="USRP TX antenna port (default: TX/RX).",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=None,
        help="Optional analog TX front-end bandwidth in Hz.",
    )
    parser.add_argument(
        "--args",
        type=str,
        default="",
        help="UHD device args string (e.g. 'serial=327AB2E').",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional transmit duration in seconds (0 = continuous until Ctrl+C).",
    )
    parser.add_argument(
        "--differential",
        action="store_true",
        help="Enable Gray-coded differential encoding with periodic ring-buffer closure.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.samp_rate_div <= 0:
        raise SystemExit("--samp-rate-div must be positive")

    if args.file_tx:
        tx_path = Path(args.file_tx)
    else:
        pkg = "qpsk_src" if args.mod == "qpsk" else "16qam_src"
        tx_path = _REPO_ROOT / pkg / "data" / "tx_csprng.txt"

    samp_rate_hz = float(args.max_sample_rate) / int(args.samp_rate_div)
    t0 = time.monotonic()
    waveform = build_rrc_waveform(
        mod=args.mod,
        tx_ref_path=tx_path,
        samp_sym=int(args.samp_sym),
        beta=float(args.beta),
        peak_amplitude=float(args.amplitude),
        differential=bool(args.differential),
    )
    bps = 2 if args.mod == "qpsk" else 4
    bitrate_mbps = (samp_rate_hz / int(args.samp_sym)) * bps / 1e6
    diff_tag = "on" if args.differential else "off"
    print(
        f"[UHD TX BUILD] mod={args.mod} | diff={diff_tag} | file={tx_path} | rate={samp_rate_hz/1e6:.2f} MS/s | "
        f"sps={args.samp_sym} | bitrate={bitrate_mbps:.2f} Mbps | built in {time.monotonic()-t0:.2f} s",
        flush=True,
    )

    run_uhd_tx(
        waveform,
        freq_hz=float(args.freq),
        samp_rate_hz=samp_rate_hz,
        gain_db=float(args.gain),
        antenna=args.antenna,
        bandwidth_hz=args.bandwidth,
        usrp_args=args.args,
        duration_s=float(args.duration),
    )


if __name__ == "__main__":
    main()
