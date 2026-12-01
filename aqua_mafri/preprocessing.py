"""Acoustic preprocessing (paper Sec. 2.3): spectral gating followed by a high-pass filter."""

from __future__ import annotations

import numpy as np
import noisereduce as nr
from scipy import signal


def spectral_gate(
    y: np.ndarray,
    sr: int,
    noise_ref_seconds: float = 1.0,
    stationary: bool = True,
    n_std_thresh: float = 1.5,
    prop_decrease: float = 1.0,
    n_fft: int = 2048,
    hop_length: int = 512,
    y_noise: np.ndarray | None = None,
) -> np.ndarray:
    """Spectral gating noise reduction (Eq. 2).

    The noise profile is estimated from ``y_noise`` or, if not given, from the first
    ``noise_ref_seconds`` of ``y``. STFT bins whose magnitude stays below
    ``n_std_thresh`` standard deviations of the noise profile in their band are suppressed.
    """
    y = np.asarray(y, dtype=np.float32)
    if y_noise is None:
        y_noise = y[: int(round(noise_ref_seconds * sr))]
    out = nr.reduce_noise(
        y=y,
        sr=sr,
        y_noise=y_noise if stationary else None,
        stationary=stationary,
        n_std_thresh_stationary=n_std_thresh,
        prop_decrease=prop_decrease,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    return np.asarray(out, dtype=np.float32)


def high_pass_filter(y: np.ndarray, sr: int = 48_000, cutoff: float = 2048.0, order: int = 5) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter (cutoff 2048 Hz, order 5 in the paper)."""
    sos = signal.butter(order, cutoff, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(y, dtype=np.float64)).astype(np.float32)


def preprocess(y: np.ndarray, sr: int, cfg: dict, y_noise: np.ndarray | None = None) -> np.ndarray:
    """Apply spectral gating then high-pass filtering using the ``preprocessing`` config section."""
    p = cfg["preprocessing"]
    gated = spectral_gate(
        y,
        sr,
        noise_ref_seconds=p["noise_ref_seconds"],
        stationary=p["stationary"],
        n_std_thresh=p["n_std_thresh"],
        prop_decrease=p["prop_decrease"],
        n_fft=p["n_fft"],
        hop_length=p["hop_length"],
        y_noise=y_noise,
    )
    return high_pass_filter(gated, sr=sr, cutoff=p["highpass_hz"], order=p["highpass_order"])
