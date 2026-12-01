"""Matched filter with a single bite template (paper Sec. 2.4, Eq. 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve


def load_template(path: Path | str) -> np.ndarray:
    """Load a *preprocessed* bite template from .npy, .wav/.flac or .parquet (first numeric column)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Template not found: {path}. Create one with scripts/extract_template.py"
        )
    suffix = path.suffix.lower()
    if suffix == ".npy":
        template = np.load(path)
    elif suffix in {".wav", ".flac"}:
        template, _ = sf.read(path, dtype="float32", always_2d=True)
        template = template[:, 0]
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
        cols = df.select_dtypes(include=[np.number]).columns
        if len(cols) == 0:
            raise ValueError(f"No numeric column in {path}")
        template = df[cols[0]].to_numpy()
    else:
        raise ValueError(f"Unsupported template format: {path.suffix}")
    template = np.asarray(template, dtype=np.float32).ravel()
    template = template[np.isfinite(template)]
    if template.size == 0 or not np.any(template):
        raise ValueError(f"Template {path} is empty or all zeros")
    return template


def matched_filter(y: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Energy-normalised matched-filter magnitude ``|y ⋆ template| / ||template||²``.

    Computed as an FFT convolution with the time-reversed template. The output has the
    same length as ``y``; sample ``i`` is the response with the template *ending* at ``i``,
    so a bite starting at ``k`` peaks near ``k + len(template) - 1`` (paper Fig. 4).
    """
    y = np.asarray(y, dtype=np.float32)
    template = np.asarray(template, dtype=np.float32)
    energy = float(np.sum(template.astype(np.float64) ** 2))
    full = fftconvolve(y, template[::-1], mode="full")
    return (np.abs(full[: y.size]) / energy).astype(np.float32)


def block_average(x: np.ndarray, factor: int = 1000) -> np.ndarray:
    """Mean over non-overlapping blocks of ``factor`` samples (48 kHz -> 48 Hz). Trailing samples are dropped."""
    x = np.asarray(x)
    n = (x.size // factor) * factor
    if n == 0:
        return np.empty(0, dtype=np.float32)
    return x[:n].reshape(-1, factor).mean(axis=1, dtype=np.float64).astype(np.float32)
