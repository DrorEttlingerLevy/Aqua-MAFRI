"""File discovery, WAV reading and feeding-log loading."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import soundfile as sf

LOGGER = logging.getLogger("aqua_mafri")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


def parse_start_time(path: Path, fmt: str) -> datetime:
    try:
        return datetime.strptime(path.stem, fmt)
    except ValueError as exc:
        raise ValueError(
            f"Cannot parse a start time from {path.name!r} with format {fmt!r}. "
            "Rename the file or change audio.filename_format in config.yaml."
        ) from exc


def find_wavs(wav_dir: Path | str, fmt: str) -> List[Tuple[Path, datetime]]:
    """Return ``(path, start_time)`` for every WAV in ``wav_dir``, sorted by start time."""
    wav_dir = Path(wav_dir)
    if not wav_dir.is_dir():
        raise FileNotFoundError(f"WAV directory not found: {wav_dir}")
    files = sorted(p for p in wav_dir.iterdir() if p.suffix.lower() == ".wav")
    if not files:
        raise FileNotFoundError(f"No .wav files in {wav_dir}")
    return sorted(((p, parse_start_time(p, fmt)) for p in files), key=lambda item: item[1])


def read_channel(path: Path, channel: int, block_seconds: float = 60.0) -> Tuple[np.ndarray, int]:
    """Read one channel of a (possibly huge) multichannel WAV without loading all channels at once."""
    with sf.SoundFile(path) as wav:
        if channel >= wav.channels:
            raise ValueError(f"{path.name} has {wav.channels} channels; channel {channel} requested")
        sr = wav.samplerate
        out = np.empty(wav.frames, dtype=np.float32)
        block = max(1, int(block_seconds * sr))
        pos = 0
        for chunk in wav.blocks(blocksize=block, dtype="float32", always_2d=True):
            out[pos : pos + len(chunk)] = chunk[:, channel]
            pos += len(chunk)
    return out[:pos], sr


def load_feeding_log(path: Path | str) -> pd.DataFrame:
    """Feeding log CSV with a ``timestamp`` column and an optional ``tank`` column."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feeding log not found: {path}")
    df = pd.read_csv(path)
    if "timestamp" not in df.columns:
        raise ValueError(f"{path} needs a 'timestamp' column")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if "tank" in df.columns:
        df["tank"] = df["tank"].astype(str)
    return df.sort_values("timestamp").reset_index(drop=True)


def channel_to_tank(cfg: dict) -> dict:
    return {int(ch): str(tank) for tank, chans in (cfg.get("tanks") or {}).items() for ch in chans}
