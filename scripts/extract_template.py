#!/usr/bin/env python
"""Cut a single bite from a recording and preprocess it into a matched-filter template (paper App. B).

Find a clean, isolated bite by listening / looking at a spectrogram 5-10 min after a feeding
starts, then run e.g.:

    python scripts/extract_template.py --wav data/raw_wav/20241030085700.wav \
        --channel 0 --start 1234.56 --duration 1.0

The clip is preprocessed exactly like the signal (spectral gating with the segment's first
second as noise reference, then the 2048 Hz high-pass) and saved as .npy, .wav and .png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aqua_mafri.config import add_config_args, config_from_args  # noqa: E402
from aqua_mafri.io import LOGGER, setup_logging  # noqa: E402
from aqua_mafri.preprocessing import preprocess  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--wav", required=True, help="Source recording")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--start", type=float, required=True, help="Clip start in seconds from file start")
    ap.add_argument("--duration", type=float, default=1.0, help="Clip length in seconds (paper: ~1 s)")
    ap.add_argument("--pad", type=float, default=1.0, help="Context (s) on each side, avoids filter edge effects")
    ap.add_argument("--out", default=None, help="Output path (.npy); default: paths.template from config")
    args = ap.parse_args()
    setup_logging()
    cfg = config_from_args(args)

    info = sf.info(args.wav)
    sr = info.samplerate
    noise_n = int(cfg["preprocessing"]["noise_ref_seconds"] * sr)
    noise, _ = sf.read(args.wav, start=0, stop=noise_n, dtype="float32", always_2d=True)

    pad = int(args.pad * sr)
    s0 = int(args.start * sr)
    s1 = s0 + int(args.duration * sr)
    a, b = max(0, s0 - pad), min(info.frames, s1 + pad)
    clip, _ = sf.read(args.wav, start=a, stop=b, dtype="float32", always_2d=True)

    clean = preprocess(clip[:, args.channel], sr, cfg, y_noise=noise[:, args.channel])
    template = clean[s0 - a : s1 - a].astype(np.float32)

    out = Path(args.out or cfg["paths"]["template"]).with_suffix(".npy")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, template)
    sf.write(out.with_suffix(".wav"), template / (np.abs(template).max() or 1.0), sr, subtype="FLOAT")

    spec = np.abs(np.fft.rfft(template)) ** 2
    freqs = np.fft.rfftfreq(template.size, 1 / sr)
    peak_hz = freqs[spec.argmax()]
    centroid_hz = float((freqs * spec).sum() / spec.sum())
    LOGGER.info("Template: %d samples, max-power %.0f Hz, spectral centroid %.0f Hz", template.size, peak_hz, centroid_hz)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(template, lw=0.6, color="#2a7fd4")
    ax.set(xlabel="Sample index (48 kHz)", ylabel="Amplitude", title="Bite template")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=cfg["figures"]["dpi"])
    LOGGER.info("Saved %s (+ .wav, .png)", out)


if __name__ == "__main__":
    main()
