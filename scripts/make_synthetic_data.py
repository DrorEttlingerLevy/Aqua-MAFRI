#!/usr/bin/env python
"""Create a small synthetic dataset to smoke-test the pipeline (no real recordings needed).

    python scripts/make_synthetic_data.py --out data/synthetic
    python scripts/run_pipeline.py --set paths.wav_dir=data/synthetic/raw_wav \
        --set paths.template=data/synthetic/template/bite_template.npy --set paths.output_dir=outputs/synthetic \
        --channels 0 1

Generates: 2-channel 48 kHz WAV segments with pump-like low-frequency noise, broadband
noise and synthetic decaying 4-5 kHz "bites" clustered after each feeding time; a
preprocessed template; a feeding log; and a separate synthetic events table with
plausible feature/label relationships for testing scripts/validate_models.py.
These numbers are NOT the paper's data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SR = 48_000


def bite(rng: np.random.Generator, n: int = 4000) -> np.ndarray:
    t = np.arange(n) / SR
    f = rng.uniform(4300, 4700)
    return (np.sin(2 * np.pi * f * t) * np.exp(-t / 0.012) * (1 + 0.1 * rng.standard_normal(n))).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--segments", type=int, default=4)
    ap.add_argument("--segment-minutes", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "raw_wav").mkdir(parents=True, exist_ok=True)
    (out / "template").mkdir(parents=True, exist_ok=True)

    start = datetime(2024, 11, 3, 7, 50, 0)
    seg_n = int(args.segment_minutes * 60 * SR)
    feed_times = [start + timedelta(minutes=12), start + timedelta(minutes=31)]
    total_n = args.segments * seg_n
    t_all = np.arange(total_n) / SR

    channels = []
    for ch in range(2):
        x = 0.02 * rng.standard_normal(total_n).astype(np.float32)
        x += 0.05 * np.sin(2 * np.pi * 120 * t_all).astype(np.float32)  # pump hum
        for k, ft in enumerate(feed_times):
            t0 = (ft - start).total_seconds()
            n_bites = 300 if k == 0 else 180
            for s in rng.uniform(t0, t0 + 6 * 60, n_bites):
                i = int(s * SR)
                b = bite(rng) * rng.uniform(0.3, 0.6)
                x[i : i + b.size] += b[: max(0, total_n - i)]
        for s in rng.uniform(0, total_n / SR, 40):  # sparse background bites
            i = int(s * SR)
            b = bite(rng) * 0.3
            x[i : i + b.size] += b[: max(0, total_n - i)]
        channels.append(x)
    data = np.stack(channels, axis=1)

    for k in range(args.segments):
        name = (start + timedelta(minutes=k * args.segment_minutes)).strftime("%Y%m%d%H%M%S")
        sf.write(out / "raw_wav" / f"{name}.wav", data[k * seg_n : (k + 1) * seg_n], SR, subtype="FLOAT")

    template = np.zeros(SR // 8, dtype=np.float32)
    template[1000 : 1000 + 4000] = bite(rng)
    np.save(out / "template" / "bite_template.npy", template)

    pd.DataFrame({"timestamp": feed_times, "tank": ["1", "1"]}).to_csv(out / "feeding_log.csv", index=False)

    # Synthetic event table for the validation step only.
    n = 300
    day = rng.integers(0, 19, n)
    slot = rng.choice([8.0, 12.5, 16.5], n, p=[0.45, 0.3, 0.25])
    since = np.where(slot == 8.0, rng.normal(940, 30, n), np.where(slot == 12.5, 270, 240) + rng.normal(0, 10, n))
    label = np.clip(0.25 + 0.0007 * since - 0.01 * (slot - 8) + rng.normal(0, 0.05, n), 0, 1)
    pd.DataFrame({
        "channel": rng.integers(0, 6, n), "label_raw": label * (200 + 20 * day), "label_norm": label,
        "age_days": day + rng.uniform(0, 0.1, n), "time_of_day_h": slot + rng.normal(0, 0.1, n),
        "time_since_prev_min": since,
    }).to_csv(out / "synthetic_events.csv", index=False)
    print(f"Synthetic dataset written to {out}")


if __name__ == "__main__":
    main()
