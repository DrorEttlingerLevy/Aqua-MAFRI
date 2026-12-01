#!/usr/bin/env python
"""WAV recordings -> matched-filter response (48 Hz) -> sliding-window feeding intensity, per channel.

    python scripts/run_pipeline.py                       # uses config.yaml
    python scripts/run_pipeline.py --wav-dir data/raw_wav --channels 0 1 --out outputs

Each WAV segment is processed on its own (the paper estimates the noise profile per
~40-min segment): spectral gating -> 2048 Hz high-pass -> matched filter -> mean over
1000-sample blocks. Results per channel:

    outputs/mf48/channel_<c>.parquet       timestamp, mf   (48 Hz matched-filter trace)
    outputs/intensity/channel_<c>.parquet  timestamp, intensity
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aqua_mafri.config import add_config_args, config_from_args  # noqa: E402
from aqua_mafri.intensity import intensity_series  # noqa: E402
from aqua_mafri.io import LOGGER, find_wavs, read_channel, setup_logging  # noqa: E402
from aqua_mafri.matched_filter import block_average, load_template, matched_filter  # noqa: E402
from aqua_mafri.preprocessing import preprocess  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--wav-dir", help="Override paths.wav_dir")
    ap.add_argument("--template", help="Override paths.template")
    ap.add_argument("--out", help="Override paths.output_dir")
    ap.add_argument("--channels", type=int, nargs="+", help="Override audio.channels")
    ap.add_argument("--skip-existing", action="store_true", help="Reuse outputs/mf48 files that already exist")
    args = ap.parse_args()
    setup_logging()
    cfg = config_from_args(args)

    wav_dir = Path(args.wav_dir or cfg["paths"]["wav_dir"])
    out_dir = Path(args.out or cfg["paths"]["output_dir"])
    channels = args.channels or cfg["audio"]["channels"]
    sr_expected = int(cfg["audio"]["sample_rate"])
    factor = int(cfg["matched_filter"]["block_average"])
    rate_hz = sr_expected / factor

    template = load_template(args.template or cfg["paths"]["template"])
    files = find_wavs(wav_dir, cfg["audio"]["filename_format"])
    LOGGER.info("Template: %d samples (%.3f s); %d WAV files; channels %s",
                template.size, template.size / sr_expected, len(files), channels)

    (out_dir / "mf48").mkdir(parents=True, exist_ok=True)
    (out_dir / "intensity").mkdir(parents=True, exist_ok=True)
    it = cfg["intensity"]

    for ch in channels:
        mf_path = out_dir / "mf48" / f"channel_{ch}.parquet"
        if args.skip_existing and mf_path.exists():
            mf48 = pd.read_parquet(mf_path)
            LOGGER.info("Channel %d: reusing %s", ch, mf_path)
        else:
            parts = []
            for i, (path, start) in enumerate(files, 1):
                y, sr = read_channel(path, ch, cfg["audio"]["read_block_seconds"])
                if sr != sr_expected:
                    raise ValueError(f"{path.name}: sample rate {sr}, expected {sr_expected}")
                clean = preprocess(y, sr, cfg)
                reduced = block_average(matched_filter(clean, template), factor)
                stamps = pd.Timestamp(start) + pd.to_timedelta(np.arange(reduced.size) / rate_hz, unit="s")
                parts.append(pd.DataFrame({"timestamp": stamps, "mf": reduced}))
                LOGGER.info("Channel %d: %d/%d %s (max MF %.3f)", ch, i, len(files), path.name,
                            float(reduced.max()) if reduced.size else np.nan)
            mf48 = pd.concat(parts, ignore_index=True)
            mf48.to_parquet(mf_path, index=False)

        inten = intensity_series(mf48, rate_hz, it["window_minutes"], it["step_seconds"], it["threshold"])
        inten.insert(1, "channel", ch)
        inten.to_parquet(out_dir / "intensity" / f"channel_{ch}.parquet", index=False)
        LOGGER.info("Channel %d: %d intensity points saved", ch, len(inten))

    LOGGER.info("Done. Outputs in %s", out_dir)


if __name__ == "__main__":
    main()
