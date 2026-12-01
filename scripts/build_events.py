#!/usr/bin/env python
"""Intensity time series + feeding log -> one row per (channel, feeding event) with label and features.

    python scripts/build_events.py           # writes outputs/events.csv

Columns: channel, tank, feeding_time, peak_time, label_raw, label_norm,
age_days, time_of_day_h, time_since_prev_min.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aqua_mafri.config import add_config_args, config_from_args  # noqa: E402
from aqua_mafri.intensity import event_labels  # noqa: E402
from aqua_mafri.io import LOGGER, channel_to_tank, load_feeding_log, setup_logging  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--feeding-log", help="Override paths.feeding_log")
    ap.add_argument("--out", help="Override paths.output_dir")
    args = ap.parse_args()
    setup_logging()
    cfg = config_from_args(args)

    out_dir = Path(args.out or cfg["paths"]["output_dir"])
    log = load_feeding_log(args.feeding_log or cfg["paths"]["feeding_log"])
    tanks = channel_to_tank(cfg)
    ev = cfg["events"]
    start = pd.Timestamp(ev["experiment_start"]) if ev.get("experiment_start") else log["timestamp"].min().normalize()

    frames = []
    for path in sorted((out_dir / "intensity").glob("channel_*.parquet")):
        inten = pd.read_parquet(path)
        ch = int(path.stem.split("_")[1])
        tank = tanks.get(ch)
        feeds = log
        if "tank" in log.columns and tank is not None:
            feeds = log[log["tank"] == tank]
        events = event_labels(inten, feeds["timestamp"], ev["search_before_minutes"], ev["search_after_minutes"], start)
        if events.empty:
            LOGGER.warning("Channel %d: no feeding events overlap the recording", ch)
            continue
        events.insert(0, "tank", tank)
        events.insert(0, "channel", ch)
        frames.append(events)
        LOGGER.info("Channel %d (tank %s): %d events", ch, tank, len(events))

    if not frames:
        raise SystemExit("No events built. Run scripts/run_pipeline.py first and check the feeding log.")
    events = pd.concat(frames, ignore_index=True)
    events.to_csv(out_dir / "events.csv", index=False)
    LOGGER.info("Saved %d events to %s", len(events), out_dir / "events.csv")


if __name__ == "__main__":
    main()
