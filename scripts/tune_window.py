#!/usr/bin/env python
"""ROC-AUC grid search over sliding-window length and matched-filter threshold (paper Fig. 7).

Ground truth comes from the feeding log: a window whose end time falls inside
[t, t + tuning.feeding_duration_minutes] for a logged feeding t is a positive, every other
window a negative. The window count (Eq. 4) is the score.

    python scripts/tune_window.py --channel 0

Writes outputs/tuning/auc_grid_channel_<c>.csv and fig7_auc_grid_channel_<c>.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aqua_mafri.config import add_config_args, config_from_args  # noqa: E402
from aqua_mafri.intensity import intensity_series  # noqa: E402
from aqua_mafri.io import LOGGER, load_feeding_log, setup_logging  # noqa: E402


def labels_for(ts: pd.Series, feedings: pd.Series, duration_min: float) -> np.ndarray:
    ts = ts.to_numpy(dtype="datetime64[ns]")
    feeds = np.sort(feedings.to_numpy(dtype="datetime64[ns]"))
    idx = np.searchsorted(feeds, ts, side="right") - 1
    valid = idx >= 0
    lab = np.zeros(ts.size, dtype=bool)
    lab[valid] = (ts[valid] - feeds[idx[valid]]) <= np.timedelta64(int(duration_min * 60), "s")
    return lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--channel", type=int, default=0)
    args = ap.parse_args()
    setup_logging()
    cfg = config_from_args(args)

    out_dir = Path(cfg["paths"]["output_dir"])
    mf = pd.read_parquet(out_dir / "mf48" / f"channel_{args.channel}.parquet")
    feeds = load_feeding_log(cfg["paths"]["feeding_log"])["timestamp"]
    rate = cfg["audio"]["sample_rate"] / cfg["matched_filter"]["block_average"]
    tu = cfg["tuning"]
    step = cfg["intensity"]["step_seconds"]

    grid = pd.DataFrame(index=tu["window_minutes"], columns=tu["thresholds"], dtype=float)
    for w in tu["window_minutes"]:
        for th in tu["thresholds"]:
            inten = intensity_series(mf, rate, w, step, th)
            if inten.empty:
                continue
            y = labels_for(inten["timestamp"], feeds, tu["feeding_duration_minutes"])
            if y.all() or not y.any():
                continue
            grid.loc[w, th] = roc_auc_score(y, inten["intensity"])
        LOGGER.info("window %s min done", w)

    tdir = out_dir / "tuning"
    tdir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(tdir / f"auc_grid_channel_{args.channel}.csv")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(grid.to_numpy(dtype=float), origin="lower", aspect="auto", cmap="viridis", vmin=0.5, vmax=1)
    ax.set_xticks(range(grid.shape[1]), [f"{t:g}" for t in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"{w:g}" for w in grid.index])
    ax.set(xlabel="Threshold", ylabel="Sliding window length (minutes)")
    fig.colorbar(im, ax=ax, label="AUC")
    fig.tight_layout()
    fig.savefig(tdir / f"fig7_auc_grid_channel_{args.channel}.png", dpi=cfg["figures"]["dpi"])
    best = grid.stack().astype(float).idxmax() if grid.notna().any().any() else None
    LOGGER.info("Best (window, threshold): %s", best)


if __name__ == "__main__":
    main()
