#!/usr/bin/env python
"""Sensitivity of the matched filter to overlapping bites (paper App. C, Figs. C.1-C.2).

Sums 2-8 copies of the bite template with delays of 1-15 ms and reports the ratio of the
peak matched-filter response to that of a single, non-overlapping bite.

    python scripts/overlap_sensitivity.py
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aqua_mafri.config import add_config_args, config_from_args  # noqa: E402
from aqua_mafri.io import LOGGER, setup_logging  # noqa: E402
from aqua_mafri.matched_filter import load_template, matched_filter  # noqa: E402


def overlapped(template: np.ndarray, n: int, delay: int) -> np.ndarray:
    out = np.zeros(template.size + (n - 1) * delay, dtype=np.float32)
    for k in range(n):
        out[k * delay : k * delay + template.size] += template
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--counts", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8])
    ap.add_argument("--delays-ms", type=float, nargs="+", default=[1, 2, 3, 5, 10, 15])
    args = ap.parse_args()
    setup_logging()
    cfg = config_from_args(args)
    sr = cfg["audio"]["sample_rate"]
    t = load_template(cfg["paths"]["template"])
    t = t / np.abs(t).max()
    single = matched_filter(np.pad(t, (0, t.size)), t).max()

    ratio = pd.DataFrame(index=args.counts, columns=args.delays_ms, dtype=float)
    for n in args.counts:
        for d in args.delays_ms:
            sig = overlapped(t, n, int(round(d * sr / 1000)))
            sig = sig / np.abs(sig).max()  # same peak amplitude as the single bite
            ratio.loc[n, d] = matched_filter(np.pad(sig, (0, t.size)), t).max() / single

    out = Path(cfg["paths"]["output_dir"]) / "overlap"
    out.mkdir(parents=True, exist_ok=True)
    ratio.to_csv(out / "overlap_ratio.csv")

    ex = overlapped(t, 3, int(5 * sr / 1000))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(np.arange(ex.size) / sr * 1000, ex, lw=0.5)
    ax.set(xlabel="Time (ms)", ylabel="Amplitude", title="Three bites, 5 ms apart")
    fig.tight_layout()
    fig.savefig(out / "figC1_overlap_example.png", dpi=cfg["figures"]["dpi"])

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ratio.to_numpy(dtype=float), origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(args.delays_ms)), [f"{d:g}" for d in args.delays_ms])
    ax.set_yticks(range(len(args.counts)), args.counts)
    ax.set(xlabel="Delay between templates (ms)", ylabel="Overlapping templates")
    fig.colorbar(im, ax=ax, label="Overlapped / single response ratio")
    fig.tight_layout()
    fig.savefig(out / "figC2_overlap_heatmap.png", dpi=cfg["figures"]["dpi"])
    LOGGER.info("Ratio range %.2f-%.2f; saved to %s", np.nanmin(ratio.values), np.nanmax(ratio.values), out)


if __name__ == "__main__":
    main()
