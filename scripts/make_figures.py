#!/usr/bin/env python
"""Reproduce the paper's figures from pipeline outputs.

    python scripts/make_figures.py                         # all figures that have inputs
    python scripts/make_figures.py --only fig8 fig9 --channel 0 --day 2024-11-03

Figures (saved to outputs/figures/):
  fig3a   bite template waveform                        needs paths.template
  fig5    Mel spectrogram before / after preprocessing   needs --wav (one segment)
  fig6c   40-min matched-filter zoom with threshold      needs outputs/mf48
  fig8    multi-day intensity + logged feedings          needs outputs/intensity + feeding log
  fig9    single-day intensity                           needs outputs/intensity + feeding log
  fig10   normalised label by time-of-day category       needs outputs/events.csv
  fig11   Pearson correlation matrix                     needs outputs/events.csv
  figA1   distributions of label and variables           needs outputs/events.csv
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
from aqua_mafri.io import LOGGER, load_feeding_log, read_channel, setup_logging  # noqa: E402
from aqua_mafri.matched_filter import load_template  # noqa: E402
from aqua_mafri.preprocessing import preprocess  # noqa: E402

ALL = ["fig3a", "fig5", "fig6c", "fig8", "fig9", "fig10", "fig11", "figA1"]


def _save(fig, out: Path, name: str, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=dpi)
    plt.close(fig)
    LOGGER.info("Saved %s", out / f"{name}.png")


def fig3a(cfg, args, out, dpi):
    t = load_template(cfg["paths"]["template"])
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(t, lw=0.6, color="#4bb3e6", label="Bite waveform template")
    ax.set(xlabel="Sample index", ylabel="Amplitude")
    ax.legend(loc="upper right")
    _save(fig, out, "fig3a_template", dpi)


def fig5(cfg, args, out, dpi):
    if not args.wav:
        raise FileNotFoundError("fig5 needs --wav <segment.wav>")
    import librosa
    import librosa.display

    y, sr = read_channel(Path(args.wav), args.channel)
    clean = preprocess(y, sr, cfg)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, sig, title in zip(axes, (y, clean), ("Before preprocessing", "After spectral gating + high-pass")):
        S = librosa.feature.melspectrogram(y=sig, sr=sr, n_fft=2048, hop_length=512, fmax=17000)
        img = librosa.display.specshow(librosa.power_to_db(S, ref=np.max), sr=sr, hop_length=512,
                                       x_axis="time", y_axis="mel", fmax=17000, ax=ax, cmap="magma")
        ax.set_title(title)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
    _save(fig, out, "fig5_mel_spectrograms", dpi)


def fig6c(cfg, args, out, dpi):
    mf = pd.read_parquet(Path(cfg["paths"]["output_dir"]) / "mf48" / f"channel_{args.channel}.parquet")
    if args.start:
        t0 = pd.Timestamp(args.start)
    else:
        t0 = mf.loc[mf["mf"].idxmax(), "timestamp"] - pd.Timedelta(minutes=20)
    seg = mf[(mf["timestamp"] >= t0) & (mf["timestamp"] < t0 + pd.Timedelta(minutes=40))]
    minutes = (seg["timestamp"] - t0).dt.total_seconds() / 60
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(minutes, seg["mf"], lw=0.6, color="#2b3a8f")
    ax.axhline(cfg["intensity"]["threshold"], color="#d62728", ls="--", label=f"{cfg['intensity']['threshold']} threshold")
    ax.set(xlabel="Time (min)", ylabel="Matched-filter output")
    ax.legend()
    _save(fig, out, "fig6c_mf_zoom", dpi)


def _intensity_and_log(cfg, args):
    inten = pd.read_parquet(Path(cfg["paths"]["output_dir"]) / "intensity" / f"channel_{args.channel}.parquet")
    try:
        log = load_feeding_log(cfg["paths"]["feeding_log"])["timestamp"]
    except FileNotFoundError:
        log = pd.Series([], dtype="datetime64[ns]")
    return inten, log


def fig8(cfg, args, out, dpi):
    inten, log = _intensity_and_log(cfg, args)
    t0 = inten["timestamp"].min()
    days = (inten["timestamp"] - t0).dt.total_seconds() / 86400
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(days, inten["intensity"], lw=0.7, color="#2b3a8f")
    for t in log[(log >= t0) & (log <= inten["timestamp"].max())]:
        ax.axvline((t - t0).total_seconds() / 86400, color="#d62728", ls="--", lw=0.8)
    ax.set(xlabel="Time (d)", ylabel="Feeding intensity label")
    _save(fig, out, "fig8_multi_day", dpi)


def fig9(cfg, args, out, dpi):
    inten, log = _intensity_and_log(cfg, args)
    day = pd.Timestamp(args.day) if args.day else inten["timestamp"].dt.normalize().mode().iloc[0]
    m = (inten["timestamp"] >= day) & (inten["timestamp"] < day + pd.Timedelta(days=1))
    sub = inten[m]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sub["timestamp"], sub["intensity"], lw=0.8, color="#2b3a8f")
    for t in log[(log >= day) & (log < day + pd.Timedelta(days=1))]:
        ax.axvline(t, color="#d62728", ls="--", lw=0.9)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    ax.set(xlabel="Time (HH:MM)", ylabel="Feeding intensity label", title=day.strftime("%Y-%m-%d"))
    _save(fig, out, "fig9_single_day", dpi)


def _events(cfg):
    return pd.read_csv(Path(cfg["paths"]["output_dir"]) / "events.csv", parse_dates=["feeding_time"])


def fig10(cfg, args, out, dpi):
    ev = _events(cfg)
    cats = pd.cut(ev["time_of_day_h"], bins=[6, 10, 14, 18], labels=["Morning", "Noon", "Evening"], right=False)
    g = ev.groupby(cats, observed=False)["label_norm"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(g.index.astype(str), g["mean"], yerr=g["std"], capsize=8, color=["#1f6fb4", "#e4560f", "#238a45"])
    ax.set(ylim=(0, 1.1), xlabel="Time during the day", ylabel="Normalised feeding intensity label")
    ax.grid(axis="y", ls="--", alpha=0.4)
    _save(fig, out, "fig10_time_of_day", dpi)
    LOGGER.info("Time-of-day means:\n%s", g.round(2))


def fig11(cfg, args, out, dpi):
    ev = _events(cfg)
    cols = {"label_norm": "Normalised feeding\nintensity label", "time_since_prev_min": "Time from\nfeeding (min)",
            "age_days": "Fish age (d)", "time_of_day_h": "Time of day (h)"}
    corr = ev[list(cols)].corr().rename(index=cols, columns=cols)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), corr.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(cols)), corr.index)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    _save(fig, out, "fig11_pearson", dpi)


def figA1(cfg, args, out, dpi):
    ev = _events(cfg)
    spec = [("label_norm", "Normalised feeding intensity label", "#1f8aa6"),
            ("time_since_prev_min", "Time from feeding (min)", "#d62728"),
            ("time_of_day_h", "Time of day (h)", "#7b3fa0"),
            ("age_days", "Fish age (d)", "#e8b50c")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (col, label, color), tag in zip(axes.ravel(), spec, "abcd"):
        ax.hist(ev[col].dropna(), bins=30, color=color, edgecolor="black", lw=0.4)
        ax.set(xlabel=label, ylabel="Frequency")
        ax.set_title(f"({tag})", loc="right")
    _save(fig, out, "figA1_distributions", dpi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--only", nargs="+", choices=ALL, default=ALL)
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--day", help="Day for fig9 (YYYY-MM-DD)")
    ap.add_argument("--start", help="Start timestamp for the fig6c 40-min window")
    ap.add_argument("--wav", help="Segment WAV for fig5")
    args = ap.parse_args()
    setup_logging()
    cfg = config_from_args(args)
    out = Path(cfg["paths"]["output_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    dpi = cfg["figures"]["dpi"]
    for name in args.only:
        try:
            globals()[name](cfg, args, out, dpi)
        except FileNotFoundError as exc:
            LOGGER.warning("Skipping %s: %s", name, exc)


if __name__ == "__main__":
    main()
