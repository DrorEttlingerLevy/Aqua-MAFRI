"""Sliding-window feeding intensity (paper Eq. 4) and per-event labels (Sec. 2.5)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def sliding_window_count(
    values: np.ndarray,
    rate_hz: float,
    window_minutes: float = 10.0,
    step_seconds: float = 6.0,
    threshold: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Count samples above ``threshold`` in each sliding window (Eq. 4).

    Returns ``(end_index, counts)``: for each window, the (exclusive) end sample index in
    ``values`` and the number of samples with ``value > threshold``. Windows are
    timestamped at their end so the label at time t summarises the preceding window.
    """
    values = np.asarray(values)
    window = int(round(window_minutes * 60 * rate_hz))
    step = max(1, int(round(step_seconds * rate_hz)))
    if window <= 0 or values.size < window:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    above = np.concatenate([[0], np.cumsum(values > threshold, dtype=np.int64)])
    starts = np.arange(0, values.size - window + 1, step, dtype=np.int64)
    ends = starts + window
    return ends, above[ends] - above[starts]


def intensity_series(
    mf48: pd.DataFrame,
    rate_hz: float,
    window_minutes: float,
    step_seconds: float,
    threshold: float,
) -> pd.DataFrame:
    """Sliding-window intensity for one channel.

    ``mf48`` has columns ``timestamp`` and ``mf`` (the block-averaged matched-filter output),
    possibly made of several recording segments with gaps between them. Windows never span
    a gap: each contiguous segment is processed on its own.
    """
    if mf48.empty:
        return pd.DataFrame(columns=["timestamp", "intensity"])
    mf48 = mf48.sort_values("timestamp").reset_index(drop=True)
    ts = mf48["timestamp"].to_numpy()
    dt = np.diff(ts).astype("timedelta64[ns]").astype(np.int64) / 1e9
    breaks = np.flatnonzero(dt > 1.5 / rate_hz) + 1
    parts = []
    for seg in np.split(np.arange(len(mf48)), breaks):
        if seg.size == 0:
            continue
        ends, counts = sliding_window_count(
            mf48["mf"].to_numpy()[seg], rate_hz, window_minutes, step_seconds, threshold
        )
        if ends.size:
            parts.append(pd.DataFrame({"timestamp": ts[seg][ends - 1], "intensity": counts}))
    if not parts:
        return pd.DataFrame(columns=["timestamp", "intensity"])
    return pd.concat(parts, ignore_index=True)


def event_labels(
    intensity: pd.DataFrame,
    feedings: pd.Series,
    before_minutes: float,
    after_minutes: float,
    experiment_start: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Build one row per logged feeding for one channel.

    Label = peak intensity in ``[t - before, t + after]``. Explanatory variables follow
    Sec. 2.5: fish age (days since experiment start), time of day (decimal hours) and
    time since the previous feeding (minutes). ``label_norm`` divides each label by the
    maximum label of the same calendar day.
    """
    feedings = pd.Series(pd.to_datetime(feedings)).sort_values().reset_index(drop=True)
    if experiment_start is None:
        experiment_start = feedings.iloc[0].normalize()
    rows = []
    prev = None
    ts = pd.to_datetime(intensity["timestamp"])
    for t in feedings:
        mask = (ts >= t - pd.Timedelta(minutes=before_minutes)) & (ts <= t + pd.Timedelta(minutes=after_minutes))
        if mask.any():
            sub = intensity.loc[mask.to_numpy()]
            peak_idx = sub["intensity"].to_numpy().argmax()
            rows.append(
                {
                    "feeding_time": t,
                    "peak_time": pd.Timestamp(sub["timestamp"].iloc[peak_idx]),
                    "label_raw": float(sub["intensity"].iloc[peak_idx]),
                    "age_days": (t - experiment_start).total_seconds() / 86400.0,
                    "time_of_day_h": t.hour + t.minute / 60.0 + t.second / 3600.0,
                    "time_since_prev_min": (t - prev).total_seconds() / 60.0 if prev is not None else np.nan,
                }
            )
        prev = t
    events = pd.DataFrame(rows)
    if events.empty:
        return events
    day = events["feeding_time"].dt.normalize()
    day_max = events.groupby(day)["label_raw"].transform("max").replace(0, np.nan)
    events["label_norm"] = events["label_raw"] / day_max
    return events
