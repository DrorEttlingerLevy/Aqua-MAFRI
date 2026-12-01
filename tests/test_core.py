import numpy as np
import pandas as pd

from aqua_mafri.config import apply_overrides
from aqua_mafri.intensity import event_labels, intensity_series, sliding_window_count
from aqua_mafri.matched_filter import block_average, matched_filter
from aqua_mafri.preprocessing import high_pass_filter


def test_matched_filter_peaks_at_template_end():
    rng = np.random.default_rng(0)
    template = np.hanning(30).astype(np.float32)
    y = 0.1 * rng.standard_normal(200).astype(np.float32)
    y[80:110] += template
    out = matched_filter(y, template)
    assert out.size == y.size
    assert abs(int(out.argmax()) - (80 + template.size - 1)) <= 1


def test_matched_filter_energy_normalised():
    t = np.array([0.0, 1.0, -1.0, 0.5], dtype=np.float32)
    y = np.concatenate([np.zeros(10), t, np.zeros(10)]).astype(np.float32)
    assert np.isclose(matched_filter(y, t).max(), 1.0, atol=1e-5)


def test_high_pass_removes_low_frequency():
    sr = 48_000
    t = np.arange(sr) / sr
    low = np.sin(2 * np.pi * 200 * t)
    high = np.sin(2 * np.pi * 5000 * t)
    out = high_pass_filter(low + high, sr)
    assert np.std(out[1000:-1000] - high[1000:-1000]) < 0.05


def test_block_average():
    assert np.allclose(block_average(np.arange(10), 4), [1.5, 5.5])


def test_sliding_window_count():
    v = np.zeros(100)
    v[10:20] = 1.0
    ends, counts = sliding_window_count(v, rate_hz=1.0, window_minutes=20 / 60, step_seconds=10, threshold=0.5)
    assert list(ends) == [20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert counts[0] == 10 and counts[1] == 10 and counts[2] == 0


def test_intensity_series_splits_on_gaps():
    ts = list(pd.date_range("2024-01-01", periods=100, freq="1s")) + list(
        pd.date_range("2024-01-01 01:00", periods=100, freq="1s"))
    df = pd.DataFrame({"timestamp": ts, "mf": np.ones(200)})
    out = intensity_series(df, 1.0, window_minutes=50 / 60, step_seconds=10, threshold=0.5)
    assert (out["intensity"] == 50).all()
    assert len(out) == 2 * 6


def test_event_labels_features():
    ts = pd.date_range("2024-01-01 07:00", "2024-01-02 18:00", freq="6s")
    inten = pd.DataFrame({"timestamp": ts, "intensity": 1.0})
    feeds = pd.to_datetime(["2024-01-01 08:00", "2024-01-01 12:30", "2024-01-02 08:00"])
    inten.loc[inten["timestamp"] == feeds[0] + pd.Timedelta(minutes=5), "intensity"] = 400
    inten.loc[inten["timestamp"] == feeds[1] + pd.Timedelta(minutes=5), "intensity"] = 200
    ev = event_labels(inten, pd.Series(feeds), 10, 30)
    assert list(ev["label_raw"][:2]) == [400, 200]
    assert np.isclose(ev["label_norm"].iloc[1], 0.5)
    assert np.isclose(ev["time_of_day_h"].iloc[1], 12.5)
    assert np.isclose(ev["time_since_prev_min"].iloc[1], 270)
    assert np.isclose(ev["age_days"].iloc[2], 1 + 8 / 24)


def test_overrides():
    cfg = apply_overrides({"a": {"b": 1}}, ["a.b=0.5", "c.d=[1, 2]"])
    assert cfg == {"a": {"b": 0.5}, "c": {"d": [1, 2]}}
