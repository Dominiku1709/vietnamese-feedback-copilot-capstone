import pandas as pd

from src.alerts import spikes


def test_spike_after_stable_history():
    s = pd.Series([2, 3, 2, 3, 2, 3, 2, 3, 12, 3])
    out = spikes(s, window=8, k=2.0, min_count=3)
    assert out.alert.tolist() == [False] * 8 + [True, False]


def test_no_alert_without_full_history_or_below_min_count():
    assert not spikes(pd.Series([0, 9, 0]), window=8, k=2.0, min_count=3).alert.any()
    assert not spikes(pd.Series([0] * 8 + [2]), window=8, k=2.0, min_count=3).alert.any()  # 2 < min_count
