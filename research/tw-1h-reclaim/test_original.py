#!/usr/bin/env python3
"""原版寬鬆規則的離線測試，不打網路。"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from costs import apply_costs  # noqa: E402
from original_strategy import detect_signals, loose_params, simulate, sma  # noqa: E402

TPE = ZoneInfo("Asia/Taipei")
HOURS = (9, 10, 11, 12, 13)


def session_index(n: int, start: str = "2026-06-01 09:00") -> pd.DatetimeIndex:
    t0 = pd.Timestamp(start, tz=TPE)
    d = t0.date()
    hi = HOURS.index(t0.hour) if t0.hour in HOURS else 0
    times = []
    while len(times) < n:
        if d.weekday() < 5:
            times.append(datetime(d.year, d.month, d.day, HOURS[hi], 0, tzinfo=TPE))
            hi += 1
            if hi >= len(HOURS):
                hi = 0
                d += timedelta(days=1)
        else:
            d += timedelta(days=1)
            hi = 0
    return pd.DatetimeIndex(times)


def ohlc_from_close(closes, lows=None, highs=None) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    if lows is None:
        lows = closes - 0.4
    if highs is None:
        highs = np.maximum(closes, np.asarray(lows, dtype=float)) + 0.3
    opens = np.concatenate([[closes[0]], closes[:-1]])
    return pd.DataFrame(
        {
            "Open": opens,
            "High": np.asarray(highs, dtype=float),
            "Low": np.asarray(lows, dtype=float),
            "Close": closes,
            "Volume": np.full(n, 1000.0),
        },
        index=session_index(n),
    )


def test_sma() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=float)
    ma = sma(x, 3)
    assert np.isnan(ma[1])
    assert abs(ma[2] - 2.0) < 1e-9


def test_loose_wave_allows_fake_stand() -> None:
    warmup = [100.0] * 60
    body = [98.5, 97.8, 97.2, 100.2, 97.0, 96.4, 95.9, 96.2, 96.6]
    lows = [c - 0.3 for c in warmup] + [98.1, 97.4, 96.8, 99.6, 96.6, 96.0, 95.3, 95.8, 96.2]
    reclaim = [101.0]
    df = ohlc_from_close(warmup + body + reclaim, lows=lows + [100.4])
    sigs = detect_signals(df, loose_params())
    assert len(sigs) == 1
    assert sigs[0].wave.fake_stands == 1
    assert sigs[0].wave.bars_below >= 4
    assert sigs[0].entry_price > sigs[0].ma20


def test_stop_before_target_same_bar() -> None:
    warmup = [100.0] * 60
    below = [98.6, 97.8, 96.9, 96.2, 96.0, 96.4, 96.9]
    reclaim = [101.0]
    closes = warmup + below + reclaim + [101.2]
    lows = [c - 0.3 for c in warmup] + [98.2, 97.4, 96.5, 95.8, 95.4, 96.0, 96.5] + [100.4, 90.0]
    highs = [c + 0.3 for c in closes]
    highs[-1] = 130.0
    df = ohlc_from_close(closes, lows=lows, highs=highs)
    sigs = detect_signals(df, loose_params())
    assert len(sigs) == 1
    trades = simulate(df, sigs, loose_params())
    assert trades[0].exit_reason == "stop"


def test_costs_reduce_return() -> None:
    c = apply_costs(100.0, 102.0)
    assert c["gross_pct"] > 0
    assert c["net_pct"] < c["gross_pct"]
    assert c["net_pct"] < c["fee_tax_only_pct"]


if __name__ == "__main__":
    test_sma()
    test_loose_wave_allows_fake_stand()
    test_stop_before_target_same_bar()
    test_costs_reduce_return()
    print("ok")
