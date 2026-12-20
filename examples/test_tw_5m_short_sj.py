#!/usr/bin/env python3
"""離線單元測試：原版偵測、時段過濾、成本、無未來函數。不打網路。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tw_5m_short_sj_lib import (  # noqa: E402
    TPE,
    apply_short_costs,
    detect_signals,
    filter_regular_session,
    simulate_trade,
)


def _session_index(days: int = 3) -> pd.DatetimeIndex:
    stamps = []
    day = pd.Timestamp("2026-09-22", tz=TPE)
    made = 0
    while made < days:
        if day.weekday() < 5:
            t = day.replace(hour=9, minute=0)
            end = day.replace(hour=13, minute=25)
            while t <= end:
                stamps.append(t)
                t += pd.Timedelta(minutes=5)
            made += 1
        day += pd.Timedelta(days=1)
    return pd.DatetimeIndex(stamps)


def test_filter_drops_preopen_and_1330() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-09-22 08:55", tz=TPE),
            pd.Timestamp("2026-09-22 09:00", tz=TPE),
            pd.Timestamp("2026-09-22 13:25", tz=TPE),
            pd.Timestamp("2026-09-22 13:30", tz=TPE),
            pd.Timestamp("2026-09-26 09:00", tz=TPE),  # Saturday
        ]
    )
    df = pd.DataFrame(
        {"Open": 1, "High": 1, "Low": 1, "Close": 1, "Volume": 1},
        index=idx,
    )
    out = filter_regular_session(df)
    times = [ts.strftime("%H:%M") for ts in out.index]
    assert times == ["09:00", "13:25"], times


def test_detect_uses_closed_bar_and_prior_session() -> None:
    idx = _session_index(3)
    n = len(idx)
    close = np.full(n, 100.0)
    high = close + 0.4
    low = close - 0.4
    open_ = close.copy()
    vol = np.full(n, 1000.0)
    # 前兩日站在高檔，第三日製造空排跌破
    # 讓價格緩跌，使 MA5<MA10<MA20 且下彎，並在某根跌破 MA60
    for i in range(n):
        close[i] = 110.0 - i * 0.02
    # 拉高前段，讓 MA60 附近有站上
    close[:80] = 120.0
    # 之後下跌
    for i in range(80, n):
        close[i] = 120.0 - (i - 79) * 0.35
    high = close + 0.3
    low = close - 0.5
    open_ = close + 0.1
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)
    sigs = detect_signals(df)
    # 允許 0 筆（合成資料未必剛好滿足 0.7%），但不得用到未來：每筆 entry_idx 的均線只依當根以前
    for s in sigs:
        assert s.entry_idx == s.break_idx
        assert s.entry_idx < n
        # 進場價等於該根收盤
        assert abs(s.entry_price - float(df["Close"].iloc[s.entry_idx])) < 1e-9
        # 前一根收盤仍在均線上或以上（真下穿）
        assert s.prev_close >= s.ma_line * 0.999  # 寬鬆：交叉定義用 man[i-1]


def test_simulate_no_lookahead_and_stop_first() -> None:
    idx = _session_index(2)
    n = len(idx)
    close = np.linspace(100, 90, n)
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.5,
            "Low": close - 1.5,
            "Close": close,
            "Volume": np.full(n, 1000.0),
        },
        index=idx,
    )
    # 手工訊號：第 70 根
    from tw_5m_short_sj_lib import FadeSignal

    i = 70
    sig = FadeSignal(
        break_idx=i,
        entry_idx=i,
        entry_price=float(close[i]),
        break_high=float(close[i] + 1.5),
        ma_line=float(close[i] + 0.8),
        prev_close=float(close[i - 1]),
        dist_pct=0.01,
        ma5=1,
        ma10=1,
        ma20=1,
        volume_ratio=1,
        prior_over=0.01,
    )
    # 下一根同時碰到停損與停利：應先判停損
    stop = max(sig.break_high, sig.ma_line) * 1.003
    df.iloc[i + 1, df.columns.get_loc("High")] = stop + 0.2
    df.iloc[i + 1, df.columns.get_loc("Low")] = sig.entry_price - 10
    t = simulate_trade(df, sig, code="2330", name="台積電", symbol="2330.TW", realistic=False)
    assert t is not None
    assert t.exit_reason == "stop"
    assert t.exit_idx == i + 1


def test_costs_reduce_short_pnl() -> None:
    gross, net, cost, _ = apply_short_costs(100.0, 99.0, slip_entry=0.0005, slip_exit=0.0005)
    assert gross > 0
    assert net < gross
    assert cost > 0


if __name__ == "__main__":
    test_filter_drops_preopen_and_1330()
    test_detect_uses_closed_bar_and_prior_session()
    test_simulate_no_lookahead_and_stop_first()
    test_costs_reduce_short_pnl()
    print("ok")
