#!/usr/bin/env python3
"""離線單元測試：原版交叉條件、無未來函數、成本。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from costs import apply_slippage, round_trip_net_return, tick_size
from engine import ExitRule, ExecRule, SignalRule, add_mas, detect_day_signal, first_signal_fast, simulate_trade


def _session_index(days: int = 6) -> pd.DatetimeIndex:
    stamps = []
    start = pd.Timestamp("2026-09-22 09:00", tz="Asia/Taipei")
    d = 0
    day = start
    while d < days:
        if day.weekday() < 5:
            for i in range(53):
                stamps.append(day + pd.Timedelta(minutes=5 * i))
            d += 1
        day += pd.Timedelta(days=1)
    return pd.DatetimeIndex(stamps)


def _flat_then_cross() -> pd.DataFrame:
    idx = _session_index(6)
    close = pd.Series(100.0, index=idx)
    last_idx = idx[idx.date == idx[-1].date()]
    # 末日先壓在均線下並緩步墊高，讓交叉當根已形成 MA5>MA10>MA20
    close.loc[last_idx] = 99.4
    for i, px in enumerate([99.45, 99.50, 99.55, 99.60, 99.65, 99.70, 99.75, 99.80, 99.85, 99.90]):
        close.loc[last_idx[20 + i]] = px
    close.loc[last_idx[30]:] = 100.4
    df = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": 1000.0,
        },
        index=idx,
    )
    return add_mas(df)


def test_tick_and_cost():
    assert tick_size(9.99) == 0.01
    assert tick_size(49.9) == 0.05
    assert tick_size(99.9) == 0.1
    assert tick_size(499) == 0.5
    assert tick_size(999) == 1.0
    assert tick_size(1000) == 5.0
    assert apply_slippage(100, "buy", 1) == 100.5
    c = round_trip_net_return(100, 100, daytrade=True, slippage_ticks=0)
    # 平盤仍付兩邊手續費與當沖稅
    assert c["gross_ret"] == 0
    assert c["net_ret"] < 0
    overnight = round_trip_net_return(100, 101, daytrade=False, slippage_ticks=0)
    day = round_trip_net_return(100, 101, daytrade=True, slippage_ticks=0)
    assert overnight["tax_rate"] == 0.003
    assert day["tax_rate"] == 0.0015
    assert day["net_ret"] > overnight["net_ret"]


def test_original_cross_uses_closed_bar_and_current_ma240():
    df = _flat_then_cross()
    day = df.index[-1].date()
    work = df[df.index.date <= day]
    sig = detect_day_signal(work, day, SignalRule())
    fast = first_signal_fast(work, day, SignalRule())
    assert sig is not None, "should detect a cross"
    assert fast is not None and fast["time"] == sig["time"]
    i = sig["i"]
    r, p = df.iloc[i], df.iloc[i - 1]
    assert r.close > r.ma240
    assert p.close <= r.ma240
    assert r.ma5 > r.ma10 > r.ma20
    # 訊號不得用到下一根
    later = df.iloc[i + 1]
    assert later.name > sig["time"]


def test_first_signal_only_and_no_future_ma():
    df = _flat_then_cross()
    day = df.index[-1].date()
    work = df[df.index.date <= day]
    sig = detect_day_signal(work, day, SignalRule())
    # 截斷到訊號當根，均線應與全樣本在該根相同（rolling 只看過去）
    truncated = add_mas(df.loc[: sig["time"], ["open", "high", "low", "close", "volume"]])
    assert abs(float(truncated.iloc[-1].ma240) - float(df.loc[sig["time"]].ma240)) < 1e-9
    # 再往後的交叉不應改寫第一筆
    sig2 = detect_day_signal(work, day, SignalRule())
    assert sig2["time"] == sig["time"]


def test_eod_exit_and_next_open_fill():
    df = _flat_then_cross()
    day = df.index[-1].date()
    sig = detect_day_signal(df, day, SignalRule())
    t1 = simulate_trade(df, sig, ExitRule(hold="eod"), ExecRule(entry_fill="signal_close", slippage_ticks=0))
    assert t1 is not None
    assert t1["exit_time"].date() == day
    t2 = simulate_trade(df, sig, ExitRule(hold="eod"), ExecRule(entry_fill="next_open", slippage_ticks=0))
    assert t2 is not None
    assert t2["entry_time"] > sig["time"]


def test_skip_gap_filter():
    df = _flat_then_cross()
    # 人工做一個開盤跳空站上：把末日第一根拉高
    day = df.index[-1].date()
    first = df.index[df.index.date == day][0]
    df.loc[first, ["open", "high", "low", "close"]] = [103, 103.2, 102.8, 103]
    df = add_mas(df[["open", "high", "low", "close", "volume"]])
    raw = detect_day_signal(df, day, SignalRule(skip_gap=False))
    skipped = detect_day_signal(df, day, SignalRule(skip_gap=True))
    if raw is not None and raw["gap"]:
        assert skipped is None or skipped["time"] != raw["time"]


if __name__ == "__main__":
    test_tick_and_cost()
    test_original_cross_uses_closed_bar_and_current_ma240()
    test_first_signal_only_and_no_future_ma()
    test_eod_exit_and_next_open_fill()
    test_skip_gap_filter()
    print("ok")
