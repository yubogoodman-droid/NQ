#!/usr/bin/env python3
"""Synthetic tests for 台股 1h 達發多（不打 Yahoo）。"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tw_1h_daifa import (  # noqa: E402
    bars_to_daily,
    daily_bounds,
    detect_signals,
    draw_trade_png,
    _window_calendar_note,
    filter_entry_dates,
    filter_entry_window,
    simulate,
    summarize_trades,
)
from tw_1h_reclaim import TPE  # noqa: E402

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


def make_df(opens, highs, lows, closes) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame(
        {
            "Open": np.asarray(opens, dtype=float),
            "High": np.asarray(highs, dtype=float),
            "Low": np.asarray(lows, dtype=float),
            "Close": np.asarray(closes, dtype=float),
            "Volume": np.full(n, 1000.0),
        },
        index=session_index(n),
    )


def flat(n: int = 80):
    closes = np.full(n, 100.0)
    opens = closes.copy()
    highs = closes + 0.4
    lows = closes - 0.4
    return opens, highs, lows, closes


def paint_daifa(opens, highs, lows, closes, i: int = 70) -> None:
    """前收在均線下，開盤棒跳空且整根在 MA60 上。"""
    opens[i - 1], highs[i - 1], lows[i - 1], closes[i - 1] = 99.0, 99.2, 96.0, 97.0
    opens[i], highs[i], lows[i], closes[i] = 103.0, 106.0, 104.0, 105.0


def test_opening_gap_stands_on_ma60() -> None:
    opens, highs, lows, closes = flat()
    paint_daifa(opens, highs, lows, closes, 70)
    assert session_index(80)[70].hour == 9
    df = make_df(opens, highs, lows, closes)
    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel)
    assert funnel.get("entry") == 1
    assert len(sigs) == 1
    s = sigs[0]
    assert s.entry_idx == 70
    assert s.entry_price == 105.0
    assert s.bar_low == 104.0
    assert s.prev_high == 99.2
    assert s.prev_close == 97.0
    assert s.bar_low > s.ma60
    assert s.prev_close < s.ma60
    assert s.ma5 > s.ma10 > s.ma20
    assert s.gap_pct > 0


def test_second_bar_of_session_ignored() -> None:
    opens, highs, lows, closes = flat()
    paint_daifa(opens, highs, lows, closes, 71)
    df = make_df(opens, highs, lows, closes)
    assert df.index[71].hour == 10
    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel)
    assert sigs == []
    assert funnel.get("entry", 0) == 0


def test_overlap_is_not_a_gap() -> None:
    opens, highs, lows, closes = flat()
    paint_daifa(opens, highs, lows, closes, 70)
    highs[69] = 104.5  # 前高碰到這根低點 104，缺口補掉
    lows[70] = 104.0
    df = make_df(opens, highs, lows, closes)
    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel)
    assert sigs == []
    assert funnel.get("no_gap", 0) >= 1


def test_wick_through_ma60_rejected() -> None:
    """收盤在 MA60 上，但低點刺破，不算整根站上（達發 9/17 那種）。"""
    opens, highs, lows, closes = flat()
    paint_daifa(opens, highs, lows, closes, 70)
    highs[69] = 98.0
    lows[70] = 99.0  # 跳空仍在，但低點低於 MA60
    df = make_df(opens, highs, lows, closes)
    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel)
    assert sigs == []
    assert funnel.get("not_above_ma60", 0) >= 1


def test_already_above_ma60_rejected() -> None:
    opens, highs, lows, closes = flat()
    opens[69], highs[69], lows[69], closes[69] = 109.0, 110.5, 108.0, 110.0
    opens[70], highs[70], lows[70], closes[70] = 113.0, 116.0, 112.0, 114.0
    df = make_df(opens, highs, lows, closes)
    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel)
    assert sigs == []
    assert funnel.get("prev_above", 0) >= 1


def test_stack_required() -> None:
    opens, highs, lows, closes = flat()
    for j in (66, 67, 68):
        opens[j] = highs[j] = lows[j] = closes[j] = 70.0
        highs[j] = 70.4
        lows[j] = 69.6
    opens[69], highs[69], lows[69], closes[69] = 71.0, 73.0, 70.0, 72.0
    # 收高到整根站上 MA60，但前幾根太弱，MA5 仍低於 MA10。
    opens[70], highs[70], lows[70], closes[70] = 102.0, 112.0, 100.0, 110.0
    df = make_df(opens, highs, lows, closes)
    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel)
    assert sigs == []
    assert funnel.get("no_stack", 0) >= 1


def _fill_after(opens, highs, lows, closes, start: int, px: float) -> None:
    for j in range(start, len(closes)):
        opens[j], highs[j], lows[j], closes[j] = px, px + 1.0, px - 1.0, px


def test_shallow_wick_holds_five_sessions() -> None:
    """開盤低點被刺破，但沒跌到進場價的 10%，繼續抱到第 5 個收盤。"""
    opens, highs, lows, closes = flat(110)
    paint_daifa(opens, highs, lows, closes, 70)
    _fill_after(opens, highs, lows, closes, 71, 110.0)
    lows[71] = 100.0  # 低於開盤低點 104，仍高於 105*0.9
    df = make_df(opens, highs, lows, closes)
    trades = simulate(df, detect_signals(df))
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "time"
    assert abs(t.stop_price - 105.0 * 0.9) < 1e-9
    assert t.pnl_points > 0
    after = [i for i, ts in enumerate(df.index) if i > t.entry_idx and ts.hour == 13]
    assert t.exit_idx == after[4]
    assert df.index[t.exit_idx].hour == 13


def test_ten_percent_stop() -> None:
    opens, highs, lows, closes = flat(110)
    paint_daifa(opens, highs, lows, closes, 70)
    _fill_after(opens, highs, lows, closes, 71, 110.0)
    lows[71] = 90.0  # 105 * 0.9 = 94.5
    df = make_df(opens, highs, lows, closes)
    trades = simulate(df, detect_signals(df))
    assert trades[0].exit_reason == "stop"
    assert abs(trades[0].exit_price - 94.5) < 1e-9
    assert trades[0].pnl_points < 0


def test_daily_bounds_keeps_entry_day() -> None:
    idx = pd.date_range("2026-01-05 09:00", periods=100, freq="B", tz=TPE)
    daily = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.5, "Volume": 100.0},
        index=idx,
    )
    entry = idx[80]
    exit_ = idx[84]
    bounds = daily_bounds(daily, entry, exit_, left=64, right=10)
    assert bounds is not None
    start, end, entry_i, exit_i = bounds
    assert entry_i == 80
    assert exit_i == 84
    assert start == 16
    assert end == 94
    assert daily_bounds(daily.iloc[0:0], entry, exit_) is None


def test_bars_to_daily_collapses_session() -> None:
    opens, highs, lows, closes = flat(10)
    df = make_df(opens, highs, lows, closes)
    daily = bars_to_daily(df)
    assert len(daily) == 2
    assert float(daily["High"].iloc[0]) >= float(df["High"].iloc[:5].max()) - 1e-9
    assert float(daily["Close"].iloc[0]) == float(df["Close"].iloc[4])


def test_draw_includes_daily_panel(tmp_path=None) -> None:
    opens, highs, lows, closes = flat(110)
    paint_daifa(opens, highs, lows, closes, 70)
    _fill_after(opens, highs, lows, closes, 71, 110.0)
    df = make_df(opens, highs, lows, closes)
    trades = simulate(df, detect_signals(df))
    assert trades and trades[0].exit_reason == "time"
    daily = bars_to_daily(df)
    out = Path("/tmp/daifa_daily_panel.png")
    draw_trade_png(df, trades[0], out, 1, title_extra="測試", daily=daily)
    assert out.exists() and out.stat().st_size > 1000


def test_filter_entry_dates() -> None:
    opens, highs, lows, closes = flat(110)
    paint_daifa(opens, highs, lows, closes, 70)
    _fill_after(opens, highs, lows, closes, 71, 110.0)
    df = make_df(opens, highs, lows, closes)
    sigs = detect_signals(df)
    assert sigs
    day = df.index[sigs[0].entry_idx].date().isoformat()
    assert filter_entry_dates(df, sigs, day, day) == sigs
    assert filter_entry_dates(df, sigs, "2099-01-01", "2099-01-02") == []


def test_window_calendar_note() -> None:
    note = _window_calendar_note(
        ["2026-11-06", "2026-11-09"],
        "2026-11-06",
        "2026-11-09",
    )
    assert "2026-11-06、2026-11-09" in note
    assert "週末略過：11/7、11/8" in note
    assert "沒有正規盤棒" not in note
    closed = _window_calendar_note(["2026-11-06"], "2026-11-06", "2026-11-09")
    assert "平日但沒有正規盤棒，略過：11/9" in closed


def test_filter_and_summary() -> None:
    opens, highs, lows, closes = flat()
    paint_daifa(opens, highs, lows, closes, 70)
    df = make_df(opens, highs, lows, closes)
    sigs = detect_signals(df)
    assert len(filter_entry_window(df, sigs, 14)) == 1
    assert filter_entry_window(df, sigs, 0) == list(sigs)
    stats = summarize_trades([])
    assert stats["count"] == 0
    assert stats["win_rate"] == 0.0


def main() -> int:
    test_opening_gap_stands_on_ma60()
    test_second_bar_of_session_ignored()
    test_overlap_is_not_a_gap()
    test_wick_through_ma60_rejected()
    test_already_above_ma60_rejected()
    test_stack_required()
    test_shallow_wick_holds_five_sessions()
    test_ten_percent_stop()
    test_daily_bounds_keeps_entry_day()
    test_bars_to_daily_collapses_session()
    test_draw_includes_daily_panel()
    test_filter_entry_dates()
    test_window_calendar_note()
    test_filter_and_summary()
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
