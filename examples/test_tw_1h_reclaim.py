#!/usr/bin/env python3
"""Synthetic tests for 台股 1h 破底翻（元晶型，不打 Yahoo）。"""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tw_1h_reclaim import (  # noqa: E402
    TPE,
    TwHit,
    detect_signals,
    drop_skip_dates,
    entry_day_return,
    filter_entry_range,
    filter_entry_window,
    filter_index_return,
    index_return_map,
    loose_params,
    pattern_rejection,
    scan_symbol,
    simulate,
    sma,
    strict_params,
    summarize_hits,
    summarize_trades,
)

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
    df = pd.DataFrame(
        {
            "Open": opens,
            "High": np.asarray(highs, dtype=float),
            "Low": np.asarray(lows, dtype=float),
            "Close": closes,
            "Volume": np.full(n, 1000.0),
        },
        index=session_index(n),
    )
    return df


def valid_closes():
    """60 根在 100 上，7 根跌到 96，再站回 101。"""
    warmup = [100.0] * 60
    below = [98.6, 97.8, 96.9, 96.2, 96.0, 96.4, 96.9]
    reclaim = [101.0, 101.4, 101.8]
    closes = warmup + below + reclaim
    lows = [c - 0.3 for c in warmup] + [98.2, 97.4, 96.5, 95.8, 95.4, 96.0, 96.5] + [100.4, 100.8, 101.2]
    return closes, lows


def test_sma() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=float)
    ma = sma(x, 3)
    assert np.isnan(ma[1])
    assert abs(ma[2] - 2.0) < 1e-9
    assert abs(ma[4] - 4.0) < 1e-9


def test_valid_wave_and_entry() -> None:
    closes, lows = valid_closes()
    df = ohlc_from_close(closes, lows=lows)
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert funnel.get("wave_ok") == 1
    assert len(sigs) == 1
    s = sigs[0]
    assert s.wave.bars_below == 7
    assert s.wave.fake_stands == 0
    assert s.wave.depth_pct >= 0.018
    assert s.entry_idx == s.wave.reclaim_idx
    assert s.entry_price > s.ma5
    assert s.entry_price > s.ma10
    assert s.entry_price > s.ma20
    # 破底那根低點 95.4 必須低於前面 16 根
    assert abs(s.wave.trough_low - 95.4) < 1e-9


def test_fake_stands_rejected_by_default() -> None:
    warmup = [100.0] * 30
    # 3 根下面 → 1 根假站上 → 5 根再下去 → 站回。元晶型不准假站。
    body = [98.5, 97.8, 97.2, 100.2, 97.0, 96.4, 95.9, 96.2, 96.6]
    lows = [c - 0.3 for c in warmup] + [98.1, 97.4, 96.8, 99.6, 96.6, 96.0, 95.3, 95.8, 96.2]
    reclaim = [101.0]
    df = ohlc_from_close(warmup + body + reclaim, lows=lows + [100.4])
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert sigs == []
    assert funnel.get("too_many_fakes", 0) + funnel.get("too_short", 0) >= 1


def test_fake_stands_ok_if_allowed() -> None:
    warmup = [100.0] * 60
    body = [98.5, 97.8, 97.2, 100.2, 97.0, 96.4, 95.9, 96.2, 96.6]
    lows = [c - 0.3 for c in warmup] + [98.1, 97.4, 96.8, 99.6, 96.6, 96.0, 95.3, 95.8, 96.2]
    reclaim = [101.0]
    df = ohlc_from_close(warmup + body + reclaim, lows=lows + [100.4])
    sigs = detect_signals(df, loose_params(max_fakes=2, min_below=4, min_depth=0.018, min_bounce=0.0))
    assert len(sigs) == 1
    assert sigs[0].wave.fake_stands == 1
    assert sigs[0].wave.bars_below >= 4


def test_three_fakes_rejected() -> None:
    warmup = [100.0] * 30
    # 三段淺跌 + 假站上。深度不夠所以中間站上都不算成波，第三根假站結束。
    body = [99.6, 99.5, 100.3, 99.6, 99.4, 100.2, 99.5, 99.4, 100.4]
    lows = [c - 0.15 for c in (warmup + body)]
    df = ohlc_from_close(warmup + body, lows=lows)
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert sigs == []
    assert funnel.get("too_many_fakes", 0) + funnel.get("shallow", 0) + funnel.get("too_short", 0) >= 1


def test_too_short_rejected() -> None:
    warmup = [100.0] * 30
    below = [98.0, 96.5]  # 只待 2 根
    reclaim = [101.0, 101.2, 101.4]
    lows = [c - 0.3 for c in warmup] + [97.6, 95.2] + [100.4, 100.8, 101.0]
    df = ohlc_from_close(warmup + below + reclaim, lows=lows)
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert sigs == []
    assert funnel.get("too_short", 0) >= 1


def test_shallow_rejected() -> None:
    warmup = [100.0] * 30
    # 深度約 1.0% < 3.5%
    below = [99.4, 99.3, 99.2, 99.2, 99.3, 99.4]
    lows = [c - 0.15 for c in warmup] + [99.1, 99.0, 98.95, 98.9, 99.0, 99.1]
    reclaim = [100.4, 100.6, 100.8]
    df = ohlc_from_close(warmup + below + reclaim, lows=lows + [100.1, 100.3, 100.5])
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert sigs == []
    assert funnel.get("shallow", 0) >= 1


def test_higher_low_w_rejected() -> None:
    warmup = [100.0] * 30
    lows_w = [c - 0.3 for c in warmup]
    lows_w[20] = 90.0  # 16 根視窗內已有更低點
    below = [98.6, 97.8, 96.9, 96.2, 96.0, 96.4, 96.9]
    below_lows = [98.2, 97.4, 96.5, 95.8, 95.4, 96.0, 96.5]
    reclaim = [101.0, 101.4, 101.6]
    df = ohlc_from_close(warmup + below + reclaim, lows=lows_w + below_lows + [100.4, 100.8, 101.0])
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert sigs == []
    assert funnel.get("not_16h_low", 0) >= 1


def test_entry_must_be_within_36_of_trough() -> None:
    closes, lows = valid_closes()
    df = ohlc_from_close(closes, lows=lows)
    # 破底在 below 第 5 根，站回在 7 根之後 → 間隔 3，entry_window=2 就來不及
    sigs = detect_signals(df, loose_params(entry_window=2))
    assert sigs == []
    sigs_ok = detect_signals(df, loose_params(entry_window=8))
    assert len(sigs_ok) == 1


def test_strict_rejects_fake_stand() -> None:
    warmup = [100.0] * 60
    body = [98.5, 97.8, 97.2, 100.2, 97.0, 96.4, 95.9, 96.2, 96.6]
    lows = [c - 0.3 for c in warmup] + [98.1, 97.4, 96.8, 99.6, 96.6, 96.0, 95.3, 95.8, 96.2]
    df = ohlc_from_close(warmup + body + [101.0], lows=lows + [100.4])
    allowed = loose_params(max_fakes=2, min_below=4, min_depth=0.018, min_bounce=0.0)
    assert detect_signals(df, allowed)
    assert detect_signals(df, strict_params()) == []


def test_yuanjing_like_passes() -> None:
    """對齊元晶：9 根下面、深度 ~4.6%、0 假站、隔根翻上、彈 ~3.8%。"""
    warmup = [97.5] * 30 + [100.0] * 30
    below = [98.8, 98.2, 97.5, 96.9, 96.4, 96.0, 95.8, 95.7, 95.7]
    below_lows = [98.4, 97.8, 97.1, 96.5, 96.0, 95.6, 95.4, 95.6, 95.5]
    reclaim = [99.0]
    df = ohlc_from_close(warmup + below + reclaim, lows=[c - 0.3 for c in warmup] + below_lows + [97.8])
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert funnel.get("wave_ok") == 1
    assert len(sigs) == 1
    s = sigs[0]
    assert s.wave.fake_stands == 0
    assert s.wave.bars_below == 9
    assert s.wave.depth_pct >= 0.035
    assert s.entry_idx > s.wave.trough_idx
    assert s.entry_price / s.wave.trough_low - 1.0 >= 0.03


def test_long_grind_still_counts() -> None:
    """GIS-KY 那種：下面磨超過 16 根，36 根內翻上仍算。"""
    warmup = [97.5] * 30 + [100.0] * 30
    below = [98.8 - i * 0.12 for i in range(20)]
    below_lows = [c - 0.35 for c in below]
    below_lows[-1] = 95.4
    reclaim = [99.2]
    df = ohlc_from_close(warmup + below + reclaim, lows=[c - 0.3 for c in warmup] + below_lows + [98.0])
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert funnel.get("wave_ok") == 1
    assert len(sigs) == 1
    assert sigs[0].wave.bars_below == 20
    assert sigs[0].entry_idx > sigs[0].wave.trough_idx


def test_below_trend_ma_rejected() -> None:
    """雖然站上 MA5/10/20，但仍在 MA60 下方（空頭段死貓跳）不進。"""
    warmup = [105.0] * 40 + [100.0] * 20
    below = [98.8, 98.2, 97.5, 96.9, 96.4, 96.0, 95.8, 95.7, 95.7]
    below_lows = [98.4, 97.8, 97.1, 96.5, 96.0, 95.6, 95.4, 95.6, 95.5]
    reclaim = [99.0]
    df = ohlc_from_close(warmup + below + reclaim, lows=[c - 0.3 for c in warmup] + below_lows + [97.8])
    funnel: dict = {}
    assert detect_signals(df, loose_params(), funnel=funnel) == []
    assert funnel.get("below_trend_ma", 0) >= 1
    assert len(detect_signals(df, loose_params(trend_ma=0))) == 1


def test_too_long_still_timeout() -> None:
    warmup = [100.0] * 30
    below = [98.5] * 38
    below_lows = [98.0] * 37 + [95.4]
    reclaim = [101.0]
    df = ohlc_from_close(warmup + below + reclaim, lows=[c - 0.3 for c in warmup] + below_lows + [100.4])
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert sigs == []
    assert funnel.get("timeout", 0) >= 1


def test_bounce_too_small() -> None:
    closes, lows = valid_closes()
    df = ohlc_from_close(closes, lows=lows)
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(min_bounce=0.08), funnel=funnel)
    assert sigs == []
    assert funnel.get("weak_bounce", 0) >= 1


def test_same_bar_trough_skipped() -> None:
    """翻上那根自己創新低，元晶型要隔根才進；後面沒再站上就沒訊號。"""
    warmup = [100.0] * 30
    below = [98.6, 97.8, 97.0, 96.4, 96.0, 95.8]
    below_lows = [98.2, 97.4, 96.6, 96.0, 95.6, 95.5]
    # 這根低點 95.2 是波谷，收盤卻站回均線
    hammer_c = [101.0]
    hammer_l = [95.2]
    after_c = [97.0, 96.6]
    after_l = [96.4, 96.0]
    df = ohlc_from_close(
        warmup + below + hammer_c + after_c,
        lows=[c - 0.3 for c in warmup] + below_lows + hammer_l + after_l,
    )
    funnel: dict = {}
    sigs = detect_signals(df, loose_params(), funnel=funnel)
    assert sigs == []
    assert funnel.get("same_bar", 0) >= 1


def test_simulate_stop_and_target() -> None:
    closes, lows = valid_closes()
    # 進場後再做一根長下影打到破底
    closes = list(closes) + [96.0, 96.0]
    lows = list(lows) + [95.3, 95.5]
    df = ohlc_from_close(closes, lows=lows)
    sigs = detect_signals(df, loose_params())
    assert len(sigs) == 1
    trades = simulate(df, sigs, loose_params(time_bars=8))
    assert len(trades) == 1
    assert trades[0].exit_reason == "stop"
    assert trades[0].pnl_points < 0

    closes2, lows2 = valid_closes()
    # 進場後大漲打到 2R
    entry_px = 101.0
    stop = 95.4
    target = entry_px + 2 * (entry_px - stop)
    closes2 = list(closes2) + [target + 1]
    lows2 = list(lows2) + [101.0]
    highs2 = [c + 0.3 for c in closes2]
    highs2[-1] = target + 1
    df2 = ohlc_from_close(closes2, lows=lows2, highs=highs2)
    sigs2 = detect_signals(df2, loose_params())
    trades2 = simulate(df2, sigs2, loose_params(time_bars=8))
    assert trades2[0].exit_reason == "target"
    assert trades2[0].pnl_points > 0


def test_filter_entry_window() -> None:
    closes, lows = valid_closes()
    df = ohlc_from_close(closes, lows=lows)
    sigs = detect_signals(df, loose_params())
    assert sigs
    # 資料最後一根是進場後幾根，14 天一定涵蓋
    kept = filter_entry_window(df, sigs, 14)
    assert len(kept) == 1
    # days<=0 不過濾
    assert filter_entry_window(df, sigs, 0) == list(sigs)


def test_filter_entry_range_and_skip() -> None:
    closes, lows = valid_closes()
    df = ohlc_from_close(closes, lows=lows)
    sigs = detect_signals(df, loose_params())
    assert sigs
    entry_day = df.index[sigs[0].entry_idx].strftime("%Y-%m-%d")
    # 合成資料從 2026-06-01 起
    assert filter_entry_range(df, sigs, start="2026-06-01", end="2026-06-30")
    assert filter_entry_range(df, sigs, start="2026-10-17", end="2026-10-30") == []
    skipped = filter_entry_range(
        df, sigs, start="2026-06-01", end="2026-06-30", skip_dates=[entry_day]
    )
    assert skipped == []
    n_before = len(df)
    dropped = drop_skip_dates(df, [entry_day])
    assert len(dropped) < n_before
    assert all(ts.strftime("%Y-%m-%d") != entry_day for ts in dropped.index)


def test_price_cap_keeps_cheap_entry() -> None:
    closes, lows = valid_closes()
    df = ohlc_from_close(closes, lows=lows)
    sigs = detect_signals(df, loose_params())
    assert sigs
    assert all(s.entry_price < 1000 for s in sigs)
    assert [s for s in sigs if s.entry_price >= 50] == sigs


def test_stop_cap_cuts_wide_trough() -> None:
    closes, lows = valid_closes()
    # 進場約 101，破底 95.4（風險 > 4%）。下一根低點 96.5 還沒摸到破底，但已跌超過 4%。
    closes = list(closes) + [100.0, 100.5]
    lows = list(lows) + [96.5, 99.0]
    df = ohlc_from_close(closes, lows=lows)
    sigs = detect_signals(df, loose_params())
    assert len(sigs) == 1
    wide = simulate(df, sigs, loose_params(time_bars=8, stop_cap=None, target_r=2.0))
    assert wide[0].exit_reason != "stop"
    capped = simulate(df, sigs, loose_params(time_bars=8, stop_cap=0.04, target_r=1.0))
    assert capped[0].exit_reason == "stop"
    assert abs(capped[0].stop_price - capped[0].entry_price * 0.96) < 1e-6
    assert capped[0].pnl_pct > -0.041


def test_index_return_filter() -> None:
    idx = pd.DataFrame({"Close": [100, 100, 101, 102, 103, 104, 99]}, index=session_index(7))
    mapped = index_return_map(idx, 5)
    assert abs(mapped[idx.index[5]] - 0.04) < 1e-9
    assert mapped[idx.index[6]] < 0
    closes, lows = valid_closes()
    df = ohlc_from_close(closes, lows=lows)
    sigs = detect_signals(df, loose_params())
    assert sigs
    up = {df.index[s.entry_idx]: 0.01 for s in sigs}
    assert filter_index_return(df, sigs, up, 0.0) == list(sigs)
    down = {df.index[s.entry_idx]: -0.01 for s in sigs}
    funnel: dict = {}
    assert filter_index_return(df, sigs, down, 0.0, funnel) == []
    assert funnel["index_down"] == len(sigs)
    missing: dict = {}
    funnel2: dict = {}
    assert filter_index_return(df, sigs, missing, 0.0, funnel2) == []
    assert funnel2["index_missing"] == len(sigs)


def test_relative_strength() -> None:
    closes, lows = valid_closes()
    df = ohlc_from_close(closes, lows=lows)
    signals = detect_signals(df)
    i = signals[0].entry_idx
    ts, start = df.index[i], df.index[i - 5]
    stock = df.Close.iloc[i] / df.Close.iloc[i - 5] - 1
    assert 0 < stock < 0.049
    funnel = {}

    def select(ret, ref=start):
        return filter_index_return(df, signals, {ts: ret}, 0, funnel, comparison_starts={ts: ref})

    assert select(0) == select(stock) == signals
    assert not select(stock + 0.001)
    assert not select(0.05)
    assert not select(-0.001)
    assert not select(0, start - pd.Timedelta(minutes=1))
    assert funnel == {"relative_weak": 1, "index_hot": 1, "index_down": 1, "stock_missing": 1}
    assert filter_index_return(df, signals, {ts: 0.05}, 0) == signals


def test_tight_pattern() -> None:
    closes, lows = valid_closes()
    closes[60:60] = [99, 98, 97]
    lows[60:60] = [98.5, 97.5, 96.5]
    df = ohlc_from_close(closes, lows=lows)
    df.index = session_index(len(df), start="2026-06-01 11:00")
    sig = detect_signals(df)[0]
    i = sig.entry_idx
    assert sig.wave.bars_below == 10
    # 振幅 3，實體 1；收盤與最高價相等。
    df.loc[df.index[i], ["Open", "Low", "High"]] = [100, 98, 101]
    assert pattern_rejection(df, sig) is None
    short = replace(sig, wave=replace(sig.wave, bars_below=9))
    assert pattern_rejection(df, short) == "short_base"
    flat = df.copy()
    flat.loc[df.index[i - 20], "Close"] = sig.entry_price
    assert pattern_rejection(flat, sig) == "ma20_not_rising"
    for prices, expected in (
        ([96, 92, 102], None),  # 收盤位置剛好 90%
        ([96, 92, 102.1], "weak_close"),
        ([101, 101, 101], "weak_close"),
        ([100.1, 98, 101], "small_body"),
        ([101.1, 98, 101.1], "small_body"),
    ):
        df.loc[df.index[i], ["Open", "Low", "High"]] = prices
        assert pattern_rejection(df, sig) == expected

    def scan(ret):
        with patch("tw_1h_reclaim.fetch_yahoo_1h", return_value=df):
            hits, _ = scan_symbol(
                {"symbol": "TEST"}, "1y", loose_params(tight_pattern=True), 0,
                index_returns={ts: ret for ts in df.index},
                index_starts=dict(zip(df.index[5:], df.index)),
            )
        return hits

    # 後一根再強也不補進；單用 --tight-pattern 仍須套用相對強度。
    df.loc[df.index[i + 1], ["Open", "Low", "High"]] = [101, 101, 101.4]
    assert not scan(0)
    df.loc[df.index[i], ["Open", "Low", "High"]] = [100, 98, 101]
    (hit,) = scan(0)
    # 進場當日已有多根 K；比較基準須為前一交易日末根，不是前一小時。
    assert df.index[i].hour > 9
    prev_day = df.loc[df.index.date < df.index[i].date(), "Close"]
    assert entry_day_return(hit) == sig.entry_price / prev_day.iloc[-1] - 1
    assert not scan(0.05)


def test_cutoff_and_r_curve() -> None:
    closes, lows = valid_closes()
    df = ohlc_from_close(closes + [110], lows=lows + [101])
    sig = detect_signals(df)[0]
    assert simulate(df, [sig])[0].exit_reason == "target"
    i = sig.entry_idx
    ts = df.index[i]
    with patch("tw_1h_reclaim.fetch_yahoo_1h", return_value=df):
        hits, _ = scan_symbol(
            {"symbol": "TEST"}, "6mo", loose_params(relative_strength=True), 0,
            end=str(ts.date()), index_returns={ts: 0}, index_starts={ts: df.index[i - 5]},
        )
    assert len(hits) == 1 and hits[0].trade.exit_reason == "open"
    assert hits[0].df.index[-1] == df.index[-2]
    assert hits[0].trade.fwd_3d is None
    t = hits[0].trade
    risk = t.entry_price - t.stop_price
    # 同一根進場三筆，兩筆同時出場 (+0.8, -1)，一筆下一根停損。
    batch = [
        TwHit({}, replace(t, pnl_points=r * risk, exit_idx=i + lag), df)
        for r, lag in [(-1, 2), (0.8, 1), (-1, 1)]
    ]
    stats = summarize_hits(batch)
    assert abs(stats["total_r"] + 1.2) < 1e-9
    assert abs(stats["max_drawdown_r"] - 1.2) < 1e-9
    assert abs(stats["shared_drawdown_r"] - 0.4) < 1e-9
    assert summarize_hits([])["total_r"] == 0


def test_upper_wick_rejected() -> None:
    """第一根站上均線卻留長上影線（收在當根振幅下緣），整波放棄不追。"""
    closes, lows = valid_closes()
    highs = [c + 0.3 for c in closes]
    # 倒數第 3 根是 reclaim（101.0, low 100.4），拉高 high 到 103.0 讓上影線占 > 75%
    highs[-3] = 103.0
    df = ohlc_from_close(closes, lows=lows, highs=highs)
    funnel: dict = {}
    assert detect_signals(df, loose_params(), funnel=funnel) == []
    assert funnel.get("upper_wick", 0) == 1
    assert len(detect_signals(df, loose_params(min_close_pos=0.0))) == 1


def test_summarize() -> None:
    stats = summarize_trades([])
    assert stats["count"] == 0
    assert stats["win_rate"] == 0.0
    assert stats["median_pct"] == 0.0
    assert stats["best_pct"] == 0.0
    assert stats["worst_pct"] == 0.0


def main() -> int:
    test_sma()
    test_valid_wave_and_entry()
    test_fake_stands_rejected_by_default()
    test_fake_stands_ok_if_allowed()
    test_three_fakes_rejected()
    test_too_short_rejected()
    test_shallow_rejected()
    test_higher_low_w_rejected()
    test_entry_must_be_within_36_of_trough()
    test_strict_rejects_fake_stand()
    test_yuanjing_like_passes()
    test_long_grind_still_counts()
    test_below_trend_ma_rejected()
    test_too_long_still_timeout()
    test_bounce_too_small()
    test_same_bar_trough_skipped()
    test_simulate_stop_and_target()
    test_stop_cap_cuts_wide_trough()
    test_index_return_filter()
    test_relative_strength()
    test_tight_pattern()
    test_cutoff_and_r_curve()
    test_upper_wick_rejected()
    test_filter_entry_window()
    test_filter_entry_range_and_skip()
    test_price_cap_keeps_cheap_entry()
    test_summarize()
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
