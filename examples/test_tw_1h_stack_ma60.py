#!/usr/bin/env python3
"""Synthetic tests for 台股 1h MA5>MA10>MA20 且站上 MA60（不打網路）。"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tw_1h_reclaim import align_tw_hourly  # noqa: E402
from tw_1h_stack_ma60 import (  # noqa: E402
    TPE,
    above_ma60_at,
    open_at_or_below_ma60,
    bar_close_time,
    current_setup,
    _additive_drawdown,
    detect_signals,
    next_session_exit_idx,
    drop_forming,
    fill_fwd,
    filter_recent,
    hit_key,
    Hit,
    next_scan_time,
    setup_at,
    sma,
    stacked_at,
    Signal,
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


def ohlc_from_close(closes) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    df = pd.DataFrame(
        {
            "Open": opens,
            "High": closes + 0.3,
            "Low": closes - 0.4,
            "Close": closes,
            "Volume": np.full(n, 1000.0),
        },
        index=session_index(n),
    )
    return df


def uptrend_closes(n: int = 80, start: float = 90.0, step: float = 0.25) -> np.ndarray:
    return start + step * np.arange(n, dtype=float)


def test_setup_needs_stack_and_ma60() -> None:
    close = np.array([10.0, 10.0, 10.0])
    ma5 = np.array([9.0, 9.0, 8.0])
    ma10 = np.array([8.0, 9.5, 7.5])
    ma20 = np.array([7.0, 8.0, 7.0])
    ma60 = np.array([9.5, 9.5, 11.0])
    assert setup_at(0, close, ma5, ma10, ma20, ma60)  # stacked and close > ma60
    assert not setup_at(1, close, ma5, ma10, ma20, ma60)  # 5 < 10
    assert not setup_at(2, close, ma5, ma10, ma20, ma60)  # close < ma60


def one_cross_df() -> pd.DataFrame:
    """平盤後一根開在 MA60 下、收在上，之後維持在均線上。"""
    closes = [100.0] * 70 + [100.5 + 0.4 * i for i in range(25)]
    return ohlc_from_close(closes)


def test_first_ma60_bar_already_open_above_is_not_a_signal() -> None:
    # 直線上升時，MA60 第一根可算的時候開盤已經在均線上，之後也沒再跌破。
    df = ohlc_from_close(uptrend_closes(80))
    assert detect_signals(df) == []


def test_reclaim_ma60_while_stacked() -> None:
    # 長盤整後緩升，MA60 貼近現價，才能小跌破再站回且 5>10>20 還在。
    base = [100.0] * 50 + list(np.round(100.1 + 0.1 * np.arange(20), 10))
    m60 = float(sma(np.asarray(base, dtype=float), 60)[-1])
    df = ohlc_from_close(base + [m60 - 0.05, base[-1]])
    close = df["Close"].to_numpy(float)
    ma60 = sma(close, 60)
    assert close[-3] > ma60[-3]
    assert close[-2] < ma60[-2]
    assert close[-1] > ma60[-1]
    sigs = detect_signals(df)
    assert sigs[-1].idx == len(df) - 1
    assert not above_ma60_at(len(df) - 2, close, ma60)
    assert sigs[-1].close > sigs[-1].ma60
    assert sigs[-1].ma5 > sigs[-1].ma10 > sigs[-1].ma20


def test_gap_open_above_ma60_is_not_a_signal() -> None:
    """上一根沒收在均線上，但這一根開盤已經跳過 MA60 → 不算。"""
    base = [100.0] * 50 + list(np.round(100.1 + 0.1 * np.arange(20), 10))
    m60 = float(sma(np.asarray(base, dtype=float), 60)[-1])
    closes = base + [m60 - 0.05, m60 + 1.2]
    df = ohlc_from_close(closes)
    close = df["Close"].to_numpy(float)
    ma5, ma10, ma20, ma60 = sma(close, 5), sma(close, 10), sma(close, 20), sma(close, 60)
    i = len(df) - 1
    assert stacked_at(i, ma5, ma10, ma20)
    assert above_ma60_at(i, close, ma60)
    assert not above_ma60_at(i - 1, close, ma60)
    # 開盤沿用上一根收盤，仍在 MA60 下，應算
    assert open_at_or_below_ma60(i, df["Open"].to_numpy(float), ma60)
    assert detect_signals(df)[-1].idx == i

    df.iloc[-1, df.columns.get_loc("Open")] = float(ma60[i] + 0.4)
    assert not open_at_or_below_ma60(i, df["Open"].to_numpy(float), ma60)
    assert all(s.idx != i for s in detect_signals(df))


def test_no_repeat_while_already_standing() -> None:
    df = one_cross_df()
    sigs = detect_signals(df)
    # 站上之後一直在 MA60 上，只算穿過去的那一根
    assert len(sigs) == 1
    assert sigs[0].idx == 70
    assert sigs[0].ma5 > sigs[0].ma10 > sigs[0].ma20
    assert sigs[0].close > sigs[0].ma60


def test_stack_forms_while_already_above_ma60_is_not_a_signal() -> None:
    """價已在 MA60 上，短均才交叉成 5>10>20 → 不算。"""
    n = 80
    closes = np.full(n, 100.0)
    closes[:60] = 100 + 0.05 * np.arange(60)
    closes[60:70] = closes[59] - 0.4 * np.arange(1, 11)
    closes[70:] = closes[69] + 0.8 * np.arange(1, n - 69)
    df = ohlc_from_close(closes)
    close = df["Close"].to_numpy(float)
    ma5, ma10, ma20, ma60 = sma(close, 5), sma(close, 10), sma(close, 20), sma(close, 60)
    sigs = detect_signals(df)
    for sig in sigs:
        assert above_ma60_at(sig.idx, close, ma60)
        assert not above_ma60_at(sig.idx - 1, close, ma60)
    found_already_up = False
    for i in range(70, n):
        if stacked_at(i, ma5, ma10, ma20) and above_ma60_at(i, close, ma60) and above_ma60_at(i - 1, close, ma60):
            found_already_up = True
            assert i not in {s.idx for s in sigs}
            break
    assert found_already_up


def test_below_ma60_is_not_current() -> None:
    base = list(uptrend_closes(70))
    df = ohlc_from_close(base + [base[-1] - 30.0])
    assert current_setup(df) is None


def test_current_setup_when_standing() -> None:
    df = ohlc_from_close(uptrend_closes(80))
    sig = current_setup(df)
    assert sig is not None
    assert sig.idx == len(df) - 1
    assert sig.ma5 > sig.ma10 > sig.ma20
    assert sig.close > sig.ma60


def test_filter_recent_keeps_last_n() -> None:
    df = ohlc_from_close(uptrend_closes(80))
    fake = [
        Signal(idx=10, close=1, ma5=3, ma10=2, ma20=1, ma60=0.5),
        Signal(idx=78, close=1, ma5=3, ma10=2, ma20=1, ma60=0.5),
        Signal(idx=79, close=1, ma5=3, ma10=2, ma20=1, ma60=0.5),
    ]
    got = filter_recent(df, fake, 2)
    assert [s.idx for s in got] == [78, 79]


def test_align_tw_hourly_uses_official_close() -> None:
    idx = pd.to_datetime(
        [
            "2026-12-14 09:00",
            "2026-12-14 13:00",
            "2026-12-24 09:00",
            "2026-12-24 13:00",
            "2026-12-24 13:30",
        ]
    ).tz_localize(TPE)
    hourly = pd.DataFrame(
        {
            "Open": [168.0, 151.5, 74.4, 77.2, 76.6],
            "High": [171.5, 152.0, 77.2, 77.4, 76.6],
            "Low": [150.0, 148.5, 73.5, 76.9, 76.6],
            "Close": [153.0, 149.5, 76.6, 77.2, 76.6],
            "Volume": [0.0, 100.0, 0.0, 50.0, 0.0],
        },
        index=idx,
    )
    daily = pd.DataFrame(
        {
            "Open": [168.0, 74.4],
            "High": [171.5, 77.6],
            "Low": [148.5, 73.5],
            "Close": [154.0, 76.6],
            "Volume": [1000.0, 400.0],
        },
        index=pd.to_datetime(["2026-12-14 09:00", "2026-12-24 09:00"]).tz_localize(TPE),
    )
    got = align_tw_hourly(hourly, daily)
    assert list(got.index.strftime("%m-%d %H:%M")) == [
        "12-14 09:00",
        "12-14 13:00",
        "12-24 09:00",
        "12-24 13:00",
    ]
    assert float(got.loc[pd.Timestamp("2026-12-14 13:00", tz=TPE), "Close"]) == 154.0
    assert float(got.loc[pd.Timestamp("2026-12-14 13:00", tz=TPE), "High"]) == 154.0
    assert float(got.loc[pd.Timestamp("2026-12-24 13:00", tz=TPE), "Close"]) == 76.6
    assert float(got.loc[pd.Timestamp("2026-12-14 09:00", tz=TPE), "Volume"]) == 900.0
    assert float(got.loc[pd.Timestamp("2026-12-24 09:00", tz=TPE), "Volume"]) == 350.0


def test_drop_forming_hourly_and_1330() -> None:
    df = ohlc_from_close(uptrend_closes(10))
    last = df.index[-1]
    during = last + pd.Timedelta(minutes=20)
    closed = bar_close_time(last) + pd.Timedelta(minutes=1)
    assert len(drop_forming(df, during)) == len(df) - 1
    assert len(drop_forming(df, closed)) == len(df)

    ts = pd.Timestamp("2026-06-01 13:00", tz=TPE)
    assert bar_close_time(ts) == pd.Timestamp("2026-06-01 13:30", tz=TPE)
    ts2 = pd.Timestamp("2026-06-01 10:00", tz=TPE)
    assert bar_close_time(ts2) == pd.Timestamp("2026-06-01 11:00", tz=TPE)


def test_next_scan_skips_weekend() -> None:
    friday_after = datetime(2026, 6, 5, 14, 0, tzinfo=TPE)
    nxt = next_scan_time(friday_after)
    assert nxt.date() == datetime(2026, 6, 8).date()
    assert (nxt.hour, nxt.minute) == (10, 2)

    tue = datetime(2026, 6, 2, 9, 50, tzinfo=TPE)
    nxt2 = next_scan_time(tue)
    assert nxt2 == datetime(2026, 6, 2, 10, 2, tzinfo=TPE)


def test_hit_key_stable() -> None:
    df = one_cross_df()
    sig = detect_signals(df)[0]
    hit = Hit({"symbol": "2330.TW", "code": "2330", "name": "台積電"}, sig, df)
    k1 = hit_key(hit)
    k2 = hit_key(hit)
    assert k1 == k2
    assert k1.startswith("2330.TW|")


def test_next_session_exit_matches_fwd_1d() -> None:
    df = one_cross_df()
    sig = detect_signals(df)[0]
    exit_i = next_session_exit_idx(df, sig.idx)
    assert exit_i is not None
    assert df.index[exit_i].date() > df.index[sig.idx].date()
    hit = fill_fwd(Hit({"code": "2330", "name": "台積電", "symbol": "2330.TW"}, sig, df))
    assert abs(df["Close"].iloc[exit_i] / sig.close - 1.0 - hit.fwd_1d) < 1e-12
    assert _additive_drawdown([0.25, -0.5, 0.125]) == -0.5


def test_fill_fwd_uses_next_sessions() -> None:
    df = one_cross_df()
    sig = detect_signals(df)[0]
    hit = fill_fwd(Hit({"code": "2330", "name": "台積電", "symbol": "2330.TW"}, sig, df))
    assert hit.fwd_1d is not None
    assert hit.fwd_3d is not None
    # 上升數列，隔日收盤應高於進場
    assert hit.fwd_1d > 0


def main() -> int:
    tests = [
        test_setup_needs_stack_and_ma60,
        test_first_ma60_bar_already_open_above_is_not_a_signal,
        test_reclaim_ma60_while_stacked,
        test_gap_open_above_ma60_is_not_a_signal,
        test_no_repeat_while_already_standing,
        test_stack_forms_while_already_above_ma60_is_not_a_signal,
        test_below_ma60_is_not_current,
        test_current_setup_when_standing,
        test_filter_recent_keeps_last_n,
        test_align_tw_hourly_uses_official_close,
        test_drop_forming_hourly_and_1330,
        test_next_scan_skips_weekend,
        test_hit_key_stable,
        test_next_session_exit_matches_fwd_1d,
        test_fill_fwd_uses_next_sessions,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
            import traceback

            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
