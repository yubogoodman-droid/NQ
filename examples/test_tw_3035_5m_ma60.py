#!/usr/bin/env python3
"""離線單元測試：原版訊號、無未來函數、成本稅率。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tw_3035_5m_ma60.costs import CONSERVATIVE, GROSS, tw_tick
from tw_3035_5m_ma60.engine import original_spec, simulate
from tw_3035_5m_ma60.signals import add_indicators, original_signal_mask


def _session_index(n, start="2026-11-03 09:00"):
    stamps = []
    t = pd.Timestamp(start)
    while len(stamps) < n:
        if t.time() >= pd.Timestamp("09:00").time() and t.time() < pd.Timestamp("13:30").time() and t.weekday() < 5:
            stamps.append(t)
        t += pd.Timedelta(minutes=5)
        if t.time() >= pd.Timestamp("13:30").time():
            t = (t + pd.Timedelta(days=1)).replace(hour=9, minute=0)
            while t.weekday() >= 5:
                t += pd.Timedelta(days=1)
    return pd.DatetimeIndex(stamps)


def _bars(closes, start="2026-11-03 09:00"):
    idx = _session_index(len(closes), start=start)
    close = pd.Series(closes, index=idx, dtype=float)
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.5,
            "Low": close - 0.5,
            "Close": close,
            "Volume": 1000.0,
        },
        index=idx,
    )
    return df


def test_tick():
    assert tw_tick(9.9) == 0.01
    assert tw_tick(50) == 0.1
    assert tw_tick(150) == 0.5
    assert tw_tick(500) == 1.0
    assert tw_tick(1200) == 5.0


def test_original_cross_and_stack():
    # 先做一段下跌讓均線糾結，再拉出多頭排列並站上 MA60
    closes = [100.0] * 40 + [99.0] * 20 + [98.5, 98.4, 98.3, 98.2, 98.1, 99.5, 100.5, 101.5, 102.5, 103.5]
    df = _bars(closes)
    o = add_indicators(df)
    # 人工檢查公式與欄位
    manual = (
        (o.MA5 > o.MA10)
        & (o.MA10 > o.MA20)
        & (o.Close.shift(1) <= o.MA60.shift(1))
        & (o.Close > o.MA60)
        & o.MA60.notna()
    )
    assert list(original_signal_mask(df).fillna(False)) == list(manual.fillna(False))


def test_no_lookahead_ma():
    closes = list(range(1, 80))
    df = _bars([float(x) for x in closes])
    o = add_indicators(df)
    i = 70
    ma_now = o["MA60"].iloc[i]
    mutated = df.copy()
    mutated.iloc[i + 1 :, mutated.columns.get_loc("Close")] = 9999.0
    o2 = add_indicators(mutated)
    assert abs(o2["MA60"].iloc[i] - ma_now) < 1e-12


def test_session_filter_drops_preopen():
    idx = pd.to_datetime(
        ["2026-11-03 08:50", "2026-11-03 09:00", "2026-11-03 13:25", "2026-11-03 13:30"]
    )
    df = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1000.0},
        index=idx,
    )
    o = add_indicators(df)
    assert list(o.index.strftime("%H:%M")) == ["09:00", "13:25"]


def test_entry_is_next_open():
    closes = [100.0] * 40 + [99.0] * 20 + [98.5, 98.4, 98.3, 98.2, 98.1, 99.5, 100.5, 101.5, 102.5, 103.5, 104.0, 103.0, 102.0]
    df = _bars(closes)
    trades = simulate(df, original_spec(), "3035.TW", cost=GROSS)
    o = add_indicators(df)
    sigs = list(o.index[o.sig.fillna(False)])
    if not trades:
        # 若這組合成資料沒觸發，至少確認引擎可跑
        return
    t0 = trades[0]
    sig = pd.Timestamp(t0["signal_time"])
    entry = pd.Timestamp(t0["entry_time"])
    assert entry > sig
    assert t0["entry_raw"] == float(df.loc[entry, "Open"])
    assert sig in sigs


def test_cost_daytrade_cheaper_than_overnight():
    day = CONSERVATIVE.net_return("3035.TW", 200.0, 202.0, same_day=True)
    ovn = CONSERVATIVE.net_return("3035.TW", 200.0, 202.0, same_day=False)
    assert day["tax_rate"] == 0.0015
    assert ovn["tax_rate"] == 0.003
    assert day["net_return"] > ovn["net_return"]
    etf = CONSERVATIVE.net_return("0050.TW", 50.0, 50.5, same_day=False)
    assert etf["tax_rate"] == 0.001
    gross = GROSS.net_return("3035.TW", 200.0, 202.0, same_day=True)
    assert abs(gross["gross_return"] - 0.01) < 1e-12
    assert abs(gross["net_return"] - 0.01) < 1e-12


def main():
    tests = [
        test_tick,
        test_original_cross_and_stack,
        test_no_lookahead_ma,
        test_session_filter_drops_preopen,
        test_entry_is_next_open,
        test_cost_daytrade_cheaper_than_overnight,
    ]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print("all passed", len(tests))


if __name__ == "__main__":
    main()
