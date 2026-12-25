#!/usr/bin/env python3
"""Offline tests for tw-5m-bounce backtest helpers. No network."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest_tw_5m_bounce import (  # noqa: E402
    COMMISSION,
    TAX_DAYTRADE,
    TAX_OVERNIGHT,
    clean_5m,
    net_return,
    tw_tick,
)

TPE = ZoneInfo("Asia/Taipei")


def test_tick_table() -> None:
    assert tw_tick(9.99) == 0.01
    assert tw_tick(10) == 0.05
    assert tw_tick(49.9) == 0.05
    assert tw_tick(50) == 0.10
    assert tw_tick(99.9) == 0.10
    assert tw_tick(100) == 0.50
    assert tw_tick(499) == 0.50
    assert tw_tick(500) == 1.00
    assert tw_tick(999) == 1.00
    assert tw_tick(1000) == 5.00


def test_daytrade_costs_reduce_return() -> None:
    g = net_return(100.0, 102.0, same_day=True)
    assert g["gross_pct"] > 0
    assert g["net_pct"] < g["gross_pct"]
    assert abs(g["tax_rate"] - TAX_DAYTRADE) < 1e-12
    overnight = net_return(100.0, 102.0, same_day=False)
    assert overnight["net_pct"] < g["net_pct"]
    assert abs(overnight["tax_rate"] - TAX_OVERNIGHT) < 1e-12
    # 來回成本至少包含兩次手續費與賣出稅
    assert g["cost_pct"] > 2 * COMMISSION + TAX_DAYTRADE - 1e-6


def test_clean_5m_drops_preopen_and_unaligned() -> None:
    idx = pd.to_datetime(
        [
            "2026-12-18 08:55:00",
            "2026-12-18 09:00:00",
            "2026-12-18 09:02:00",
            "2026-12-18 09:05:00",
            "2026-12-18 13:30:00",
            "2026-12-18 13:35:00",
        ]
    ).tz_localize(TPE)
    df = pd.DataFrame(
        {
            "Open": [1, 2, 3, 4, 5, 6],
            "High": [1, 2, 3, 4, 5, 6],
            "Low": [1, 2, 3, 4, 5, 6],
            "Close": [1, 2, 3, 4, 5, 6],
            "Volume": [1, 1, 1, 1, 1, 1],
        },
        index=idx,
    )
    out = clean_5m(df)
    hhmm = [ts.strftime("%H:%M") for ts in out.index]
    assert hhmm == ["09:00", "09:05", "13:30"]


def test_simulate_stop_before_target_on_same_bar() -> None:
    from backtest_tw_5m_bounce import simulate_one
    from watch_tw_5m_bounce import BounceSignal

    idx = pd.date_range("2026-12-18 10:00", periods=4, freq="5min", tz=TPE)
    df = pd.DataFrame(
        {
            "Open": [100, 100, 100, 100],
            "High": [100, 101, 110, 101],
            "Low": [99, 99, 90, 99],
            "Close": [100, 100.5, 100, 100],
            "Volume": [1000, 1000, 1000, 1000],
        },
        index=idx,
    )
    sig = BounceSignal(
        break_idx=0,
        entry_idx=1,
        entry_price=100.5,
        break_low=99.0,
        prior_low=99.5,
        window_high=102.0,
        drop_pct=0.03,
        bounce_pct=0.015,
        ma5=100,
        ma10=99,
        ma20=98,
        ma60=97,
        ma120=96,
        ma200=95,
        volume_ratio=1.0,
    )
    exit_idx, exit_px, stop, target, reason = simulate_one(df, sig)
    assert reason == "stop"
    assert exit_idx == 2
    assert abs(exit_px - stop) < 1e-9


if __name__ == "__main__":
    test_tick_table()
    test_daytrade_costs_reduce_return()
    test_clean_5m_drops_preopen_and_unaligned()
    test_simulate_stop_before_target_on_same_bar()
    print("ok")
