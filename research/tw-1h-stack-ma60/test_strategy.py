#!/usr/bin/env python3
"""離線單元測試：原版訊號定義與成本。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import FEE_RATE, SLIPPAGE, TAX_RATE, net_return
from strategy import detect_signals, sma


def test_sma_matches_rolling():
    x = np.arange(1, 11, dtype=float)
    got = sma(x, 3)
    assert np.isnan(got[1])
    assert abs(got[2] - 2.0) < 1e-12
    assert abs(got[-1] - 9.0) < 1e-12


def test_detect_cross_and_stack():
    n = 80
    close = np.linspace(10, 12, n)
    # 先讓價格低於均線一段，再拉出多頭排列並站上 MA60。
    close[:60] = 10.0
    close[60:] = np.linspace(10.2, 14.0, 20)
    idx = pd.date_range("2026-01-05 09:00", periods=n, freq="h", tz="Asia/Taipei")
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.1,
            "Low": close - 0.1,
            "Close": close,
            "Volume": np.full(n, 1000.0),
        },
        index=idx,
    )
    sigs = detect_signals(df)
    assert sigs, "should fire at least one reclaim"
    first = sigs[0]
    assert first.close > first.ma60
    assert first.ma5 > first.ma10 > first.ma20
    prev = df["Close"].iloc[first.idx - 1]
    ma60_prev = sma(df["Close"].to_numpy(float), 60)[first.idx - 1]
    assert not (prev > ma60_prev)


def test_cost_reduces_return():
    gross, net = net_return(100.0, 100.0)
    assert abs(gross) < 1e-12
    # 平盤也會被成本吃掉。
    assert net < 0
    round_trip = 2 * FEE_RATE + TAX_RATE + 2 * SLIPPAGE
    assert net < -0.005
    assert round_trip > 0.006


if __name__ == "__main__":
    test_sma_matches_rolling()
    test_detect_cross_and_stack()
    test_cost_reduces_return()
    print("ok")
