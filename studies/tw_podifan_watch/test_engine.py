#!/usr/bin/env python3
"""離線單元測試：成本、無未來函數、原版持有期。不打網路。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core import scan_one  # noqa: E402
from engine import CostModel, simulate_trade  # noqa: E402


def test_cost_round_trip():
    c = CostModel(commission=0.001425, tax=0.003, slippage=0.001)
    gross, net = c.net_return(100.0, 100.0)
    assert abs(gross) < 1e-12
    # 平盤仍應被成本吃掉
    assert net < -0.007
    assert net > -0.009


def test_entry_is_next_open_and_hold_10():
    n = 20
    dt = pd.date_range("2024-01-02", periods=n, freq="B")
    close = np.linspace(10, 12, n)
    grid = pd.DataFrame(
        {
            "datetime": dt,
            "open": close - 0.05,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "volume": np.full(n, 1000.0),
        }
    )
    trade = simulate_trade(grid, signal_i=3, hold=10, cost=CostModel(0, 0, 0))
    assert trade is not None
    assert trade["entry_i"] == 4
    assert trade["exit_i"] == 14
    assert abs(trade["entry_px"] - grid.iloc[4]["open"]) < 1e-12
    assert abs(trade["exit_px"] - grid.iloc[14]["open"]) < 1e-12
    # 訊號當根收盤不可當成交價
    assert trade["entry_px"] != grid.iloc[3]["close"]


def test_stop_uses_later_bar_only():
    n = 16
    dt = pd.date_range("2024-01-02", periods=n, freq="B")
    grid = pd.DataFrame(
        {
            "datetime": dt,
            "open": np.full(n, 10.0),
            "high": np.full(n, 10.2),
            "low": np.full(n, 9.9),
            "close": np.full(n, 10.0),
            "volume": np.full(n, 1000.0),
        }
    )
    # 訊號後第 3 根才跌破停損
    grid.loc[6, "low"] = 9.0
    trade = simulate_trade(
        grid, 3, hold=10, stop_mode="pct", stop_cap=0.05, cost=CostModel(0, 0, 0)
    )
    assert trade["reason"] == "stop"
    assert trade["exit_i"] == 6
    assert abs(trade["exit_px"] - 9.5) < 1e-12


def test_missing_exit_bar_uses_next_open_not_sample_end():
    n = 20
    dt = pd.date_range("2024-01-02", periods=n, freq="B")
    grid = pd.DataFrame(
        {
            "datetime": dt,
            "open": np.full(n, 10.0),
            "high": np.full(n, 10.2),
            "low": np.full(n, 9.9),
            "close": np.full(n, 10.0),
            "volume": np.full(n, 1000.0),
        }
    )
    # 訊號 i=3，進場 i=4，持有 10 根後應在 i=14 開盤賣；若該根缺資料，改用下一根有效開盤
    grid.loc[14, ["open", "high", "low", "close"]] = np.nan
    grid.loc[15, "open"] = 11.0
    trade = simulate_trade(grid, 3, hold=10, cost=CostModel(0, 0, 0))
    assert trade["reason"] == "time"
    assert trade["exit_i"] == 15
    assert abs(trade["exit_px"] - 11.0) < 1e-12
    assert trade["closed"] is True


def test_locked_entry_bar_skipped():
    n = 16
    dt = pd.date_range("2024-01-02", periods=n, freq="B")
    grid = pd.DataFrame(
        {
            "datetime": dt,
            "open": np.full(n, 10.0),
            "high": np.full(n, 10.2),
            "low": np.full(n, 9.9),
            "close": np.full(n, 10.0),
            "volume": np.full(n, 1000.0),
        }
    )
    grid.loc[4, ["open", "high", "low", "close"]] = 10.5
    trade = simulate_trade(grid, 3, hold=10, cost=CostModel(0, 0, 0))
    assert trade is None


def test_scan_one_runs_on_flat_series():
    n = 120
    s = pd.Series(np.linspace(10, 11, n))
    rows = scan_one(s, s + 0.1, s - 0.1, s)
    assert isinstance(rows, list)


if __name__ == "__main__":
    test_cost_round_trip()
    test_entry_is_next_open_and_hold_10()
    test_stop_uses_later_bar_only()
    test_missing_exit_bar_uses_next_open_not_sample_end()
    test_locked_entry_bar_skipped()
    test_scan_one_runs_on_flat_series()
    print("ok")
