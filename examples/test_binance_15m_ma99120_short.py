#!/usr/bin/env python3
"""離線檢查：同時跌破 MA99/120 且 7/14/25 空頭排列才進場。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binance_15m_ma99120_short import add_mas, detect_signals, simulate  # noqa: E402


def _frame(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01", periods=len(closes), freq="15min", tz="Asia/Taipei")
    close = np.asarray(closes, dtype=float)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": np.ones(len(close))},
        index=idx,
    )


def test_break_and_stack_enters() -> None:
    # 先緩漲，再緩跌讓 7/14/25 轉成空頭且收盤仍在 99/120 上，最後一根一次跌破兩條長均。
    up = list(np.linspace(100, 130, 140))
    drift = list(np.linspace(129.4, 124.0, 16))
    crash = [112.0]
    df = add_mas(_frame(up + drift + crash))
    sigs = detect_signals(df, "TESTUSDT")
    assert sigs, "expected at least one simultaneous break while stacked"
    s = sigs[0]
    assert s.ma7 < s.ma14 < s.ma25
    assert s.entry < s.ma99 and s.entry < s.ma120
    trades = simulate(df, sigs)
    assert trades
    assert trades[0].exit_reason in {"stop_loss", "take_profit", "time_stop", "eod"}


def test_break_without_stack_is_skipped() -> None:
    # 長均仍低、短均尚未空頭排列時，就算收盤跌破 99/120 也不進。
    closes = list(np.linspace(100, 120, 130))
    # 單根急殺跌破長均，但 MA7 仍可能高於 MA25 的時間很短；用緩跌前先確認漏斗。
    closes += [119.5, 119.2, 110.0]
    df = add_mas(_frame(closes))
    funnel: dict[str, int] = {}
    sigs = detect_signals(df, "TESTUSDT", funnel=funnel)
    # 允許沒訊號；若有訊號，必須同時滿足排列。
    for s in sigs:
        assert s.ma7 < s.ma14 < s.ma25
    assert funnel.get("break", 0) >= funnel.get("taken", 0)


def test_no_repeat_while_already_below() -> None:
    up = list(np.linspace(100, 128, 140))
    down = list(np.linspace(127, 100, 30))
    df = add_mas(_frame(up + down))
    sigs = detect_signals(df, "TESTUSDT")
    # 跌破後繼續待在均線下，不應每根都再發一次同時跌破。
    assert len(sigs) <= 2


if __name__ == "__main__":
    test_break_and_stack_enters()
    test_break_without_stack_is_skipped()
    test_no_repeat_while_already_below()
    print("ok")
