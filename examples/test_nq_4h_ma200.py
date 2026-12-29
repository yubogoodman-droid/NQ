#!/usr/bin/env python3
"""Synthetic tests for NQ 1m 破4h低 → 站上 MA200（不打 Yahoo）。"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nq_4h_ma200 import (  # noqa: E402
    ET,
    TradeResult,
    as_tpe,
    detect_signals,
    entries_between,
    fmt_entry,
    parse_period_days,
    nq_point_pct,
    quality_from_setup,
    risk_stats,
    simulate,
    sma,
    summarize_trades,
    write_html_report,
)


def test_parse_period_days() -> None:
    assert parse_period_days("8d") == 8
    assert parse_period_days("30d") == 30
    assert parse_period_days("1mo") == 30


def test_nq_point_pct_and_quality_thresholds() -> None:
    assert abs(nq_point_pct(70) * 100 - 0.259259) < 1e-4
    assert abs(nq_point_pct(12) * 100 - 0.044444) < 1e-4
    assert nq_point_pct(12, leverage=3) == nq_point_pct(12) * 3
    # 深度過門檻、45 根內、站上均線，三項都過是 A
    assert quality_from_setup(0.001, 30, 0.001, depth_min=nq_point_pct(20), over_min=nq_point_pct(8))[1] == "A"
    # 只有深度過，根數和均線距離都不過，是 B
    assert quality_from_setup(0.001, 50, 0.0, depth_min=nq_point_pct(20), over_min=nq_point_pct(8))[1] == "B"


def test_quality_from_setup() -> None:
    assert quality_from_setup(37.0, 32, 7.0)[1] == "A"
    assert quality_from_setup(10.0, 50, 3.0)[1] == "C"
    assert quality_from_setup(25.0, 50, 3.0)[1] == "B"


def test_sma() -> None:
    out = sma(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3)
    assert np.isnan(out[1])
    assert abs(out[2] - 2.0) < 1e-9


def _make_sep29_like(n: int = 520) -> pd.DataFrame:
    """Slow grind so 5m MAs are stacked, flush a 4h low, then climb back through MA200."""
    close = np.zeros(n, dtype=float)
    close[0] = 30380.0
    break_i = 310
    for i in range(1, break_i):
        close[i] = close[i - 1] + 0.22 + (0.8 if i % 2 == 0 else -0.5)
    low = close.copy() - 2.0
    high = close.copy() + 2.0
    floor = float(np.min(close[80:break_i])) - 8.0
    for i in range(80, break_i):
        low[i] = min(float(close[i] - 1.0), floor)
    flush = floor - 28.0
    close[break_i] = flush + 18.0
    low[break_i] = flush
    high[break_i] = close[break_i] + 6.0
    close[break_i + 1] = flush + 10.0
    low[break_i + 1] = flush + 2.0
    high[break_i + 1] = close[break_i + 1] + 5.0
    px = float(close[break_i + 1])
    for i in range(break_i + 2, n):
        px += 6.5
        close[i] = px
        low[i] = px - 3.0
        high[i] = px + 3.0
    idx = pd.date_range("2026-09-29 00:00", periods=n, freq="1min", tz=ET)
    return pd.DataFrame(
        {
            "Open": np.r_[close[0], close[:-1]],
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(n, 80.0),
        },
        index=idx,
    )


def test_detects_sep29_like() -> None:
    df = _make_sep29_like()
    sigs = detect_signals(df)
    assert sigs, "expected a 4h-break → MA200 stack signal"
    sig = sigs[0]
    assert sig.entry_idx > sig.break_idx
    assert sig.bars_to_entry <= 60
    assert sig.entry_price > sig.ma200
    assert sig.ma5 > sig.ma10 > sig.ma20 > sig.ma30
    assert sig.m5_ma5 > sig.m5_ma10 > sig.m5_ma20 > sig.m5_ma30
    assert sig.break_low <= 30380.0


def test_no_signal_without_ma200() -> None:
    df = _make_sep29_like().copy()
    # flatten the bounce so price never recaptures MA200
    close = df["Close"].to_numpy(float).copy()
    close[312:] = 30390.0
    df["Close"] = close
    df["High"] = np.maximum(df["High"].to_numpy(float), close)
    df["Low"] = np.minimum(df["Low"].to_numpy(float), close)
    sigs = detect_signals(df)
    assert not sigs


def test_no_signal_without_5m_stack() -> None:
    """1m 很快站上 MA200，但反彈太短，五分均線排不起來。"""
    df = _make_sep29_like(n=360).copy()
    close = df["Close"].to_numpy(float).copy()
    # after a brief pop, flatten so 5m MAs stay tangled / not stacked
    close[322:] = 30420.0
    df["Close"] = close
    df["High"] = np.maximum(df["High"].to_numpy(float), close)
    df["Low"] = np.minimum(df["Low"].to_numpy(float), close)
    sigs = detect_signals(df)
    assert not sigs


def test_window_keeps_taipei_entries() -> None:
    df = _make_sep29_like()
    sigs = detect_signals(df)
    trades = simulate(df, sigs, max_hold=30)
    assert trades
    entry = as_tpe(df.index[trades[0].entry_idx])
    kept = entries_between(df, trades, entry, entry + timedelta(minutes=1))
    assert kept == [trades[0]]
    assert entries_between(df, trades, entry + timedelta(days=1), entry + timedelta(days=2)) == []
    stats = risk_stats(trades)
    assert stats["max_dd"] + 1e-9 >= 0
    assert abs(stats["max_loss"] - min(t.pnl_points for t in trades)) < 1e-9


def test_simulate_and_html(tmp_path: Path | None = None) -> None:
    df = _make_sep29_like()
    sigs = detect_signals(df)
    trades = simulate(df, sigs, preopen_flat=False)
    assert trades
    assert isinstance(trades[0], TradeResult)
    stats = summarize_trades(trades)
    assert stats["count"] >= 1
    out = Path("/tmp/nq_4h_ma200_test.html") if tmp_path is None else Path(tmp_path) / "r.html"
    path = write_html_report(out, df, trades, "NQ=F", "demo")
    text = path.read_text(encoding="utf-8")
    assert "破4小時低" in text
    assert "MA200" in text
    assert "五分" in text
    msg = fmt_entry(df, sigs[0])
    assert "破4h低" in msg
    assert "5m排列" in msg


def main() -> int:
    test_parse_period_days()
    test_nq_point_pct_and_quality_thresholds()
    test_quality_from_setup()
    test_sma()
    test_detects_sep29_like()
    test_no_signal_without_ma200()
    test_no_signal_without_5m_stack()
    test_window_keeps_taipei_entries()
    test_simulate_and_html()
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
