#!/usr/bin/env python3
"""Synthetic tests for NQ 5m 破翻回踩 MA20 (no Yahoo)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nq.ma20_retest import (  # noqa: E402
    TradeResult,
    detect_kwargs,
    detect_signals,
    near_falling_5m_ma20_ma30,
    near_falling_5m_ma60,
    points_as_price,
    quality_at_entry,
    simulate,
    simulate_kwargs,
    sma,
    summarize_trades,
)
from nq_5m_ma20_retest import (  # noqa: E402
    ET,
    bars_from_bingx_rows,
    parse_period_days,
    parse_taipei_window,
    resample_ohlc,
    risk_stats,
    write_html_report,
)


def test_parse_period_days() -> None:
    assert parse_period_days("8d") == 8
    assert parse_period_days("30d") == 30
    assert parse_period_days("1mo") == 30
    assert parse_period_days("4w") == 28


def test_taipei_window_and_risk_stats() -> None:
    start, end = parse_taipei_window("2026-11-03", "2026-12-02")
    assert start.isoformat().startswith("2026-11-03")
    assert end.isoformat().startswith("2026-12-03")
    assert start.tzinfo is not None

    class T:
        def __init__(self, pnl, entry, stop):
            self.pnl_points = pnl
            self.entry_price = entry
            self.stop_price = stop

    stats = risk_stats([T(10.0, 110.0, 100.0), T(-30.0, 100.0, 80.0)])
    assert abs(stats["total_r"] - (1.0 - 1.5)) < 1e-9
    assert abs(stats["avg"] - (-10.0)) < 1e-9
    assert stats["max_loss"] == -30.0
    assert abs(stats["max_dd"] - 30.0) < 1e-9


def test_quality_at_entry() -> None:
    assert quality_at_entry(20.0, 19.0, 18.0, 2.0)[1] == "A"
    assert quality_at_entry(20.0, 21.0, 18.0, -1.0)[1] == "B"
    assert quality_at_entry(10.0, 11.0, 12.0, -1.0)[1] == "C"


def test_near_falling_5m_ma60() -> None:
    assert near_falling_5m_ma60(29060.0, 29080.0, -8.0, 40.0)
    assert not near_falling_5m_ma60(29060.0, 29080.0, 8.0, 40.0)
    assert not near_falling_5m_ma60(29060.0, 29180.0, -8.0, 40.0)
    assert not near_falling_5m_ma60(29060.0, 29080.0, -8.0, 0.0)


def test_near_falling_5m_ma20_ma30() -> None:
    # 08-18 10:34 #9: below falling MA20 < MA30 < MA60, MA30 40.4 pts away
    assert near_falling_5m_ma20_ma30(
        29651.0, 29676.7, -19.9, 29691.4, -22.8, 45.0, 29715.0, -11.0
    )
    # 40-pt cap misses #9 (MA30 is 40.4)
    assert not near_falling_5m_ma20_ma30(
        29651.0, 29676.7, -19.9, 29691.4, -22.8, 40.0, 29715.0, -11.0
    )
    # 08-24 07:27: MA20/MA30 tight but MA60 below MA30 and rising — keep
    assert not near_falling_5m_ma20_ma30(
        29185.75, 29205.2, -15.7, 29212.1, -8.1, 45.0, 29197.0, 0.8
    )
    # 08-24 10:50 already above 5m MA20 — keep
    assert not near_falling_5m_ma20_ma30(
        29094.25, 29064.8, -45.8, 29115.0, -32.9, 45.0, 29164.4, -16.6
    )
    # 07-29 deep dump: MA30 47.6 pts away — keep
    assert not near_falling_5m_ma20_ma30(
        27512.25, 27535.6, -24.4, 27559.8, -63.6, 45.0, 27730.3, -50.8
    )
    # MA20 rising — keep
    assert not near_falling_5m_ma20_ma30(
        29651.0, 29676.7, 3.0, 29691.4, -22.8, 45.0, 29715.0, -11.0
    )
    # filter off
    assert not near_falling_5m_ma20_ma30(
        29651.0, 29676.7, -19.9, 29691.4, -22.8, 0.0, 29715.0, -11.0
    )


def test_skips_hug_falling_5m_ma60() -> None:
    df = _range_then_dump_reclaim_retest()
    open_sigs = detect_signals(df, session="day", ma60_5m_near=0.0)
    assert open_sigs
    sig = open_sigs[0]
    dist = abs(sig.entry_price - sig.ma60_5m)
    assert dist > 40.0, "08-24 style retest should sit well below 5m MA60"
    default = detect_signals(df, session="day")
    assert default, "40-pt 5m MA60 filter must keep the blue-circle style fill"
    if sig.ma60_5m_slope < 0:
        funnel: dict = {}
        blocked = detect_signals(df, session="day", ma60_5m_near=dist + 1.0, funnel=funnel)
        assert not blocked
        assert funnel.get("skip_ma60", 0) >= 1


def test_sma() -> None:
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = sma(arr, 3)
    assert np.isnan(out[1])
    assert abs(out[2] - 2.0) < 1e-9


def test_summarize_trades() -> None:
    class T:
        def __init__(self, pnl: float, quality: str = "A"):
            self.pnl_points = pnl
            self.quality = quality

    stats = summarize_trades([T(10.0, "A"), T(-4.0, "B"), T(2.0, "A")])
    assert stats["count"] == 3
    assert stats["wins"] == 2
    assert abs(stats["total_points"] - 8.0) < 1e-9


def _range_then_dump_reclaim_retest(n: int = 220) -> pd.DataFrame:
    """2h 盤整 → 破底 → 收復 MA20 → 離開 → 回踩（對齊 08-24 藍圈節奏）。

    06:30 起算：bar 90≈14:00 破底，bar 108≈15:30 回踩，落在 RTH。
    """
    close = np.full(n, 29200.0)
    high = np.full(n, 29204.0)
    low = np.full(n, 29196.0)
    for i in range(n):
        close[i] = 29200.0 + (3.0 if i % 2 == 0 else -2.0)
        high[i] = close[i] + 4.0
        low[i] = max(close[i] - 4.0, 29190.0)

    # dump → trough 28946.75
    path = [
        (90, 29120.0, 18.0, 8.0),
        (91, 29070.0, 18.0, 8.0),
        (92, 28980.0, 18.0, 8.0),
        (93, 28955.0, 18.0, 8.0),
        (94, 28950.0, 18.0, 3.25),
        (95, 28980.0, 18.0, 8.0),
        (96, 28990.0, 18.0, 8.0),
        (97, 28978.0, 18.0, 8.0),
        (98, 29012.0, 12.0, 14.0),
        (99, 29076.0, 12.0, 14.0),
        (100, 29081.0, 12.0, 14.0),
        (101, 29085.0, 12.0, 14.0),
        (102, 29106.0, 12.0, 14.0),
        (103, 29120.0, 10.0, 8.0),
        (104, 29128.0, 10.0, 8.0),
        (105, 29122.0, 10.0, 8.0),
        (106, 29110.0, 8.0, 10.0),
        (107, 29090.0, 8.0, 12.0),
        (108, 29070.0, 15.0, 8.0),  # 回踩：低點貼 MA20，不刺穿太多
    ]
    for i, px, up, dn in path:
        close[i] = px
        high[i] = px + up
        low[i] = px - dn
    low[94] = 28946.75

    for i in range(109, n):
        close[i] = close[i - 1] + 6.0
        high[i] = close[i] + 5.0
        low[i] = close[i] - 5.0

    idx = pd.date_range("2026-08-24 06:30", periods=n, freq="5min", tz=ET)
    return pd.DataFrame(
        {
            "Open": np.r_[close[0], close[:-1]],
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(n, 200.0),
        },
        index=idx,
    )


def test_detects_retest_not_reclaim() -> None:
    df = _range_then_dump_reclaim_retest()
    sigs = detect_signals(df, session="day")
    assert sigs, "expected a 回踩 MA20 signal on the synthetic dump"
    sig = sigs[0]
    assert sig.entry_idx > sig.reclaim_idx
    assert sig.reclaim_idx > sig.trough_idx
    assert sig.entry_idx - sig.reclaim_idx >= 3
    assert sig.entry_price > sig.stop_price
    # 進場應靠近 MA20，而不是收復當根遠拋
    assert abs(sig.entry_price - sig.ma20) < 80.0
    assert df["Low"].iloc[sig.entry_idx] <= sig.ma20 + 8.0 + 1e-6


def test_no_entry_if_never_leaves_ma20() -> None:
    df = _range_then_dump_reclaim_retest()
    # hug MA20 after reclaim: never put 3 bars with low > MA20+10
    sigs = detect_signals(df, session="day", leave_bars=3, leave_buffer=80.0)
    assert not sigs


def test_simulate_exits() -> None:
    df = _range_then_dump_reclaim_retest()
    sigs = detect_signals(df, session="day")
    trades = simulate(df, sigs)
    assert trades
    assert isinstance(trades[0], TradeResult)
    assert trades[0].exit_idx >= trades[0].entry_idx


def test_write_html_report(tmp_path: Path | None = None) -> None:
    df = _range_then_dump_reclaim_retest()
    sigs = detect_signals(df, session="day")
    trades = simulate(df, sigs)
    out = Path("/tmp/nq_5m_ma20_test.html") if tmp_path is None else Path(tmp_path) / "r.html"
    path = write_html_report(out, df, trades, "NQ=F", "demo")
    text = path.read_text(encoding="utf-8")
    assert "回踩 MA20" in text
    assert "5m MA60" in text
    assert "日盤" in text
    assert "全時段" not in text
    if trades:
        assert "<img src='img/" in text
        img_dir = path.parent / "img"
        assert any(img_dir.glob("t01_*.png")), "expected a static trade PNG"


def _1m_range_dump_reclaim_retest(n: int = 420) -> pd.DataFrame:
    """1m 版：盤整 → 破底 → 收復 → 離開 15 根 → 回踩。"""
    close = np.full(n, 29200.0)
    high = np.full(n, 29204.0)
    low = np.full(n, 29196.0)
    for i in range(n):
        close[i] = 29200.0 + (3.0 if i % 2 == 0 else -2.0)
        high[i] = close[i] + 4.0
        low[i] = max(close[i] - 4.0, 29190.0)

    path = [
        (200, 29120.0, 18.0, 8.0),
        (201, 29070.0, 18.0, 8.0),
        (202, 28980.0, 18.0, 8.0),
        (203, 28955.0, 18.0, 8.0),
        (204, 28950.0, 18.0, 3.25),
        (205, 28980.0, 18.0, 8.0),
        (206, 28990.0, 18.0, 8.0),
        (207, 28978.0, 18.0, 8.0),
        (208, 29012.0, 12.0, 14.0),
        (209, 29076.0, 12.0, 14.0),
        (210, 29081.0, 12.0, 14.0),
        (211, 29085.0, 12.0, 14.0),
        (212, 29106.0, 12.0, 14.0),
    ]
    for i, px, up, dn in path:
        close[i] = px
        high[i] = px + up
        low[i] = px - dn
    low[204] = 28946.75

    for j in range(8):
        i = 213 + j
        px = 29110.0
        close[i] = px
        high[i] = px + 8.0
        low[i] = px - 4.0

    retest_i = 221
    close[retest_i] = 29095.0
    high[retest_i] = 29105.0
    low[retest_i] = 29078.0

    for i in range(retest_i + 1, n):
        close[i] = close[i - 1] + 1.2
        high[i] = close[i] + 4.0
        low[i] = close[i] - 4.0

    idx = pd.date_range("2026-08-24 06:30", periods=n, freq="1min", tz=ET)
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


def test_1m_preset_detects_retest() -> None:
    df = _1m_range_dump_reclaim_retest()
    sigs = detect_signals(df, **detect_kwargs("1m", session="day"))
    assert sigs, "expected a 1m 回踩 MA20 signal"
    sig = sigs[0]
    assert sig.entry_idx > sig.reclaim_idx
    assert sig.entry_idx - sig.reclaim_idx >= 8
    assert sig.entry_price > sig.stop_price
    trades = simulate(df, sigs, **simulate_kwargs("1m"))
    assert trades
    assert trades[0].exit_idx >= trades[0].entry_idx
    df5 = resample_ohlc(df)
    assert len(df5) > 20
    out = Path("/tmp/nq_1m_ma20_5m_compare.html")
    path = write_html_report(out, df, trades, "NQ=F", "demo", interval="1m", df_5m=df5)
    text = path.read_text(encoding="utf-8")
    assert "進場當下 5分K" in text
    assert "5m MA20" in text
    assert any((path.parent / "img").glob("t5m*.png")), "expected a 5m comparison PNG"


def test_points_as_price_and_bingx_rows() -> None:
    # 70 NQ points at the 27000 basis is about 0.26% of price. ×3 matches a TQQQ move.
    assert abs(points_as_price(70, 27000, 27000, 1) - 70) < 1e-9
    assert abs(points_as_price(70, 54, 27000, 1) - 70 / 27000 * 54) < 1e-9
    assert abs(points_as_price(10, 60, 27000, 3) - 10 / 27000 * 3 * 60) < 1e-9
    assert points_as_price(10, 60, 0, 3) == 10
    rows = [
        {"open": "51.69", "close": "51.70", "high": "51.72", "low": "51.66", "volume": "3.6", "time": 1_780_000_060_000},
        {"open": "51.60", "close": "51.69", "high": "51.72", "low": "51.57", "volume": "3.4", "time": 1_780_000_120_000},
    ]
    df = bars_from_bingx_rows(rows)
    assert list(df["Close"]) == [51.70, 51.69]
    assert df.index.is_monotonic_increasing
    assert str(df.index.tz) == "America/New_York"


def test_detect_kwargs_intervals() -> None:
    d1 = detect_kwargs("1m")
    d5 = detect_kwargs("5m")
    assert d1["lookback"] == 120
    assert d5["lookback"] == 24
    assert d1["leave_bars"] == 8
    assert d5["leave_bars"] == 3
    assert d1["min_break_depth"] == 10.0
    assert d1["fail_below"] == 40.0
    assert d1["ma60_5m_near"] == 40.0
    assert d5["ma60_5m_near"] == 40.0
    assert d1["ma20_5m_near"] == 45.0
    assert d5["ma20_5m_near"] == 0.0
    s1 = simulate_kwargs("1m")
    assert s1["ma_exit_after"] == 60


def main() -> int:
    test_parse_period_days()
    test_taipei_window_and_risk_stats()
    test_quality_at_entry()
    test_near_falling_5m_ma60()
    test_near_falling_5m_ma20_ma30()
    test_skips_hug_falling_5m_ma60()
    test_sma()
    test_summarize_trades()
    test_detects_retest_not_reclaim()
    test_no_entry_if_never_leaves_ma20()
    test_simulate_exits()
    test_write_html_report()
    test_points_as_price_and_bingx_rows()
    test_detect_kwargs_intervals()
    test_1m_preset_detects_retest()
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
