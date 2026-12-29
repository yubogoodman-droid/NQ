#!/usr/bin/env python3
"""離線單元測試：幣安多週期共振（5m + 15m/1H/4H）起跌做空策略。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binance_5m_ma120_reject_short import (  # noqa: E402
    PRESETS,
    add_indicators,
    detect_early_warning,
    detect_signals,
    is_in_ny_window,
    simulate,
)


def _make_df(
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    opens: list[float] | None = None,
    start: str = "2026-12-12 00:00",
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(closes), freq="5min", tz="Asia/Taipei")
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens, dtype=float) if opens is not None else np.r_[c[0], c[:-1]]
    h = np.asarray(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.003
    l = np.asarray(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.997
    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": np.full(len(c), 1000.0), "quote_vol": c * 1000.0},
        index=idx,
    )


def _synthetic_mtf_downtrend() -> tuple[pd.DataFrame, int]:
    """構造連續 5.5 天空頭下跌（暖身滿 4H MA25 與 1H MA60），於週四美東盤內出現 5m 反彈摸 MA120 破 MA60。"""
    # Start 2026-12-12 00:00 TPE -> 1680 bars later = 2026-12-17 20:00 TPE (週四 NY 07:00 ET)
    n_down = 1680
    down = list(np.linspace(90.0, 39.3, n_down))
    rebound = [39.6, 40.3, 41.2, 41.9, 41.8, 41.5, 41.2, 40.9, 40.65]
    breakdown = [40.10]
    waterfall = list(np.linspace(39.6, 34.0, 20)) + list(np.linspace(34.3, 39.5, 18))
    closes = down + rebound + breakdown + waterfall
    highs = [x * 1.005 for x in closes]
    lows = [x * 0.995 for x in closes]
    opens = [closes[0]] + closes[:-1]

    peak_i = n_down + 3
    highs[peak_i] = 41.35  # 觸及 5m MA120 (~40.94) 且壓在 MA200 (~42.09) 之下，風險約 4.2%
    brk_i = n_down + len(rebound)
    # 讓起跌根開在 MA60 之上、收在 MA60/25/30 之下
    df0 = add_indicators(_make_df(closes, highs=highs, lows=lows, opens=opens))
    ma60_prev = float(df0["ma60"].iloc[brk_i - 1])
    ma60_now = float(df0["ma60"].iloc[brk_i])
    closes[brk_i - 1] = ma60_prev + 0.15
    opens[brk_i] = ma60_now + 0.10
    closes[brk_i] = min(ma60_now, float(df0["ma25"].iloc[brk_i]), float(df0["ma30"].iloc[brk_i])) - 0.35
    highs[brk_i] = opens[brk_i] + 0.05
    lows[brk_i] = closes[brk_i] - 0.05
    df = add_indicators(_make_df(closes, highs=highs, lows=lows, opens=opens))
    return df, brk_i


def test_mtf_and_strict_trigger_and_split_exit() -> None:
    df, brk_i = _synthetic_mtf_downtrend()
    for pname in ("mtf", "mtf_strict", "mtf_all", "mtf_us"):
        sigs = detect_signals(df, "TESTUSDT", PRESETS[pname])
        assert any(s.bar_idx == brk_i for s in sigs), f"expected {pname} signal at bar {brk_i}"
        sig = [s for s in sigs if s.bar_idx == brk_i][0]
        assert sig.mtf_1h_ok is True
        assert sig.mtf_15m_ok is True
        assert sig.mtf_4h_ok is True
        trades = simulate(df, [sig], PRESETS[pname])
        assert len(trades) == 1
        assert trades[0].tp1_hit is True
        assert trades[0].pnl_net_pct > 0


def test_1h_bullish_blocks_mtf_signal() -> None:
    df, brk_i = _synthetic_mtf_downtrend()
    # 模擬大週期 1H 尚未轉空（1H 收盤高於 1H MA60）
    df_bull = df.copy()
    df_bull["c_1h"] = df_bull["m60_1h"] + 1.0
    sigs_mtf = detect_signals(df_bull, "TESTUSDT", PRESETS["mtf"])
    assert all(s.bar_idx != brk_i for s in sigs_mtf), "mtf must reject when 1H close >= 1H MA60"
    # 但無多週期濾網的 baseline 仍可偵測
    sigs_base = detect_signals(df_bull, "TESTUSDT", PRESETS["baseline"])
    assert any(s.bar_idx == brk_i for s in sigs_base)


def test_htf_zero_lookahead_alignment() -> None:
    # 21:00–21:55 的價格大幅拉升，但 21:00 這根 1H K 棒要到 22:00 才收盤完成
    idx = pd.date_range("2026-12-17 19:00", periods=48, freq="5min", tz="Asia/Taipei")
    closes = [100.0] * 24 + [120.0] * 12 + [110.0] * 12  # 19:00-20:55=100, 21:00-21:55=120, 22:00-22:55=110
    df = add_indicators(_make_df(closes, start="2026-12-17 19:00"))
    # 在 21:55 時，尚未看到 21:00–22:00 的收盤 120，看到的應是上一根（20:00–21:00）收盤 100
    assert df.loc[pd.Timestamp("2026-12-17 21:55", tz="Asia/Taipei"), "c_1h"] == 100.0
    # 到了 22:00 才看到剛收完的 21:00–22:00 收盤 120
    assert df.loc[pd.Timestamp("2026-12-17 22:00", tz="Asia/Taipei"), "c_1h"] == 120.0


def test_same_bar_stop_loss_priority() -> None:
    df, brk_i = _synthetic_mtf_downtrend()
    sig = [s for s in detect_signals(df, "TESTUSDT", PRESETS["mtf"]) if s.bar_idx == brk_i][0]
    df2 = df.copy()
    nxt = sig.bar_idx + 1
    df2.iloc[nxt, df2.columns.get_loc("high")] = sig.stop * 1.01
    df2.iloc[nxt, df2.columns.get_loc("low")] = sig.tp1 * 0.99
    trades = simulate(df2, [sig], PRESETS["mtf"])
    assert len(trades) == 1
    assert trades[0].exit_reason == "stop_loss"
    assert trades[0].pnl_net_pct < 0


def test_ny_dst_auto_alignment() -> None:
    # 冬令（12 月 EST=UTC-5）：NY 02:00–13:00 = 台北 15:00–02:00
    assert is_in_ny_window(pd.Timestamp("2026-12-17 14:55", tz="Asia/Taipei"), 2, 13) is False
    assert is_in_ny_window(pd.Timestamp("2026-12-17 15:00", tz="Asia/Taipei"), 2, 13) is True
    assert is_in_ny_window(pd.Timestamp("2026-12-18 01:55", tz="Asia/Taipei"), 2, 13) is True
    assert is_in_ny_window(pd.Timestamp("2026-12-18 02:00", tz="Asia/Taipei"), 2, 13) is False
    # 夏令（8 月 EDT=UTC-4）：NY 02:00–13:00 自動提早 1 小時 = 台北 14:00–01:00
    assert is_in_ny_window(pd.Timestamp("2026-08-21 13:55", tz="Asia/Taipei"), 2, 13) is False
    assert is_in_ny_window(pd.Timestamp("2026-08-21 14:00", tz="Asia/Taipei"), 2, 13) is True
    assert is_in_ny_window(pd.Timestamp("2026-08-22 00:55", tz="Asia/Taipei"), 2, 13) is True
    assert is_in_ny_window(pd.Timestamp("2026-08-22 01:00", tz="Asia/Taipei"), 2, 13) is False
    # 週末不進場
    assert is_in_ny_window(pd.Timestamp("2026-12-19 22:00", tz="Asia/Taipei"), 2, 13) is False


def test_early_warning_respects_1h_resonance() -> None:
    df, brk_i = _synthetic_mtf_downtrend()
    warns = [detect_early_warning(df, i) for i in range(brk_i - 8, brk_i + 2)]
    assert any(w is not None for w in warns)
    # 若 1H 轉多則不應發空頭預警
    df_bull = df.copy()
    df_bull["c_1h"] = df_bull["m60_1h"] + 1.0
    warns_bull = [detect_early_warning(df_bull, i) for i in range(brk_i - 8, brk_i + 2)]
    assert all(w is None for w in warns_bull)


if __name__ == "__main__":
    test_mtf_and_strict_trigger_and_split_exit()
    test_1h_bullish_blocks_mtf_signal()
    test_htf_zero_lookahead_alignment()
    test_same_bar_stop_loss_priority()
    test_ny_dst_auto_alignment()
    test_early_warning_respects_1h_resonance()
    print("all tests passed")
