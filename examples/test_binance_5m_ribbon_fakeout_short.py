#!/usr/bin/env python3
"""離線單元測試：幣安 5m 均線糾結假突破 → 破帶轉空加速策略（SOXL 型）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binance_5m_ribbon_fakeout_short import (  # noqa: E402
    PRESETS,
    add_indicators,
    detect_early_warning,
    detect_signals,
    is_market_open_tradfi,
    simulate,
)


def _make_df(
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    opens: list[float] | None = None,
    start: str = "2026-12-22 06:10",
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


def _synthetic_fakeout_waterfall(start: str = "2026-12-22 06:10") -> tuple[pd.DataFrame, int, int]:
    """構造完整 SOXL 12/28 型結構：大週期緩跌暖身 → 長均線糾結橫盤 → 向上假突破 → 長黑貫穿破帶 → 壓盤短均下穿 → 二段破底瀑布。"""
    # Start 2026-12-22 06:10 TPE -> bar 1763 = 2026-12-28 09:05 TPE（週日 20:05 ET 夜盤開盤時段）
    # 1. 前 1500 根從 43.0 緩跌至 38.4（讓 4H MA25 與 1H MA60 位於 38.4 上方）
    down = list(np.linspace(43.0, 38.45, 1500))
    # 2. 接著 230 根在 38.40 附近緊密橫盤（讓 5m MA60/99/120/200 全部收斂到 ~38.40，帶寬 < 0.2%）
    flat = [38.40 + 0.03 * np.sin(k * 0.4) for k in range(230)]
    # 3. 向上假突破 12 根：急拉到 39.30（高出帶上緣 +2.3%），做雙頂
    fakeout = [38.90, 39.25, 39.10, 39.05, 39.00, 39.02, 39.15, 39.22, 39.18, 39.05, 38.80, 38.48]
    # 4. 長黑貫穿破帶（階段一預警點）
    first_break_i = len(down) + len(flat) + len(fakeout)
    first_break = [38.05]
    # 5. 壓在長均線帶 (~38.42) 下方整理 20 根，讓 MA7/14/25/30 陸續下穿至帶下方（形成短均空頭排列）
    shelf = [
        38.18, 38.22, 38.15, 38.12, 38.10, 38.08, 38.12, 38.06, 38.04, 38.02,
        38.05, 38.00, 37.98, 37.96, 37.95, 37.92, 37.90, 37.88, 37.92, 37.95,
    ]
    # 6. 二段破底起跌根（強陰線收破整理低點）
    entry_i = first_break_i + len(first_break) + len(shelf)
    entry_bar = [37.55]
    # 7. 後續瀑布殺至 35.00（觸發 2R TP1），再反彈突破 MA25 觸發追蹤平倉
    waterfall = list(np.linspace(37.20, 35.00, 16)) + list(np.linspace(35.30, 38.20, 18))

    closes = down + flat + fakeout + first_break + shelf + entry_bar + waterfall
    opens = [closes[0]] + closes[:-1]
    highs = [max(o, c) + 0.04 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 0.04 for o, c in zip(opens, closes)]

    # 讓假突破高點觸及 39.35
    highs[len(down) + len(flat) + 1] = 39.35
    # 讓階段一破帶根為強陰線（開在帶內，收在所有均線之下）
    opens[first_break_i] = 38.48
    highs[first_break_i] = 38.50
    lows[first_break_i] = 38.03
    # 讓二段破底根為強實體陰線且維持合理 ATR（振幅加大）
    for k in range(entry_i - 14, entry_i):
        highs[k] = max(opens[k], closes[k]) + 0.12
        lows[k] = min(opens[k], closes[k]) - 0.12
    opens[entry_i] = 37.98
    highs[entry_i] = 38.00
    lows[entry_i] = 37.54
    closes[entry_i] = 37.55

    df = add_indicators(_make_df(closes, highs=highs, lows=lows, opens=opens, start=start))
    # 確保大週期 1H 與 4H 在起跌當下呈現空頭（已收盤 1H < 1H MA60 且 4H < 4H MA25）
    df["c_1h"] = df["m60_1h"] - 0.25
    df["c_4h"] = df["m25_4h"] - 0.35
    return df, first_break_i, entry_i


def test_presets_trigger_and_split_exit() -> None:
    df, _, entry_i = _synthetic_fakeout_waterfall()
    for pname in ("baseline", "ribbon_5m", "mtf_4h", "mtf_1h4h"):
        sigs = detect_signals(df, "SOXLUSDT", PRESETS[pname])
        assert any(s.bar_idx == entry_i for s in sigs), f"expected {pname} signal at bar {entry_i}"
        sig = [s for s in sigs if s.bar_idx == entry_i][0]
        assert sig.fakeout_pct >= 0.70
        assert sig.cur_ribbon_spread_pct <= 0.85
        assert sig.mtf_1h_ok is True
        assert sig.mtf_4h_ok is True
        trades = simulate(df, [sig], PRESETS[pname])
        assert len(trades) == 1
        assert trades[0].tp1_hit is True
        assert trades[0].pnl_net_pct > 0

    # 落在週末休市時段（2026-12-28 02:55 TPE = 週日 13:55 ET）應被 ribbon_5m 濾除，但 baseline 不濾除
    df_wknd, _, wknd_i = _synthetic_fakeout_waterfall(start="2026-12-22 00:00")
    assert all(s.bar_idx != wknd_i for s in detect_signals(df_wknd, "SOXLUSDT", PRESETS["ribbon_5m"]))
    assert any(s.bar_idx == wknd_i for s in detect_signals(df_wknd, "SOXLUSDT", PRESETS["baseline"]))


def test_htf_bullish_blocks_mtf_presets() -> None:
    df, _, entry_i = _synthetic_fakeout_waterfall()
    df_bull_1h = df.copy()
    df_bull_1h["c_1h"] = df_bull_1h["m60_1h"] + 0.50
    assert all(s.bar_idx != entry_i for s in detect_signals(df_bull_1h, "SOXLUSDT", PRESETS["mtf_1h4h"]))
    # 但只看 4H 的 mtf_4h 與純 5m 的 ribbon_5m 仍可觸發
    assert any(s.bar_idx == entry_i for s in detect_signals(df_bull_1h, "SOXLUSDT", PRESETS["mtf_4h"]))
    assert any(s.bar_idx == entry_i for s in detect_signals(df_bull_1h, "SOXLUSDT", PRESETS["ribbon_5m"]))

    df_bull_4h = df.copy()
    df_bull_4h["c_4h"] = df_bull_4h["m25_4h"] + 0.50
    assert all(s.bar_idx != entry_i for s in detect_signals(df_bull_4h, "SOXLUSDT", PRESETS["mtf_4h"]))
    assert all(s.bar_idx != entry_i for s in detect_signals(df_bull_4h, "SOXLUSDT", PRESETS["mtf_1h4h"]))


def test_htf_zero_lookahead_alignment() -> None:
    # 08:00–08:55 的價格大幅拉升，但這根 1H K 棒要到 09:00 才收盤完成
    closes = [100.0] * 24 + [125.0] * 12 + [115.0] * 12  # 06:00-07:55=100, 08:00-08:55=125, 09:00-09:55=115
    df = add_indicators(_make_df(closes, start="2026-12-28 06:00"))
    # 在 08:55 時仍只能看到上一根已收盤的 07:00–08:00 收盤價 100
    assert df.loc[pd.Timestamp("2026-12-28 08:55", tz="Asia/Taipei"), "c_1h"] == 100.0
    # 到 09:00 才看到剛收盤的 08:00–09:00 收盤價 125
    assert df.loc[pd.Timestamp("2026-12-28 09:00", tz="Asia/Taipei"), "c_1h"] == 125.0


def test_same_bar_stop_loss_priority() -> None:
    df, _, entry_i = _synthetic_fakeout_waterfall()
    sig = [s for s in detect_signals(df, "SOXLUSDT", PRESETS["mtf_1h4h"]) if s.bar_idx == entry_i][0]
    df2 = df.copy()
    nxt = sig.bar_idx + 1
    df2.iloc[nxt, df2.columns.get_loc("high")] = sig.stop * 1.01
    df2.iloc[nxt, df2.columns.get_loc("low")] = sig.tp1 * 0.99
    trades = simulate(df2, [sig], PRESETS["mtf_1h4h"])
    assert len(trades) == 1
    assert trades[0].exit_reason == "stop_loss"
    assert trades[0].pnl_net_pct < 0


def test_weekend_closed_filter_and_overnight_open() -> None:
    # 冬令（12 月 EST=UTC-5）：
    # 週五 16:55 ET (= 週六 05:55 TPE) 仍在盤後交易中 -> True
    assert is_market_open_tradfi(pd.Timestamp("2026-12-26 05:55", tz="Asia/Taipei")) is True
    # 週五 17:00 ET (= 週六 06:00 TPE) 休市 -> False
    assert is_market_open_tradfi(pd.Timestamp("2026-12-26 06:00", tz="Asia/Taipei")) is False
    # 週日 17:55 ET (= 週一 06:55 TPE) 尚未開夜盤 -> False
    assert is_market_open_tradfi(pd.Timestamp("2026-12-28 06:55", tz="Asia/Taipei")) is False
    # 週日 18:00 ET (= 週一 07:00 TPE) 開盤 -> True；截圖 2026-12-28 09:05 TPE (= 週日 20:05 ET) -> True
    assert is_market_open_tradfi(pd.Timestamp("2026-12-28 07:00", tz="Asia/Taipei")) is True
    assert is_market_open_tradfi(pd.Timestamp("2026-12-28 09:05", tz="Asia/Taipei")) is True


def test_early_warning_full_ribbon_breakdown() -> None:
    df, first_break_i, _ = _synthetic_fakeout_waterfall()
    warn = detect_early_warning(df, first_break_i)
    assert warn is not None, f"expected early warning at full-ribbon breakdown bar {first_break_i}"
    assert warn["fakeout_pct"] >= 0.70


if __name__ == "__main__":
    test_presets_trigger_and_split_exit()
    test_htf_bullish_blocks_mtf_presets()
    test_htf_zero_lookahead_alignment()
    test_same_bar_stop_loss_priority()
    test_weekend_closed_filter_and_overnight_open()
    test_early_warning_full_ribbon_breakdown()
    print("all tests passed")
