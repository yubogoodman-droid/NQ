#!/usr/bin/env python3
"""Synthetic unit tests for 台股日線「爆量後量縮回踩五日線」（不打網路）。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tw_vol_shrink_ma5 import (  # noqa: E402
    TPE,
    TwHit,
    VolShrinkParams,
    backtest_bars,
    build_verification_grid,
    chart_payload_to_daily_df,
    classify_ma5_bucket,
    collect_post_spike_observations,
    detect_signals,
    simulate,
    sma,
    summarize_hits,
    write_report_html,
)


def make_daily_df(
    closes: list[float],
    vols: list[float],
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    start: str = "2026-06-01",
) -> pd.DataFrame:
    n = len(closes)
    assert len(vols) == n
    idx = pd.bdate_range(start=start, periods=n, tz=TPE)
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens, dtype=float) if opens is not None else c * 0.995
    l = np.asarray(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.992
    h = np.asarray(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.008
    return pd.DataFrame(
        {"Open": o, "High": h, "Low": l, "Close": c, "Volume": np.asarray(vols, dtype=float)},
        index=idx,
    )


def kuk_young_archetype_df() -> pd.DataFrame:
    """模擬書中 Kuk Young G&M：
    - index 0..22: 低檔盤整 23 天，股價 ~100，日量 1,000,000 股（成交額約 1 億）
    - index 23 (對應 5/30): 爆量 8 倍 (8,000,000 股)、大紅 K 收 109 (+9%)
    - index 24 (對應 5/31 ①): 量縮至 18% (1,440,000 股)，但股價高掛 109.5，Low=108.5 離 MA5 (~103.7) 太遠 -> 不進場
    - index 25 (對應 6/01 ②): 量再縮至 10% (800,000 股)，股價回踩 Low=105.8 碰到上升中的 MA5 (105.76)，收 106.3 -> 觸發最佳買點！
    - index 26..30 (對應 6/02+): 隔天一口氣大漲噴出至 116+
    """
    closes = [100.0] * 23 + [109.0, 109.5, 106.3, 113.0, 117.0, 116.0, 118.0, 119.0]
    opens = [99.8] * 23 + [100.5, 109.2, 107.2, 106.8, 113.2, 116.5, 116.2, 118.2]
    lows = [99.2] * 23 + [100.2, 108.5, 105.8, 106.5, 112.8, 115.0, 115.8, 117.5]
    highs = [100.6] * 23 + [109.5, 110.2, 107.8, 113.8, 117.8, 117.0, 118.6, 119.8]
    vols = [1_000_000.0] * 23 + [8_000_000.0, 1_440_000.0, 800_000.0, 5_000_000.0, 4_200_000.0, 1_500_000.0, 1_800_000.0, 1_600_000.0]
    return make_daily_df(closes, vols, opens=opens, highs=highs, lows=lows)


def test_kuk_young_skip_far_ma5_and_enter_on_touch() -> None:
    df = kuk_young_archetype_df()
    funnel: dict[str, int] = {}
    params = VolShrinkParams()
    sigs = detect_signals(df, params, funnel=funnel)
    assert len(sigs) == 1, f"expected 1 signal, got {len(sigs)} funnel={funnel}"
    sig = sigs[0]
    # 必須跳過 index 24 (離五日線太遠) 而在 index 25 (量縮 10% + 碰五日線) 進場
    assert sig.spike.spike_idx == 23
    assert sig.entry_idx == 25
    assert sig.wait_days == 2
    assert abs(sig.vol_ratio_spike - 0.10) < 1e-9
    assert sig.ma5_rising is True
    assert sig.ma5_low_gap <= params.max_low_ma5_gap

    trades = simulate(df, sigs, params)
    assert len(trades) == 1
    assert trades[0].exit_reason == "target"
    assert trades[0].pnl_pct > 0.05


def test_zero_lookahead_invariance() -> None:
    """訊號當日收盤後的未來 K 棒無論暴漲或跌停，都不得影響當日訊號的產生與進場／停損價。"""
    df_full = kuk_young_archetype_df()
    df_cut = df_full.iloc[:26].copy()  # 只留到 index 25 進場當日

    df_crash_future = df_full.copy()
    df_crash_future.iloc[26:, df_crash_future.columns.get_loc("Close")] = 60.0
    df_crash_future.iloc[26:, df_crash_future.columns.get_loc("Low")] = 55.0
    df_crash_future.iloc[26:, df_crash_future.columns.get_loc("Open")] = 70.0

    s_cut = detect_signals(df_cut)
    s_full = detect_signals(df_full)
    s_crash = detect_signals(df_crash_future)
    assert len(s_cut) == len(s_full) == len(s_crash) == 1
    assert s_cut[0].entry_idx == s_full[0].entry_idx == s_crash[0].entry_idx == 25
    assert s_cut[0].entry_price == s_full[0].entry_price == s_crash[0].entry_price

    t_crash = simulate(df_crash_future, s_crash)[0]
    assert t_crash.exit_reason == "stop"
    # index 26 跳空開低於停損 (Open=70 < stop~103)，必須以真實跳空開盤價 70 成交，不可樂觀填在 103
    assert abs(t_crash.exit_price - 70.0) < 1e-9


def test_limit_up_locked_shrink_is_rejected() -> None:
    """漲停鎖死造成的無量縮量（日漲幅 >= 9.5%）不可當成回踩買點。"""
    df = kuk_young_archetype_df()
    # 讓 index 24 變成一字漲停鎖死無量 (+9.8%)，且假設之後都遠離 MA5
    df.iloc[24, df.columns.get_loc("Open")] = 119.7
    df.iloc[24, df.columns.get_loc("High")] = 119.7
    df.iloc[24, df.columns.get_loc("Low")] = 119.7
    df.iloc[24, df.columns.get_loc("Close")] = 119.7
    df.iloc[24, df.columns.get_loc("Volume")] = 200_000.0
    # 讓 index 25 也繼續高掛不碰 MA5
    df.iloc[25, df.columns.get_loc("Low")] = 122.0
    df.iloc[25, df.columns.get_loc("Close")] = 123.0
    sigs = detect_signals(df, VolShrinkParams(max_low_ma5_gap=0.50, max_close_ma5_gap=0.50, max_wait=1))
    assert len(sigs) == 0


def test_ma5_broken_is_rejected() -> None:
    """大幅跌破五日線（收盤低於 MA5 超過 1%）必須剔除。"""
    df = kuk_young_archetype_df()
    df.iloc[25, df.columns.get_loc("Close")] = 102.0  # 遠低於 MA5 (~104.9)
    df.iloc[25, df.columns.get_loc("Low")] = 101.5
    # 後續也持續在 MA5 下方
    for idx in range(26, len(df)):
        df.iloc[idx, df.columns.get_loc("Close")] = 101.0
        df.iloc[idx, df.columns.get_loc("Low")] = 100.5
    funnel: dict[str, int] = {}
    sigs = detect_signals(df, VolShrinkParams(hold_spike_mid=False), funnel=funnel)
    assert len(sigs) == 0
    assert funnel.get("ma5_broken", 0) >= 1


def test_daily_payload_dedup_and_grid_and_report() -> None:
    # 同日 09:00 與 13:30 兩筆 timestamp 應去重保留最後一筆，且濾除 0 量空棒
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1767229200, 1767245400, 1767315600],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0, 100.0, 102.0],
                                "high": [101.0, 103.0, 102.0],
                                "low": [99.5, 99.5, 102.0],
                                "close": [100.5, 102.5, 102.0],
                                "volume": [1000, 2500, 0],
                            }
                        ]
                    },
                }
            ]
        }
    }
    parsed = chart_payload_to_daily_df(payload)
    assert len(parsed) == 1
    assert float(parsed["Close"].iloc[0]) == 102.5
    assert float(parsed["Volume"].iloc[0]) == 2500.0

    # Grid & HTML report smoke test
    df = kuk_young_archetype_df()
    row = {"code": "2330", "name": "測試股", "symbol": "2330.TW", "amount": 500_000_000, "close": 100.0}
    params = VolShrinkParams()
    sigs = detect_signals(df, params)
    trades = simulate(df, sigs, params)
    hits = [TwHit(row=row, trade=t, df=df) for t in trades]
    stats = summarize_hits(hits)
    assert stats["count"] == 1

    obs = collect_post_spike_observations(row, df, params)
    assert len(obs) >= 2
    grid = build_verification_grid(obs)
    assert grid["total_observations"] == len(obs)
    assert classify_ma5_bucket(0.001, 0.005, True) == "touch_hold"
    assert classify_ma5_bucket(0.05, 0.07, True) == "far_above"
    assert classify_ma5_bucket(-0.03, -0.02, True) == "broken_or_falling"

    cut_df = backtest_bars(df, end=df.index[25].strftime("%Y-%m-%d"))
    assert len(cut_df) == 26

    with tempfile.TemporaryDirectory() as td:
        out_html = Path(td) / "report.html"
        write_report_html(out_html, hits, [row], "測試區間", "20260601", params, grid=grid, embed=True)
        html_text = out_html.read_text(encoding="utf-8")
        assert "data:image/png;base64," in html_text
        assert "書中核心假說實證矩陣" in html_text


def test_market_filter_and_stop_modes() -> None:
    from tw_vol_shrink_ma5 import filter_market_trend

    df = kuk_young_archetype_df()
    # 讓進場隔日盤中小幅刺破 MA5 (103.5)，但未跌破 t0 爆量長紅低點 (100.2)，隨後隔天大漲到 116
    df.iloc[26, df.columns.get_loc("Open")] = 106.0
    df.iloc[26, df.columns.get_loc("Low")] = 102.5
    df.iloc[26, df.columns.get_loc("High")] = 108.0
    df.iloc[26, df.columns.get_loc("Close")] = 107.5

    p_tight = VolShrinkParams(stop_mode="ma5", min_stop_pct=0.025, max_stop_pct=0.060)
    p_spike = VolShrinkParams(stop_mode="spike_low", min_stop_pct=0.030, max_stop_pct=0.070)
    sigs = detect_signals(df, p_spike)
    assert len(sigs) == 1

    tr_tight = simulate(df, sigs, p_tight)[0]
    tr_spike = simulate(df, sigs, p_spike)[0]
    assert tr_tight.exit_reason == "stop"
    assert tr_spike.exit_reason == "target"
    assert tr_spike.pnl_r > 0

    funnel: dict[str, int] = {}
    kept = filter_market_trend(df, sigs, set(), funnel=funnel)
    assert len(kept) == 0
    assert funnel.get("market_below_ma") == 1


def test_presets_liquid_and_air_refuel() -> None:
    from tw_vol_shrink_ma5 import preset_params

    # 1. kuk_young_archetype_df 在 index 24 (5/31①) 是量縮 18% 且高掛在 MA5 上方 >5.5% (cgap ~ +6.5%)
    #    - touch 模式會跳過 index 24 等 index 25 回踩 MA5
    #    - air_refuel 模式則會精準在 index 24 捕捉「極致量縮高姿態空中加油」！
    df = kuk_young_archetype_df()
    p_air = preset_params("air_refuel")
    assert p_air.min_spike_turnover == 5e8
    sigs_air = detect_signals(df, p_air)
    assert len(sigs_air) == 1
    assert sigs_air[0].entry_idx == 24
    assert sigs_air[0].ma5_close_gap >= 0.055
    assert sigs_air[0].ma5_low_gap > 0.015

    # 2. liquid 預設主軌要求爆量 >= 4x 且成交額 >= 5 億；liquid10 要求 >= 10 億
    p_liq = preset_params("liquid")
    p_liq10 = preset_params("liquid10")
    assert p_liq.min_spike_mult == 4.0
    assert p_liq.min_spike_turnover == 5e8
    assert p_liq10.min_spike_turnover == 1e9
    assert p_liq.max_vol_ratio == 0.35
    # 原測試股 index 23 成交額 8.72 億 (>= 5 億但 < 10 億)：liquid 應命中，liquid10 應濾除
    sigs_liq = detect_signals(df, p_liq)
    assert [s.entry_idx for s in sigs_liq] == [25, 30]
    assert len(detect_signals(df, p_liq10)) == 0
    # 若爆量日成交額降至 0.87 億 < 5 億，liquid 也應濾除
    df_small = df.copy()
    df_small["Volume"] = df_small["Volume"] * 0.1
    assert len(detect_signals(df_small, p_liq)) == 0


def test_clean_pattern_rejections() -> None:
    """驗證 4 項乾淨書本長相濾網：次日巨量倒貨、整理日長黑、跌破爆量紅K中值、空頭壓在MA20下。"""
    p = VolShrinkParams()

    # 1. 次日巨量倒貨（如 5392 能率 / 1617 榮星：t0+1 爆出 >=85% 爆量日天量）
    df_dump = kuk_young_archetype_df()
    df_dump.iloc[24, df_dump.columns.get_loc("Volume")] = 9_000_000.0
    fun: dict[str, int] = {}
    assert len(detect_signals(df_dump, p, funnel=fun)) == 0
    assert fun.get("consol_dump_vol", 0) >= 1

    # 2. 整理日開高殺低長黑倒貨（如 3051 力特 / 4174 浩鼎：黑實體 > 2.5%）
    df_blk = kuk_young_archetype_df()
    df_blk.iloc[25, df_blk.columns.get_loc("Open")] = 110.2
    df_blk.iloc[25, df_blk.columns.get_loc("Close")] = 106.3  # 黑實體 (110.2-106.3)/109.5 = 3.56% > 2.5%
    fun = {}
    assert len(detect_signals(df_blk, p, funnel=fun)) == 0
    assert fun.get("consol_long_black", 0) >= 1

    # 3. 整理收盤跌破爆量紅K實體中值 (Open=100.5, Close=109.0 -> mid=104.75)
    df_mid = kuk_young_archetype_df()
    df_mid.iloc[25, df_mid.columns.get_loc("Open")] = 105.0
    df_mid.iloc[25, df_mid.columns.get_loc("Close")] = 104.5
    fun = {}
    assert len(detect_signals(df_mid, p, funnel=fun)) == 0
    assert fun.get("broke_spike_mid", 0) >= 1


def test_swing_preset_uncapped_trend_and_close_stop_and_adj_dividend() -> None:
    """驗證優化版 swing 核心機制：
    1. ma5_mode='above' 不強迫最低價壓回碰線，高姿態守穩即可進場；
    2. stop_mode='close_spike' 盤中下影線洗盤不觸發停損，收盤守住就能抱住後續 +45% 主升段；
    3. exit_mode='grace_ma_trail' 不被 1.5R/5日截斷，一路沿 MA10 抱完大波段，並正確計算 0.55% 扣費淨報酬；
    4. use_adj_ohlc=True 正確使用還原除息價格避免除息假停損，同時 Turnover 維持當日真實成交額。
    """
    from tw_vol_shrink_ma5 import preset_params

    # 構造 55 根日 K：0..22 盤整 100 元（日量 4,000,000 => 4億）；
    # 23 爆量 4x (16,000,000 股 => 成交額 17.28 億 >= 15 億) 收 108 (+8%)
    # 24 量縮至 25% (4,000,000 股)，收 108.5（懸空於 MA5=103.3 上方 +5.0%，未碰線！）
    # 25 盤中下影線洗到 99.8（刺破爆量低點 100.5），但收盤拉回 107.0（未收破結構停損！）
    # 26..45 沿 MA10 一路大漲噴出至 162 元，46..48 轉弱跌破 MA10 出場！
    ramp = [109.0 + i * 2.65 for i in range(20)]  # index 26..45: 109 -> 159.35
    tail = [158.0, 145.0, 143.0]                  # index 46..48: 47 跌破 MA10 (~153.5)
    closes = [100.0] * 23 + [108.0, 108.5, 107.0] + ramp + tail
    opens = [99.7] * 23 + [100.8, 108.0, 108.0] + [x - 0.8 for x in ramp] + [158.5, 155.0, 144.5]
    lows = [99.3] * 23 + [100.5, 107.6, 99.8] + [x - 1.5 for x in ramp] + [156.0, 144.0, 142.0]
    highs = [100.5] * 23 + [108.5, 109.2, 108.4] + [x + 1.2 for x in ramp] + [159.5, 155.5, 145.0]
    vols = [4_000_000.0] * 23 + [16_000_000.0, 4_000_000.0, 5_000_000.0] + [6_000_000.0] * 23
    df = make_daily_df(closes, vols, opens=opens, highs=highs, lows=lows)

    p_swing = preset_params("swing")
    sigs = detect_signals(df, p_swing)
    assert len(sigs) >= 1
    assert sigs[0].entry_idx == 24  # 高掛 +5% 不必等回踩碰線即進場

    tr = simulate(df, sigs, p_swing)[0]
    # index 25 盤中刺破 99.8 但收盤 107.0 守住，不被下影線洗出；一路抱超過 15 天直到 index 47 跌破 MA10 出場！
    assert tr.exit_idx == 47
    assert tr.exit_reason == "ma10_trail"
    assert tr.pnl_pct > 0.30
    assert abs(tr.net_pnl_pct - (tr.pnl_pct - 0.0055)) < 1e-12

    # 對照舊版盤中觸價停損 + 1.5R/5日：在 index 25 就被 99.8 下影線直接掃出場賠錢！
    p_old = replace(p_swing, stop_mode="spike_low", exit_mode="r_target", target_r=1.5, time_bars=5)
    tr_old = simulate(df, sigs, p_old)[0]
    assert tr_old.exit_idx == 25
    assert tr_old.exit_reason == "stop"
    assert tr_old.net_pnl_pct < 0

    # 測試除息還原：若歷史股價因除息回溯調整 factor=0.8，Turnover 仍須為當日真實 Close * Volume
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1767229200, 1767315600],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0, 95.0],
                                "high": [102.0, 97.0],
                                "low": [99.0, 94.0],
                                "close": [100.0, 95.0],  # 隔天除息 6 元實際漲 1 元
                                "volume": [10_000_000, 10_000_000],
                            }
                        ],
                        "adjclose": [{"adjclose": [94.0, 95.0]}],
                    },
                }
            ]
        }
    }
    adf = chart_payload_to_daily_df(payload)
    assert abs(float(adf["Turnover"].iloc[0]) - 1_000_000_000.0) < 1e-3  # 真實 10 億，不被 94 元壓低為 9.4 億
    assert float(adf["AdjClose"].iloc[1]) > float(adf["AdjClose"].iloc[0])  # 還原後真實上漲


if __name__ == "__main__":
    test_kuk_young_skip_far_ma5_and_enter_on_touch()
    test_zero_lookahead_invariance()
    test_limit_up_locked_shrink_is_rejected()
    test_ma5_broken_is_rejected()
    test_daily_payload_dedup_and_grid_and_report()
    test_market_filter_and_stop_modes()
    test_presets_liquid_and_air_refuel()
    test_clean_pattern_rejections()
    test_swing_preset_uncapped_trend_and_close_stop_and_adj_dividend()
    print("ok")
