#!/usr/bin/env python3
"""SOXSUSDT：1 分收斂破位、5 分方向與回補，對照 15 分與 1 小時趨勢。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soxs_failed_bounce import backtest, stats
from soxs_ma_breakdown import TZ, load_bars, signals
from soxs_squeeze import squeeze_conditions, without_example

WARMUP_HOURS = 26
PRIMARY = "四週期共振"


def higher_timeframes(bars: pd.DataFrame) -> pd.DataFrame:
    """完整的 15 分與小時 K，標在可使用的收線時刻。不可用未完的最後一根。"""
    frames = []
    for minutes, prefix in ((15, "m15"), (60, "h1")):
        buckets = bars.close.resample(f"{minutes}min", closed="left", label="right")
        close = buckets.last().where(buckets.count() == minutes)
        ma7 = close.rolling(7).mean()
        frame = pd.DataFrame({
            "close": close,
            "ma7": ma7,
            "prev_ma7": ma7.shift(),
            "ma25": close.rolling(25).mean(),
        })
        frames.append(frame.add_prefix(prefix + "_").reindex(bars.index, method="ffill"))
    return pd.concat(frames, axis=1)


def higher_filters(state: pd.DataFrame) -> pd.DataFrame:
    """逐一對照高週期條件；缺少所需歷史時，不視為通過。"""
    below = state.m15_close < state.m15_ma7 - 1e-10
    down = state.h1_ma7 < state.h1_prev_ma7 - 1e-10
    hour_below = state.h1_close < state.h1_ma7 - 1e-10
    not_bullish = (state.h1_close <= state.h1_ma7) | (state.h1_ma7 <= state.h1_prev_ma7)
    return pd.DataFrame({
        "加15分": below,
        "加1小時": down,
        PRIMARY: below & down,
        "雙收低": below & hour_below,
        "過濾強多": (state.m15_close < state.m15_ma25 - 1e-10) & not_bullish,
        "雙破MA25": (state.m15_close < state.m15_ma25 - 1e-10)
        & (state.h1_close < state.h1_ma25 - 1e-10),
    })


def five_minute(bars: pd.DataFrame) -> pd.DataFrame:
    """索引為決策時刻。方向沿用最近已收線狀態，回補只在新 5m 收線時判斷。"""
    close = bars.close.shift()
    five = close[close.index.minute % 5 == 0]
    ma = pd.DataFrame({n: five.rolling(n).mean() for n in (7, 14, 25, 60)})
    width = ma.max(axis=1, skipna=False) / ma.min(axis=1, skipna=False) - 1
    weak = (five < ma[7]) & (five < ma[14]) & (ma[7].diff() < -1e-10)
    bounce = (five > ma[7]).shift(fill_value=False).rolling(6).max().eq(1)
    state = pd.DataFrame({
        "down": ma[60].diff() < -1e-10,
        "reversal": weak & bounce,
        "tight": width.shift().rolling(6).min() <= 0.01 + 1e-10,
        "spread": (ma[7] < ma[14]) & ((ma[14] - ma[7]).diff() > 1e-10),
    }).reindex(close.index, method="ffill", fill_value=False)
    state["last_close"] = five.reindex(close.index, method="ffill")
    state["ma60"] = ma[60].reindex(close.index, method="ffill")
    state["prev_ma60"] = ma[60].shift().reindex(close.index, method="ffill")
    for n in (7, 14):
        state[f"MA{n}"] = (five >= ma[n] - 1e-10).reindex(close.index, fill_value=False)
        state[f"line{n}"] = ma[n].reindex(close.index, method="ffill")
    return state


def plans(bars: pd.DataFrame, five: pd.DataFrame, width_pct: float) -> pd.DataFrame:
    one = squeeze_conditions(bars, width_pct)
    cross = signals(bars)
    ready = one.release & one.active
    both = ready & cross["both+low20"]
    down = both & five.down
    entries = pd.DataFrame({
        "上版": both,
        "五分下彎": down,
        "再加五分收斂": down & five.tight,
        "再加空頭發散": down & five.spread,
        "再加反彈失敗": down & five.reversal,
        "轉弱提前": ready & cross["1m+low20"] & five.down & five.reversal,
    })
    stop = bars.high.rolling(5).max().shift()
    return entries.apply(lambda hit: stop.where(hit))


def compare(
    bars: pd.DataFrame, start: pd.Timestamp, cost_bps: float, width_pct: float
) -> pd.DataFrame:
    five = five_minute(bars)
    stops = plans(bars, five, width_pct)
    higher = higher_timeframes(bars)
    for name, keep in higher_filters(higher).items():
        # 只過濾當下原有訊號，不等高週期確認後追進前一波。
        stops[name] = stops["五分下彎"].where(keep)
    results = []
    # 沿用收斂版的獨立月結與暖機方式，避免跨越前後段分界。
    for _, part in bars.loc[start:].groupby(pd.Grouper(freq="MS")):
        for entry, levels in stops.loc[part.index].items():
            for exit_rule in ("移動", "MA7", "MA14"):
                moving = exit_rule == "移動"
                trades = backtest(
                    part, levels, cost_bps, trailing=moving,
                    cover=None if moving else five[exit_rule],
                )
                if not trades.empty:
                    results.append(trades.assign(setup=entry, cover=exit_rule))
    if not results:
        return pd.DataFrame()
    trades = pd.concat(results, ignore_index=True)
    for col in higher:
        trades[f"entry_{col}"] = trades.entry_time.map(higher[col])
    for col in ("last_close", "prev_ma60", "ma60"):
        trades[f"entry_5m_{col}"] = trades.entry_time.map(five[col])
    # 僅開盤回補才附當時可見的收線，避免把棒中停損誤讀為均線出場。
    recovered = trades.reason == "均線回補"
    trades["cover_5m_close"] = trades.exit_bar.map(five.last_close).where(recovered)
    for n in (7, 14):
        mask = recovered & trades.cover.eq(f"MA{n}")
        trades.loc[mask, "cover_5m_ma"] = trades.loc[mask, "exit_bar"].map(five[f"line{n}"])
    return trades


def report(trades: pd.DataFrame, split: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for (entry, exit_rule), group in trades.groupby(["setup", "cover"], sort=False):
        early = group.entry_time < split
        later = group[~early]
        metrics = stats(group)
        del metrics["3R筆數"]  # 此比較不使用固定目標
        rows.append({
            "進場": entry, "回補": exit_rule, **metrics,
            "前段淨%": group.loc[early, "net_pct"].mean(),
            "後段筆數": len(later), "後段淨%": later.net_pct.mean(),
            "後段排除案例淨%": without_example(later).net_pct.mean(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-07-18", help="台北起日（含）")
    parser.add_argument("--end", default="2026-12-11", help="台北迄日（不含）")
    parser.add_argument("--split", default="2026-10-01", help="後段起日（含）")
    parser.add_argument("--width-pct", type=float, default=0.30, help="1 分均線收斂帶寬（%%）")
    parser.add_argument("--cost-bps", type=float, default=10, help="單筆來回總成本")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "nq" / "binance")
    parser.add_argument("--csv", type=Path, help="匯出逐筆明細")
    args = parser.parse_args()
    start, end, split = (pd.Timestamp(day, tz=TZ) for day in (args.start, args.end, args.split))
    if (
        start >= end or not np.isfinite([args.cost_bps, args.width_pct]).all()
        or args.cost_bps < 0 or args.width_pct <= 0
    ):
        parser.error("日期需正序、成本非負、帶寬為正")
    bars = load_bars(start, end, args.cache, warmup_hours=WARMUP_HOURS)
    trades = compare(bars, start, args.cost_bps, args.width_pct)
    if trades.empty:
        print("此期間沒有符合條件且可完整結算的交易。")
        return
    print(f"SOXSUSDT {start} 至 {end}（不含），後段自 {split}，來回 {args.cost_bps:g} bps")
    with pd.option_context("display.unicode.east_asian_width", True):
        print(report(trades, split).to_string(index=False, float_format="{:.3f}".format))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        trades.to_csv(args.csv, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
