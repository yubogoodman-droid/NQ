#!/usr/bin/env python3
"""SOXS 均線收斂破位：比較進出場，逐月用過去資料選擇下月策略。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soxs_failed_bounce import backtest, setups, stats
from soxs_ma_breakdown import TZ, load_bars, signals

EXAMPLE_DAY = pd.Timestamp("2026-10-26", tz=TZ)
CANDIDATES = ("收斂", "活躍收斂")


def retest(seed: pd.Series, rejected: pd.Series) -> pd.Series:
    """10 分鐘內重複破位忽略，之後 15 分鐘只觀察第一次回抽失敗。"""
    fresh = seed & ~seed.shift().rolling(10).max().eq(1)
    touch = fresh.shift().rolling(15).max().eq(1) & rejected
    return touch & ~touch.shift().rolling(15).max().eq(1)


def squeeze_conditions(bars: pd.DataFrame, width_pct: float) -> pd.DataFrame:
    """1 分收斂與波動條件，和 signals 一樣對齊可下單的下一分鐘開盤。"""
    close = bars.close
    averages = pd.DataFrame({n: close.rolling(n).mean() for n in (7, 14, 25, 60)})
    width = (averages.max(axis=1) / averages.min(axis=1) - 1) * 100
    tight = width.shift().rolling(10).min() <= width_pct + 1e-10
    falling = (averages[7] < averages[25]) & (averages[7].diff() < -1e-10)
    widening = width.diff() > 1e-10
    prior_range = bars.high.rolling(120).max() / bars.low.rolling(120).min() - 1
    active = prior_range.shift() >= 0.02 - 1e-10
    rejected = (bars.high >= averages[7]) & (close < averages[7]) & (close < bars.open)
    return pd.DataFrame({
        "release": tight & falling & widening, "active": active, "rejected": rejected,
    }).shift(fill_value=False)


def squeeze_plans(bars: pd.DataFrame, width_pct: float = 0.30) -> pd.DataFrame:
    """所有條件都在訊號棒收完才知道，輸出按可進場時間排列的停損價。"""
    one = squeeze_conditions(bars, width_pct)
    stop = bars.high.rolling(5).max().shift()
    cross = signals(bars)["both+low20"]
    release = cross & one.release
    plans = {"全破加破低": stop.where(cross)}
    for name, seed in (("收斂", release), ("活躍收斂", release & one.active)):
        plans[name] = stop.where(seed)
        plans[name + "回抽"] = stop.where(retest(seed, one.rejected))
    return pd.DataFrame(plans)


def without_example(trades: pd.DataFrame) -> pd.DataFrame:
    return trades.loc[
        trades.entry_time.dt.normalize().ne(EXAMPLE_DAY)
        & trades.exit_bar.dt.normalize().ne(EXAMPLE_DAY)
    ]


def choose(history: pd.DataFrame) -> str | None:
    """只用過去已結束月份。排除指定個案，避免靠單筆極端行情決定下一個月。"""
    if history.empty:
        return None
    train = without_example(history[history.strategy.str.startswith(CANDIDATES)])
    groups = train.groupby("strategy").net_pct.agg(["count", "mean", "sem"])
    eligible = groups.loc[(groups["count"] >= 25) & (groups["mean"] > 0)]
    if eligible.empty:
        return None
    # 以樣本標準誤扣分，避免只按小樣本平均值排序；不是統計顯著性檢定。
    return (eligible["mean"] - eligible["sem"]).idxmax()


def compare(
    bars: pd.DataFrame, start: pd.Timestamp, cost_bps: float, width_pct: float
) -> tuple[pd.DataFrame, list[dict]]:
    plans = squeeze_plans(bars, width_pct)
    plans["原續跌確認"] = setups(bars)["續跌確認"]
    results, selections = [], []
    # 每月獨立結算，最後 60 分鐘不開新倉；指標暖機跨月保留。
    months = bars.loc[start:].groupby(pd.Grouper(freq="MS"))
    for index, (month, part) in enumerate(months):
        winner = None
        if index >= 3:
            if results:
                winner = choose(pd.concat(results, ignore_index=True))
            selections.append({"month": month.strftime("%Y-%m"), "winner": winner or "空手"})
        for name, stops in plans.loc[part.index].items():
            exits = (False, True) if name.startswith(CANDIDATES) else (False,)
            for trailing in exits:
                trades = backtest(part, stops, cost_bps, trailing=trailing)
                label = name + ("移動" if trailing else "3R")
                if not trades.empty:
                    results.append(trades.assign(
                        strategy=label, month=month.strftime("%Y-%m"), selected=label == winner
                    ))
    if not results:
        empty = backtest(bars.iloc[:0], plans["收斂"].iloc[:0])
        return empty.assign(strategy="", month="", selected=False), selections
    return pd.concat(results, ignore_index=True), selections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-07-18", help="台北起日（含）")
    parser.add_argument("--end", default="2026-12-11", help="台北迄日（不含）")
    parser.add_argument("--cost-bps", type=float, default=10, help="單筆來回總成本")
    parser.add_argument("--width-pct", type=float, default=0.30, help="均線帶寬度上限（百分比）")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "nq" / "binance")
    parser.add_argument("--csv", type=Path, help="逐筆明細，selected 為當月向前驗證入選交易")
    args = parser.parse_args()
    start, end = (pd.Timestamp(day, tz=TZ) for day in (args.start, args.end))
    if (
        start >= end or not np.isfinite([args.cost_bps, args.width_pct]).all()
        or args.cost_bps < 0 or args.width_pct <= 0
    ):
        parser.error("日期需正序、成本非負、帶寬為正")
    bars = load_bars(start, end, args.cache)
    trades, selections = compare(bars, start, args.cost_bps, args.width_pct)
    print(f"{start} 至 {end}（不含），來回 {args.cost_bps:g} bps，帶寬 {args.width_pct:g}%")
    rows = []
    for name, group in trades.groupby("strategy"):
        row = {"策略": name, **stats(group)}
        if selections:
            later = group[group.month >= selections[0]["month"]]
            row["後段筆數"] = len(later)
            row["後段平均淨%"] = later.net_pct.mean()
            row["後段排除案例淨%"] = without_example(later).net_pct.mean()
        rows.append(row)
    selected = trades[trades.selected]
    for row in selections:
        part = selected[selected.month == row["month"]]
        rows.append({"策略": f"{row['month']} {row['winner']}", **stats(part)})
    if selections:
        rows.append({"策略": "向前驗證合計", **stats(selected)})
    if trades.empty:
        print("此期間沒有符合條件且可完整結算的交易。")
    with pd.option_context("display.unicode.east_asian_width", True):
        print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        trades.to_csv(args.csv, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
