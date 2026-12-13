#!/usr/bin/env python3
"""SOXSUSDT：5 分反彈失敗、1 分長黑破位，對照立即進場與等待續跌。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soxs_ma_breakdown import TZ, load_bars, signals

HOLD = 60


def setups(bars: pd.DataFrame) -> pd.DataFrame:
    """各欄在可進場那分鐘記錄停損價，沒有訊號為 NaN。輸入為連續的 1 分 K。"""
    # 以 1m 開盤時刻標記訊號棒。例如 19:24 這列收完，才知道 19:20 這根 5m 收盤。
    close = bars.close
    five = close[close.index.minute % 5 == 4]
    slow = five.rolling(60).mean()
    fast = five.rolling(7).mean()
    was_above = (five > slow + 1e-10).shift(1, fill_value=False).rolling(6).max().eq(1)
    failed = was_above & (five < slow - 1e-10) & (fast < fast.shift() - 1e-10)

    span = bars.high - bars.low
    breakdown = (
        failed.reindex(close.index, method="ffill", fill_value=False)
        & (close < bars.low.shift().rolling(20).min())
        & (bars.open > close)
        & (bars.open - close >= 1.5 * span.shift().rolling(20).mean() - 1e-10)
        & (close - bars.low <= 0.25 * span + 1e-10)
    )
    stop = bars.high.rolling(5).max()
    immediate = stop.where(breakdown)
    # 下一根必須收破訊號棒最低價；停損仍採原本破位時的結構高點。
    confirmed = immediate.shift().where(close < bars.low.shift())
    return pd.DataFrame({
        "雙週期全破": stop.shift().where(signals(bars)["both"]),
        "長黑破位": immediate.shift(),
        "續跌確認": confirmed.shift(),
    })


def backtest(
    bars: pd.DataFrame, stops: pd.Series, cost_bps: float = 10, *,
    trailing: bool = False, cover: pd.Series | None = None,
) -> pd.DataFrame:
    """固定名目金額、單筆持倉。出場時間標記成交所在的 1 分 K 開盤時間。"""
    if trailing and cover is not None:
        raise ValueError("移動停利與收線回補只能擇一")
    fixed = not trailing and cover is None
    cover_at_open = cover.loc[bars.index].to_numpy() if cover is not None else None
    opens, highs, lows = (bars[col].to_numpy() for col in ("open", "high", "low"))
    traded = bars.volume.to_numpy() > 0
    records = []
    available = 0
    for i in np.flatnonzero(stops.notna().to_numpy() & traded):
        if i < available:
            continue
        if i + HOLD >= len(bars):
            break  # 期末一律留滿觀察窗，不只留下提早停損或停利的交易
        entry = opens[i]
        stop = stops.iloc[i]
        risk = stop - entry
        if not 0.004 - 1e-10 <= risk / entry <= 0.015 + 1e-10:
            continue
        target = round(entry - 3 * risk, 8) if fixed else np.nan
        active_stop = stop
        pending_cover = False
        for j in range(i, len(bars)):
            if j > i and cover_at_open is not None and cover_at_open[j]:
                pending_cover = True
            if not traded[j]:
                continue
            if j >= i + HOLD:
                price, reason = opens[j], "時間"
            elif pending_cover:
                price, reason = opens[j], "均線回補"
            elif fixed and opens[j] <= target:
                price, reason = target, "停利"
            elif highs[j] >= active_stop:
                # 跳空不以較好的停損價成交；開盤在區間內但同棒雙觸，先算停損。
                price = max(opens[j], active_stop)
                reason = "移動停利" if active_stop < stop else "停損"
            elif fixed and lows[j] <= target:
                price, reason = target, "停利"
            else:
                # 先檢查舊停損，再用已收棒低點收緊；新停損最早下一分鐘生效。
                if trailing and lows[j] <= round(entry - 2 * risk, 8):
                    # SOXS 報價單位 0.01；半格向上取整，避免高估空單利潤。
                    next_stop = np.ceil(round((lows[j] + 1.5 * risk) * 100, 6)) / 100
                    active_stop = min(active_stop, next_stop)
                continue
            break
        else:
            break
        gross = 100 * (1 - price / entry)
        # 獨立評估能否預警大跌，包含提前出場後的走勢；絕不作為篩選或出場依據。
        window = slice(i, i + HOLD)
        low_60m = lows[window][traded[window]].min()
        records.append({
            "entry_time": bars.index[i], "exit_bar": bars.index[j],
            "entry": entry, "stop": stop, "target": target, "exit": price,
            "reason": reason, "gross_pct": gross, "net_pct": gross - cost_bps / 100,
            "drop_60m_pct": 100 * (1 - low_60m / entry),
        })
        available = j if reason in ("時間", "均線回補") else j + 1
    return pd.DataFrame(records, columns=[
        "entry_time", "exit_bar", "entry", "stop", "target", "exit", "reason",
        "gross_pct", "net_pct", "drop_60m_pct",
    ])


def stats(trades: pd.DataFrame) -> dict:
    net = trades.net_pct
    if net.empty:
        return {"筆數": 0}
    loss = -net[net < 0].sum()
    cumulative = net.cumsum()
    return {
        "筆數": len(net), "勝率%": 100 * (net > 0).mean(),
        "平均淨%": net.mean(), "合計淨%": net.sum(),
        "PF": net[net > 0].sum() / loss if loss else np.nan,
        "最大回撤%": (cumulative.cummax().clip(lower=0) - cumulative).max(),
        "3R筆數": (trades.reason == "停利").sum(),
        "60分曾跌2%占比": 100 * (trades.drop_60m_pct >= 2 - 1e-10).mean(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-07-18", help="台北起日（含）")
    parser.add_argument("--end", default="2026-12-11", help="台北迄日（不含）")
    parser.add_argument("--cost-bps", type=float, default=10, help="來回總成本，10 = 0.10%%")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "nq" / "binance")
    parser.add_argument("--csv", type=Path, help="匯出三組逐筆成交明細")
    args = parser.parse_args()
    start, end = (pd.Timestamp(day, tz=TZ) for day in (args.start, args.end))
    if start >= end or not np.isfinite(args.cost_bps) or args.cost_bps < 0:
        parser.error("起日須早於迄日，成本不得為負")
    bars = load_bars(start, end, args.cache)
    plans = setups(bars).loc[start:]
    bars = bars.loc[start:]
    rows, details = [], []
    for name, stops in plans.items():
        trades = backtest(bars, stops, args.cost_bps)
        rows.append({"條件": name, "期間": "全期", **stats(trades)})
        details.append(trades.assign(strategy=name))
        if not trades.empty:
            for month, group in trades.groupby(trades.entry_time.dt.strftime("%Y-%m")):
                rows.append({"條件": name, "期間": month, **stats(group)})
    print(f"SOXSUSDT {start} 至 {end}（不含），來回成本 {args.cost_bps:g} bps")
    with pd.option_context("display.unicode.east_asian_width", True):
        print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(details, ignore_index=True).to_csv(args.csv, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
