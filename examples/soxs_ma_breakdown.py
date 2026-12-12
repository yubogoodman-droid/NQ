#!/usr/bin/env python3
"""幣安 SOXSUSDT 永續：用已收線的 1m / 5m 測試全均線下方做空。"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TZ = "Asia/Taipei"
PERIODS = (7, 14, 25, 30, 60, 99, 120, 200)
BASE = "https://data.binance.vision/data/futures/um"
MINUTE = pd.Timedelta(minutes=1)


def archive(cache: Path, period: pd.Period) -> pd.DataFrame:
    frequency = "monthly" if period.freqstr == "M" else "daily"
    path = cache / f"SOXSUSDT-1m-{period}.zip"
    if not path.exists():
        url = f"{BASE}/{frequency}/klines/SOXSUSDT/1m/{path.name}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        source = io.BytesIO(response.content)
    else:
        source = path
    frame = pd.read_csv(
        source, compression="zip", usecols=["open_time", "open", "high", "low", "close", "volume"]
    )
    if isinstance(source, io.BytesIO):
        path.write_bytes(source.getvalue())
    return frame


def load_bars(
    start: pd.Timestamp, end: pd.Timestamp, cache: Path, *, warmup_hours: int = 0
) -> pd.DataFrame:
    """台北時間、右端不含；取足前一次 5m 判斷及高週期完整小時的暖機資料。"""
    first = start.floor("5min") - (max(PERIODS) + 1) * 5 * MINUTE
    if warmup_hours:
        first = min(first, start.floor("h") - pd.Timedelta(hours=warmup_hours))
    months = pd.period_range(
        first.tz_convert(None), (end - MINUTE).tz_convert(None), freq="M"
    )
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for month in months:
        try:
            frames.append(archive(cache, month))
        except requests.HTTPError as error:
            if error.response.status_code != 404:
                raise
            # 尚未發布整月檔時，只下載回測涵蓋的 UTC 日檔。
            begin = max(month.start_time, first.tz_convert(None))
            last = min(month.end_time, (end - MINUTE).tz_convert(None))
            frames.extend(archive(cache, day) for day in pd.period_range(begin, last, freq="D"))

    bars = pd.concat(frames, ignore_index=True)
    bars.index = pd.to_datetime(bars.pop("open_time"), unit="ms", utc=True).dt.tz_convert(TZ)
    bars = bars.loc[(bars.index >= first) & (bars.index < end)]
    expected = pd.date_range(first, end, freq="min", inclusive="left")
    if not bars.index.equals(expected):
        raise ValueError("1m K 線缺漏、重複或暖機不足，請確認回測日期及月檔")
    if (
        not np.isfinite(bars.values).all()
        or (bars.low <= 0).any()
        or (bars.low > bars[["open", "close"]].min(axis=1)).any()
        or (bars.high < bars[["open", "close"]].max(axis=1)).any()
        or (bars.volume < 0).any()
    ):
        raise ValueError("1m K 線價格或交易量異常")
    return bars


def below_all(close: pd.Series) -> pd.Series:
    # 避免浮點捨入把平盤誤判為跌破；未滿任一均線長度時不成立。
    floor = pd.concat([close.rolling(n).mean() for n in PERIODS], axis=1).min(
        axis=1, skipna=False
    )
    return close < floor - 1e-10


def signals(bars: pd.DataFrame) -> pd.DataFrame:
    """索引為可下單的開盤時間。例：19:05 首次看得到 19:00–19:04 的 5m 收盤。"""
    close = bars.close.shift(1)
    one = below_all(close)
    five_close = close[close.index.minute % 5 == 0]
    five = below_all(five_close).reindex(close.index, method="ffill", fill_value=False)
    both = one & five
    new_low = close < bars.low.shift(2).rolling(20).min()

    # 只取由否轉是的第一根。破低對照組要求觸發當下已破低，不在後面追價。
    state = pd.DataFrame({"1m": one, "5m": five, "both": both})
    fresh = state & ~state.shift(1, fill_value=False)
    fresh["1m+low20"] = fresh["1m"] & new_low
    fresh["both+low20"] = fresh["both"] & new_low
    return fresh


def simulate(bars: pd.DataFrame, trigger: pd.Series, hold: int, cost_bps: float) -> pd.DataFrame:
    """各組獨立，固定名目本金，不加碼；無成交不進，時間到無成交延至下一筆開盤。"""
    opens = bars.open.to_numpy()
    lows = bars.low.to_numpy()
    has_trade = bars.volume.to_numpy() > 0
    traded = np.flatnonzero(has_trade)
    trades = []
    available = 0
    for i in np.flatnonzero(trigger.to_numpy() & has_trade):
        if i < available:
            continue
        pos = traded.searchsorted(i + hold)
        if pos == len(traded):
            break  # 樣本尾端無法平倉，不以不完整的持有時間計算
        j = traded[pos]
        gross = 100 * (1 - opens[j] / opens[i])
        best = min(lows[i:j].min(), opens[j])
        trades.append(
            (bars.index[i], bars.index[j], opens[i], opens[j], gross,
             gross - cost_bps / 100, 100 * (1 - best / opens[i]))
        )
        available = j
    columns = ["entry_time", "exit_time", "entry", "exit", "gross_pct", "net_pct", "mfe_pct"]
    return pd.DataFrame(trades, columns=columns)


def summary(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"筆數": 0}
    net = trades.net_pct
    losses = -net[net < 0].sum()
    return {
        "筆數": len(net),
        "勝率%": 100 * (net > 0).mean(),
        "平均毛%": trades.gross_pct.mean(),
        "平均淨%": net.mean(),
        "中位淨%": net.median(),
        "PF": net[net > 0].sum() / losses if losses else np.nan,
        "曾跌≥1%比例": 100 * (trades.mfe_pct >= 1 - 1e-10).mean(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-08-01", help="台北起日（含）")
    parser.add_argument("--end", default="2026-12-01", help="台北迄日（不含），需有幣安月檔或日檔")
    parser.add_argument("--hold", nargs="+", type=int, default=[5, 15, 30, 60], help="持有分鐘")
    parser.add_argument("--cost-bps", type=float, default=10, help="來回總成本，10 = 0.10%%")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "nq" / "binance")
    parser.add_argument("--csv", type=Path, help="匯出逐筆成交明細")
    args = parser.parse_args()
    start, end = (pd.Timestamp(day, tz=TZ) for day in (args.start, args.end))
    if start >= end or min(args.hold) <= 0 or not np.isfinite(args.cost_bps) or args.cost_bps < 0:
        parser.error("起日須早於迄日，持有分鐘須為正，成本不得為負")

    bars = load_bars(start, end, args.cache)
    # 先以暖機資料判斷狀態是否改變，再切掉回測起日之前的訊號。
    triggers = signals(bars).loc[start:]
    bars = bars.loc[start:]
    print(f"SOXSUSDT {start} 至 {end}（不含），來回成本 {args.cost_bps:g} bps")
    rows, details = [], []
    for hold in dict.fromkeys(args.hold):
        for name, trigger in triggers.items():
            trades = simulate(bars, trigger, hold, args.cost_bps)
            rows.append({"分鐘": hold, "條件": name, **summary(trades)})
            details.append(trades.assign(strategy=name, hold_min=hold))
    with pd.option_context("display.unicode.east_asian_width", True):
        print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(details, ignore_index=True).to_csv(args.csv, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
