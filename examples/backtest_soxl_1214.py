#!/usr/bin/env python3
"""對照 SOXL 1214 原版、15 分、60 分與雙週期。以台北訊號 K 日期選樣。"""
from __future__ import annotations

import argparse
import statistics
from collections import deque
from datetime import date, datetime, timedelta
from decimal import Decimal as D

from watch_soxl_1214 import FILTERS, MINUTE, TPE, WARMUP, Bar, Detector, history, midnight

HOLD = 30
FEE_PCT = D("0.08")


def compare(rows, start: int, end: int, exclude: date | None = None):
    detector = Detector("raw")
    trades = {mode: [] for mode in FILTERS}
    available = dict.fromkeys(FILTERS, start)
    # 延後到出場時才計算損益。篩選只用訊號當下凍結的 context。
    pending = {}
    opens = deque(maxlen=HOLD)
    for row in rows:
        bar = Bar.parse(row)
        signal = detector.update(bar)
        opens.append(D(row[1]))
        ts = bar.start - HOLD * MINUTE
        if ts in pending:
            entry = opens[0]  # 最近 30 根的第一根即為訊號下一根
            net = (entry - bar.close) / entry * 100 - FEE_PCT
            for mode in pending.pop(ts):
                trades[mode].append((ts, net))
        if not start <= bar.start < end or not signal or signal.kind != "起跌確認":
            continue
        if exclude and datetime.fromtimestamp(bar.start / 1000, TPE).date() == exclude:
            continue
        if signal.context is None:
            raise ValueError("暖機資料不足")
        modes = []
        for mode in FILTERS:
            if bar.start >= available[mode] and signal.context.passes(mode):
                modes.append(mode)
                available[mode] = bar.start + HOLD * MINUTE
        if modes:
            pending[bar.start] = modes
    if pending:
        raise ValueError("缺少出場行情")
    return trades


def report(trades, start, end):
    print(f"{start} ～ {end}（台北，訊號 K 日期）")
    for mode, records in trades.items():
        nets = [net for ts, net in records if midnight(start) <= ts < midnight(end + timedelta(days=1))]
        if not nets:
            print(f"{mode}: 0 筆")
            continue
        wins = [r for r in nets if r > 0]
        losses = -sum(r for r in nets if r < 0)
        pf = f"{sum(wins) / losses:.2f}" if losses else "—"
        print(f"{mode}: {len(wins)}/{len(nets)} 勝率 {len(wins)/len(nets):.2%}，"
              f"平均 {statistics.mean(nets):+.3f}%，中位 {statistics.median(nets):+.3f}%，"
              f"逐筆加總 {sum(nets):+.2f}%，PF {pf}，最差 {min(nets):+.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default="2026-07-12")
    parser.add_argument("--end", type=date.fromisoformat, default="2026-12-11")
    parser.add_argument("--split", type=date.fromisoformat, help="另列此日前後績效（當日屬後段）")
    parser.add_argument("--exclude", type=date.fromisoformat, help="排除指定日期的訊號")
    args = parser.parse_args()
    if args.start > args.end or (args.split and not args.start < args.split <= args.end):
        parser.error("請確認起訖日及分段日期")
    start, end = midnight(args.start), midnight(args.end + timedelta(days=1))
    rows = history(start - WARMUP * MINUTE, end + HOLD * MINUTE)
    trades = compare(rows, start, end, args.exclude)
    print(f"下一根開盤做空，持有 {HOLD} 分鐘，不重疊，來回費 {FEE_PCT}%，未計滑價及資金費率")
    if args.exclude:
        print(f"排除 {args.exclude}（台北）")
    report(trades, args.start, args.end)
    if args.split:
        report(trades, args.start, args.split - timedelta(days=1))
        report(trades, args.split, args.end)


if __name__ == "__main__":
    main()
