#!/usr/bin/env python3
"""SOXL 1214：幣安 SOXLUSDT 永續 1 分 K 起跌預警、取消與確認（僅提示）。"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
from urllib.error import HTTPError
from urllib.request import urlopen

TPE = timezone(timedelta(hours=8))
MINUTE = 60_000
WINDOW = 15
LOOKBACK = 30
FILTERS = ("raw", "15m", "60m", "both")
# 14 根完整 15 分 K，加上當前尚未收完的最多 14 分鐘。
CONTEXT_BARS = 14 * 15 + 14
WARMUP = max(LOOKBACK + WINDOW, CONTEXT_BARS - 1)
LIVE = "https://www.binance.com/fapi/v1/klines?symbol=SOXLUSDT&interval=1m&limit=300"
ARCHIVE = "https://data.binance.vision/data/futures/um/daily/klines/SOXLUSDT/1m"


def stamp(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, TPE).strftime("%Y-%m-%d %H:%M")


@dataclass(frozen=True)
class Bar:
    start: int
    high: D
    low: D
    close: D
    volume: D

    @classmethod
    def parse(cls, row):
        return cls(int(row[0]), *(D(str(x)) for x in row[2:6]))


@dataclass(frozen=True)
class Context:
    close15: D
    ma14: D
    range60: D

    @classmethod
    def from_bars(cls, bars: list[Bar]) -> Context | None:
        """bars 為連續已收盤分鐘，依整刻及整點切齊，不使用未完成的大週期 K。"""
        end_minute = bars[-1].start // MINUTE + 1
        end15 = len(bars) - end_minute % 15
        end60 = len(bars) - end_minute % 60
        if end15 < 14 * 15 or end60 < 60:
            return None
        closes = [bars[end15 - 1 - 15 * i].close for i in range(14)]
        hour = bars[end60 - 60:end60]
        high, low = max(b.high for b in hour), min(b.low for b in hour)
        return cls(closes[0], sum(closes) / 14, (high - low) / low)

    def passes(self, mode: str) -> bool:
        above = self.close15 > self.ma14
        active = self.range60 > D("0.02")
        return {"raw": True, "15m": above, "60m": active, "both": above and active}[mode]

    def __str__(self):
        return (f"15分收 {self.close15:.2f} / MA14 {self.ma14:.2f}，"
                f"60分振幅 {self.range60:.2%}")


@dataclass(frozen=True)
class Signal:
    kind: str
    bar: Bar
    detail: str
    context: Context | None = None

    def __str__(self):
        extra = f" | {self.context}" if self.context else ""
        return (f"{stamp(self.bar.start)} K（{stamp(self.bar.start + MINUTE)[-5:]} 收盤，台北）"
                f" SOXLUSDT {self.kind} | 收 {self.bar.close:.2f} | {self.detail}{extra}")


class Detector:
    """傳入依時間排序的已收盤 K；重疊的輪詢資料不重發。"""

    def __init__(self, mode: str = "15m"):
        self.mode = mode
        self.history: deque[Bar] = deque(maxlen=CONTEXT_BARS)
        self.armed: int | None = None

    def update(self, bar: Bar) -> Signal | None:
        if self.history:
            delta = bar.start - self.history[-1].start
            if delta <= 0:
                return None
            if delta != MINUTE:
                self.history.clear()
                self.armed = None

        prev = list(self.history)[-LOOKBACK:]
        self.history.append(bar)
        if len(prev) < LOOKBACK:
            return None

        closes = [b.close for b in prev[1:]] + [bar.close]
        ma7, ma14, ma25 = (sum(closes[-n:]) / n for n in (7, 14, 25))
        top, bottom = max(ma7, ma14, ma25), min(ma7, ma14, ma25)
        span = bar.high - bar.low
        weak = span > 0 and bar.close - bar.low <= span * D("0.35")
        floor = min(b.low for b in prev)
        mean_volume = sum(b.volume for b in prev[-20:]) / 20
        vol = bar.volume / mean_volume if mean_volume else D(0)

        if self.armed is not None:
            source = stamp(self.armed)[-5:]
            if bar.close > top:
                self.armed = None
                return Signal("取消", bar, f"{source} 預警失效，收回短均線上方")
            if weak and ma7 < ma14 < ma25 and bar.close < floor and vol >= D("1.8"):
                self.armed = None
                context = Context.from_bars(list(self.history))
                if self.mode != "raw" and (context is None or not context.passes(self.mode)):
                    reason = f"未通過 {self.mode} 濾網" if context else "大週期資料不足"
                    return Signal("過濾", bar, f"{source} 預警，{reason}", context)
                detail = f"{source} 預警，跌破前30根低點 {floor:.2f}，量 {vol:.2f} 倍"
                return Signal("起跌確認", bar, detail, context)

        # 再次出現預警可重算 15 根，但不能在預警當根就確認。
        if (weak and top <= bottom * D("1.0035") and bar.high >= top
                and bar.close < bottom and span >= bar.close * D("0.0035")
                and bar.close < min(b.low for b in prev[-10:])):
            self.armed = bar.start
            width = (top / bottom - 1) * 100
            return Signal("起跌預警", bar, f"短均寬 {width:.3f}%，量 {vol:.2f} 倍，等候 {WINDOW} 根")

        if self.armed is not None and bar.start - self.armed >= WINDOW * MINUTE:
            self.armed = None
            return Signal("逾期", bar, f"{WINDOW} 根內未確認")
        return None


def archive_rows(period: str):
    """幣安 UTC 日檔 YYYY-MM-DD 或月檔 YYYY-MM。"""
    base = ARCHIVE if len(period) == 10 else ARCHIVE.replace("/daily/", "/monthly/")
    name = f"SOXLUSDT-1m-{period}"
    with urlopen(f"{base}/{name}.zip", timeout=20) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
            with archive.open(name + ".csv") as data:
                for row in csv.reader(io.TextIOWrapper(data, encoding="utf-8-sig")):
                    if row[0] != "open_time":
                        yield row


def midnight(day: date) -> int:
    return int(datetime.combine(day, datetime.min.time(), TPE).timestamp() * 1000)


def archive_range(day: date, last: date):
    while day <= last:
        next_month = (day.replace(day=28) + timedelta(days=4)).replace(day=1)
        if (min(last + timedelta(days=1), next_month) - day).days >= 7:
            try:
                yield from archive_rows(day.strftime("%Y-%m"))
                day = next_month
                continue
            except HTTPError as exc:
                if exc.code != 404:  # 月檔尚未發布時改讀逐日檔
                    raise
        while day < next_month and day <= last:
            yield from archive_rows(day.isoformat())
            day += timedelta(days=1)


def history(start: int, end: int):
    """依 UTC 日／月下載 [start, end)，缺分鐘則停止，不能跨缺口計算均線。"""
    day = datetime.fromtimestamp(start / 1000, timezone.utc).date()
    last = datetime.fromtimestamp((end - 1) / 1000, timezone.utc).date()
    expected = start
    for row in archive_range(day, last):
        ts = int(row[0])
        if ts < start or ts >= end:
            continue
        if ts != expected:
            raise ValueError(f"歷史資料不連續：{stamp(expected)}（台北）")
        expected += MINUTE
        yield row
    if expected != end:
        raise ValueError("指定區間歷史資料尚未完整")


def replay(day: date, mode: str = "15m"):
    start = midnight(day)
    detector = Detector(mode)
    for row in history(start - WARMUP * MINUTE, start + 1440 * MINUTE):
        bar = Bar.parse(row)
        signal = detector.update(bar)
        if signal and bar.start >= start:
            yield signal


def poll(detector: Detector):
    # 以發出請求前的時間為準，避免下載跨分鐘時把未收盤的快照當收盤價。
    now = int(time.time() * 1000)
    with urlopen(LIVE, timeout=15) as response:
        rows = json.load(response)
    if not isinstance(rows, list):
        raise ValueError("幣安未回傳 K 線清單")
    closed = [Bar.parse(row) for row in rows if int(row[0]) + MINUTE <= now]
    required = LOOKBACK + WINDOW if detector.mode == "raw" else WARMUP
    if len(closed) <= required or closed[-1].start != (now // MINUTE - 1) * MINUTE:
        raise ValueError("尚未取得最新已收盤 K 線")
    if any(b.start - a.start != MINUTE for a, b in zip(closed, closed[1:])):
        raise ValueError("行情不連續，暫停判斷")

    if not detector.history or closed[0].start > detector.history[-1].start + MINUTE:
        # 啟動或斷線超過可補的範圍時，只重建狀態，不把舊訊號當成新訊號。
        for bar in closed[:-1]:
            detector.update(bar)
        latest = closed[-1]
        signal = detector.update(latest)
        state = f"等待確認（{stamp(detector.armed)} 預警）" if detector.armed is not None else "無新訊號"
        print(signal or f"{stamp(latest.start)} K（台北）SOXLUSDT 收 {latest.close:.2f} | {state}", flush=True)
        return

    for bar in closed:
        signal = detector.update(bar)
        if signal:
            print(signal, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__ + " 預設持續監看，Ctrl+C 結束。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="只檢查最新已收盤 K")
    mode.add_argument("--replay", type=date.fromisoformat, metavar="YYYY-MM-DD",
                      help="回放台北日期的幣安日檔，例如 2026-11-04")
    parser.add_argument("--filter", choices=FILTERS, default="15m",
                        help="確認濾網：15m（預設）、60m、both（兩者皆通過）、raw（原版）")
    args = parser.parse_args()
    detector = Detector(args.filter)
    while True:
        try:
            if args.replay:
                signals = list(replay(args.replay, args.filter))
                for signal in signals:
                    print(signal)
                print(f"{args.replay}（台北）{args.filter} 起跌確認 {sum(s.kind == '起跌確認' for s in signals)} 次")
                return 0
            poll(detector)
            if args.once:
                return 0
        except (OSError, ValueError, zipfile.BadZipFile, KeyError, IndexError, ArithmeticError) as exc:
            print(f"SOXLUSDT 資料讀取失敗：{exc}", file=sys.stderr)
            if args.replay or args.once:
                return 1
            time.sleep(10)
            continue
        time.sleep(60 - time.time() % 60 + 2)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
