#!/usr/bin/env python3
"""SOXSUSDT 永續：用已收盤的 1m / 5m K 抓起跌候選，不下單。只需 Python 3.10+。"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
import zipfile
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, time as day_time, timedelta, timezone
from statistics import mean
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


MIN = 60_000
TPE = timezone(timedelta(hours=8), "Asia/Taipei")
REST = "https://fapi.binance.com/fapi/v1/klines"
ARCHIVE = "https://data.binance.vision/data/futures/um/daily/klines"


@dataclass(frozen=True)
class Bar:
    start: int  # Binance open_time，毫秒
    open: float
    low: float
    close: float
    volume: float

    @classmethod
    def from_kline(cls, row):
        return cls(int(row[0]), float(row[1]), float(row[3]), float(row[4]), float(row[5]))


@dataclass(frozen=True)
class Signal:
    stage: str
    at: int  # 最早可知時間（收盤邊界），不是 K 棒開盤時間
    price: float
    support: float
    floor5: float
    ratio: float  # 預警那根的 1m 量比


class Detector:
    def __init__(self, min_ratio=1.5):
        self.min_ratio = min_ratio
        self.minutes = deque(maxlen=24)
        self.fives = deque(maxlen=6)  # 完整 5m 的 (low, close)
        self.pending = None
        self.locked = False

    def feed(self, bar: Bar) -> list[Signal]:
        """只餵已收完的 1m K。重疊不重發；缺分鐘則重新暖機，不拼殘缺 5m。"""
        m = self.minutes
        if m and bar.start <= m[-1].start:
            return []
        if m and bar.start != m[-1].start + MIN:
            m.clear()
            self.fives.clear()
            self.pending = None
            self.locked = False

        at = bar.start + MIN
        out = []
        if self.pending and (at > self.pending.at + 15 * MIN or bar.close >= self.pending.support):
            self.pending = None

        if not self.pending and not self.locked and len(m) == 24 and len(self.fives) == 6:
            prev = list(m)
            support = min(b.low for b in prev[-5:])
            if bar.close < min(bar.open, support):
                vol = mean(b.volume for b in prev[-20:])
                ma7 = (sum(b.close for b in prev[-6:]) + bar.close) / 7
                ma25 = (sum(b.close for b in prev) + bar.close) / 25
                if vol > 0 and bar.volume / vol >= self.min_ratio and bar.close < ma7 < ma25:
                    floor5 = min(low for low, _ in self.fives)
                    self.pending = Signal("1m 預警", at, bar.close, support, floor5, bar.volume / vol)
                    out.append(self.pending)

        m.append(bar)
        if at % (5 * MIN) == 0 and len(m) >= 5:
            if self.pending and bar.close < self.pending.floor5:
                p = self.pending
                out.append(Signal("5m 確認", at, bar.close, p.support, p.floor5, p.ratio))
                self.pending = None
                self.locked = True
            elif self.locked and bar.close > mean(c for _, c in self.fives):
                # 收回當根 5m MA7（等價於高於前 6 根均價），才允許下一波。
                self.locked = False
            self.fives.append((min(b.low for b in list(m)[-5:]), bar.close))
        return out


def replay_day(symbol, day):
    """台北一日橫跨兩份 UTC 日檔；前一份也提供盤前暖機資料。"""
    start = datetime.combine(day, day_time(), TPE)
    start_ms = int(start.timestamp() * 1000)
    end_ms = start_ms + 1440 * MIN

    def bars():
        for utc_day in (start.astimezone(timezone.utc).date(), day):
            url = f"{ARCHIVE}/{symbol}/1m/{symbol}-1m-{utc_day}.zip"
            with urlopen(url, timeout=20) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
                with z.open(z.namelist()[0]) as f:
                    for row in csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                        if row[0] == "open_time":
                            continue
                        bar = Bar.from_kline(row)
                        if bar.start + MIN >= end_ms:
                            return
                        yield bar

    return start_ms, bars()


def closed_page(symbol, end, start=None):
    """end 是最後容許的收盤邊界；不用 API 當前尚在變動的 K。"""
    params = dict(symbol=symbol, interval="1m", limit=499, endTime=end - 1)
    if start is not None:
        params["startTime"] = start
    with urlopen(REST + "?" + urlencode(params), timeout=15) as r:
        rows = json.load(r)
    if not isinstance(rows, list):
        raise ValueError(f"行情 API 未回傳 K 線：{rows}")
    return [Bar.from_kline(row) for row in rows if int(row[0]) + MIN <= end]


def emit(symbol, s):
    when = datetime.fromtimestamp(s.at / 1000, TPE).strftime("%Y-%m-%d %H:%M")
    print(f"{when} 台北 | {symbol} | {s.stage} | 收盤 {s.price:g} | "
          f"1m 支撐 {s.support:g} | 5m 支撐 {s.floor5:g} | 預警量比 {s.ratio:.2f}x", flush=True)


def live(symbol, detector, watch):
    cursor = None
    if watch:
        print(f"監看 {symbol}；從最近收盤開始提醒，Ctrl+C 結束。", flush=True)
    while True:
        end = int(time.time() // 60) * MIN
        try:
            first_page = cursor is None
            while cursor is None or cursor < end:
                bars = closed_page(symbol, end, cursor)
                if not bars or (cursor is not None and bars[-1].start < cursor):
                    break
                for b in bars:
                    for signal in detector.feed(b):
                        if not watch or not first_page or signal.at == end:
                            emit(symbol, signal)
                cursor = bars[-1].start + MIN
            if not watch:
                return
        except (URLError, TimeoutError) as e:
            if not watch or (isinstance(e, HTTPError) and e.code < 500):
                raise
            print(f"連線中斷，下分鐘重試：{e}", file=sys.stderr)
        time.sleep(62 - time.time() % 60)  # 留兩秒讓交易所結算


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--date", type=date.fromisoformat, help="回放指定台北日期 YYYY-MM-DD（已發布日檔）")
    mode.add_argument("--watch", action="store_true", help="持續監看；不指定模式則掃描最近 499 分鐘")
    parser.add_argument("--symbol", default="SOXSUSDT", help="幣安 USDⓈ-M 永續合約代號")
    parser.add_argument("--volume-ratio", type=float, default=1.5, help="1m 預警最低量比（預設 1.5）")
    args = parser.parse_args()
    if not (math.isfinite(args.volume_ratio) and args.volume_ratio > 0):
        parser.error("--volume-ratio 必須為正數")
    symbol = args.symbol.upper()
    detector = Detector(args.volume_ratio)
    try:
        if args.date:
            start, bars = replay_day(symbol, args.date)
            for b in bars:
                for s in detector.feed(b):
                    if s.at >= start:
                        emit(symbol, s)
        else:
            live(symbol, detector, args.watch)
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        parser.exit(1, f"無法讀取 {symbol} 行情：{e}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
