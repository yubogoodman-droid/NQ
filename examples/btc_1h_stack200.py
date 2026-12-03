#!/usr/bin/env python3
"""BTC 現貨 1 小時：7 / 14 / 25 多頭排列，收盤站上 MA200 的那根。

進場（不看未來，用當根收盤才知道）：
  前一根收盤 <= MA200，當根收盤 > MA200，
  同時 MA7 > MA14 > MA25，收盤 > MA7。
  進場價 = 該根收盤。已有持倉不再進。

出場（從下一根收盤開始看）：
  MA7 > MA14 > MA25 不再成立，或收盤 < MA200。
  出場價 = 該根收盤。
  收盤只跌破 MA7、三條均線仍多頭且價還在 MA200 上，不出場。

報酬未扣手續費與滑價。另列幣安合約慣用的來回 0.08%。
加總是各筆相加，不是複利。

用法:
  python3 examples/btc_1h_stack200.py --days 30 --html docs/btc-1h-stack200-30d/index.html
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Optional, Sequence
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

TPE = ZoneInfo("Asia/Taipei")
VISION = "https://data.binance.vision/data/spot"
FEE_ROUND_TRIP = 0.0008


@dataclass(frozen=True)
class Trade:
    entry_idx: int
    exit_idx: Optional[int]
    entry_price: float
    exit_price: Optional[float]
    reason: str

    @property
    def closed(self) -> bool:
        return self.exit_idx is not None and self.exit_price is not None

    @property
    def pnl_pct(self) -> Optional[float]:
        if not self.closed:
            return None
        return self.exit_price / self.entry_price - 1.0


def sma(close: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(close), np.nan)
    if n <= 0 or len(close) < n:
        return out
    csum = np.cumsum(close, dtype=float)
    out[n - 1 :] = (csum[n - 1 :] - np.concatenate([[0.0], csum[:-n]])) / n
    return out


def _finite(*vals: float) -> bool:
    return all(np.isfinite(v) for v in vals)


def alert_indexes(
    close: np.ndarray,
    ma7: np.ndarray,
    ma14: np.ndarray,
    ma25: np.ndarray,
    ma200: np.ndarray,
) -> list[int]:
    """多頭排列站上 MA200 的那幾根。下一根還在上面不算新通知。"""
    return [i for i in range(1, len(close)) if entry_bar(close, ma7, ma14, ma25, ma200, i)]


def entry_bar(
    close: np.ndarray,
    ma7: np.ndarray,
    ma14: np.ndarray,
    ma25: np.ndarray,
    ma200: np.ndarray,
    i: int,
) -> bool:
    """收盤剛站上 MA200，而且 7 > 14 > 25、收盤在 MA7 之上。"""
    if i < 1:
        return False
    c = float(close[i])
    prev_c = float(close[i - 1])
    a7, a14, a25, a200 = (float(ma7[i]), float(ma14[i]), float(ma25[i]), float(ma200[i]))
    p200 = float(ma200[i - 1])
    if not _finite(c, prev_c, a7, a14, a25, a200, p200):
        return False
    crossed = prev_c <= p200 and c > a200
    stacked = a7 > a14 > a25
    return bool(crossed and stacked and c > a7)


def regime_broken(
    close: np.ndarray,
    ma7: np.ndarray,
    ma14: np.ndarray,
    ma25: np.ndarray,
    ma200: np.ndarray,
    i: int,
) -> Optional[str]:
    """多頭排列或站上 MA200 結束。只跌破 MA7 不算。"""
    c, a7, a14, a25, a200 = (float(close[i]), float(ma7[i]), float(ma14[i]), float(ma25[i]), float(ma200[i]))
    if not _finite(c, a7, a14, a25, a200):
        return None
    reasons = []
    if not (a7 > a14 > a25):
        reasons.append("排列破壞")
    if c < a200:
        reasons.append("收盤跌破MA200")
    if not reasons:
        return None
    return "+".join(reasons)


def simulate(
    close: np.ndarray,
    ma7: np.ndarray,
    ma14: np.ndarray,
    ma25: np.ndarray,
    ma200: np.ndarray,
    *,
    entry_from: int = 0,
    entry_to: Optional[int] = None,
) -> list[Trade]:
    """進場時間落在 [entry_from, entry_to]（含）才算一筆。出場可以在窗之後。"""
    n = len(close)
    last = n - 1 if entry_to is None else min(entry_to, n - 1)
    trades: list[Trade] = []
    i = max(1, entry_from)
    while i <= last:
        if not entry_bar(close, ma7, ma14, ma25, ma200, i):
            i += 1
            continue
        entry_i = i
        exit_i: Optional[int] = None
        reason = "open"
        j = i + 1
        while j < n:
            why = regime_broken(close, ma7, ma14, ma25, ma200, j)
            if why:
                exit_i = j
                reason = why
                break
            j += 1
        if exit_i is None:
            trades.append(
                Trade(entry_i, None, float(close[entry_i]), None, "open")
            )
            break
        trades.append(
            Trade(entry_i, exit_i, float(close[entry_i]), float(close[exit_i]), reason)
        )
        i = exit_i + 1
    return trades


def rejected_crosses(
    close: np.ndarray,
    ma7: np.ndarray,
    ma14: np.ndarray,
    ma25: np.ndarray,
    ma200: np.ndarray,
    *,
    entry_from: int = 0,
    entry_to: Optional[int] = None,
) -> list[tuple[int, str]]:
    """收盤剛站上 MA200，但當根不是多頭排列或收盤不在 MA7 上。"""
    n = len(close)
    last = n - 1 if entry_to is None else min(entry_to, n - 1)
    out: list[tuple[int, str]] = []
    for i in range(max(1, entry_from), last + 1):
        c, a7, a14, a25, a200 = (float(close[i]), float(ma7[i]), float(ma14[i]), float(ma25[i]), float(ma200[i]))
        prev_c, p200 = float(close[i - 1]), float(ma200[i - 1])
        if not _finite(c, prev_c, a7, a14, a25, a200, p200):
            continue
        if not (prev_c <= p200 and c > a200):
            continue
        if entry_bar(close, ma7, ma14, ma25, ma200, i):
            continue
        why = []
        if not (a7 > a14):
            why.append("MA7≤MA14")
        elif not (a14 > a25):
            why.append("MA14≤MA25")
        if not (c > a7):
            why.append("收盤≤MA7")
        out.append((i, "、".join(why) if why else "未進場"))
    return out


def _vision_zip(url: str) -> list[tuple]:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=60) as resp:
        raw = resp.read()
    zf = zipfile.ZipFile(io.BytesIO(raw))
    rows = []
    for line in zf.read(zf.namelist()[0]).decode().strip().splitlines():
        p = line.split(",")
        ts = int(float(p[0]))
        if ts > 10_000_000_000_000:
            ts /= 1_000_000
        elif ts > 10_000_000_000:
            ts /= 1000
        ot = datetime.fromtimestamp(ts, TPE)
        o, h, l, c = (float(p[1]), float(p[2]), float(p[3]), float(p[4]))
        v = float(p[5])
        rows.append((ot, o, h, l, c, v))
    return rows


def load_btcusdt_1h(start: datetime, end: datetime) -> pd.DataFrame:
    """現貨 BTCUSDT 1h。月檔沒有的月份改抓日檔。時間為 Asia/Taipei。"""
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start/end 需要時區")
    rows: list[tuple] = []
    cursor = datetime(start.year, start.month, 1, tzinfo=TPE)
    end_month = datetime(end.year, end.month, 1, tzinfo=TPE)
    while cursor <= end_month:
        ym = cursor.strftime("%Y-%m")
        url = f"{VISION}/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-{ym}.zip"
        try:
            rows.extend(_vision_zip(url))
        except Exception:
            day = cursor
            next_month = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
            while day < next_month and day <= end + timedelta(days=1):
                ds = day.strftime("%Y-%m-%d")
                daily = f"{VISION}/daily/klines/BTCUSDT/1h/BTCUSDT-1h-{ds}.zip"
                try:
                    rows.extend(_vision_zip(daily))
                except Exception:
                    if day.date() < end.date():
                        pass
                    else:
                        break
                day += timedelta(days=1)
        if cursor.month == 12:
            cursor = cursor.replace(year=cursor.year + 1, month=1)
        else:
            cursor = cursor.replace(month=cursor.month + 1)
    if not rows:
        raise RuntimeError("沒有抓到 BTCUSDT 1h")
    frame = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    frame = frame.drop_duplicates("time").sort_values("time")
    frame = frame[(frame["time"] >= start) & (frame["time"] <= end)]
    return frame.set_index("time")


def prepare(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    close = df["close"].to_numpy(float)
    return close, sma(close, 7), sma(close, 14), sma(close, 25), sma(close, 200)


def excursion(df: pd.DataFrame, trade: Trade) -> tuple[float, float]:
    """持有期間（含進出場那根）最高 / 最低相對進場價。"""
    end = trade.exit_idx if trade.exit_idx is not None else len(df) - 1
    high = float(df["high"].iloc[trade.entry_idx : end + 1].max())
    low = float(df["low"].iloc[trade.entry_idx : end + 1].min())
    return high / trade.entry_price - 1.0, low / trade.entry_price - 1.0


def _fmt_ts(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%d %H:%M")


def summed_drawdown(pnls: Sequence[float]) -> float:
    """各筆報酬依序相加後，從高點回落的最大幅度。不是複利淨值。"""
    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for p in pnls:
        eq += float(p)
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
    return max_dd


def summarize(trades: Sequence[Trade]) -> dict:
    closed = [t for t in trades if t.closed]
    pnls = [t.pnl_pct for t in closed if t.pnl_pct is not None]
    wins = sum(1 for p in pnls if p > 0)
    return {
        "n": len(trades),
        "closed": len(closed),
        "open": sum(1 for t in trades if not t.closed),
        "wins": wins,
        "win_rate": (wins / len(pnls)) if pnls else None,
        "avg": float(np.mean(pnls)) if pnls else None,
        "sum": float(np.sum(pnls)) if pnls else None,
        "net_sum": float(np.sum(pnls) - FEE_ROUND_TRIP * len(pnls)) if pnls else None,
        "worst": float(min(pnls)) if pnls else None,
        "max_dd": summed_drawdown(pnls) if pnls else None,
    }


def four_h_open(ts: datetime) -> pd.Timestamp:
    """幣安 4 小時 K 的開盤：UTC 0/4/8/12/16/20，回台北時間。"""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize(TPE)
    else:
        t = t.tz_convert(TPE)
    return t.tz_convert("UTC").floor("4h").tz_convert(TPE)


def four_h_asof(df: pd.DataFrame, asof_idx: int) -> pd.DataFrame:
    """通知那根 1 小時收盤當下的 4 小時 K。

    已走完的 4 小時用整根。包含這根 1 小時的那根 4 小時，只加到這根收盤，
    後面的 1 小時不放進去。
    """
    sl = df.iloc[: asof_idx + 1]
    opens = [four_h_open(ts) for ts in sl.index]
    out = sl.groupby(opens, sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    out.index.name = "time"
    return out


def four_h_view(df: pd.DataFrame, asof_idx: int) -> dict:
    """當下那根 4 小時的開盤時間、第幾根 1 小時、OHLC，以及 4 小時均線。"""
    bars = four_h_asof(df, asof_idx)
    opened = pd.Timestamp(bars.index[-1])
    asof = pd.Timestamp(df.index[asof_idx])
    if asof.tzinfo is None:
        asof = asof.tz_localize(TPE)
    hour = int((asof - opened) / pd.Timedelta(hours=1)) + 1
    close = bars["close"].to_numpy(float)
    ma7, ma14, ma25, ma200 = sma(close, 7), sma(close, 14), sma(close, 25), sma(close, 200)
    last = bars.iloc[-1]
    return {
        "bars": bars,
        "open_time": opened.to_pydatetime(),
        "hour": hour,
        "closed": hour >= 4,
        "o": float(last["open"]),
        "h": float(last["high"]),
        "l": float(last["low"]),
        "c": float(last["close"]),
        "ma7": float(ma7[-1]),
        "ma14": float(ma14[-1]),
        "ma25": float(ma25[-1]),
        "ma200": float(ma200[-1]),
        "ma_pack": (ma7, ma14, ma25, ma200),
    }


def four_h_blurb(df: pd.DataFrame, asof_idx: int) -> str:
    view = four_h_view(df, asof_idx)
    status = "已收" if view["closed"] else "未收完"
    lines = [
        f"4h {view['open_time']:%m-%d %H:%M} 開 第{view['hour']}/4 根{status}",
        f"O {view['o']:,.2f}  H {view['h']:,.2f}  L {view['l']:,.2f}  C {view['c']:,.2f}",
    ]
    if all(np.isfinite(view[k]) for k in ("ma7", "ma14", "ma25", "ma200")):
        lines.append(
            f"4h MA7 {view['ma7']:,.2f}  MA14 {view['ma14']:,.2f}  "
            f"MA25 {view['ma25']:,.2f}  MA200 {view['ma200']:,.2f}"
        )
    return "\n".join(lines)


def candle_svg(
    df: pd.DataFrame,
    ma7: np.ndarray,
    ma14: np.ndarray,
    ma25: np.ndarray,
    ma200: np.ndarray,
    left: int,
    right: int,
    trade: Trade,
    *,
    mark_label: str = "通知",
) -> str:
    """K 棒直接畫進 SVG，不靠外部腳本，頁面擋 JavaScript 也看得到。"""
    width, height = 680, 390
    pad_l, pad_r, pad_t, pad_b = 8, 64, 28, 36
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    sl = df.iloc[left : right + 1]
    n = len(sl)
    if n == 0:
        return ""
    opens = sl["open"].to_numpy(float)
    highs = sl["high"].to_numpy(float)
    lows = sl["low"].to_numpy(float)
    closes = sl["close"].to_numpy(float)
    series = [highs, lows, closes, opens]
    for arr in (ma7, ma14, ma25, ma200):
        window = arr[left : right + 1]
        finite = window[np.isfinite(window)]
        if len(finite):
            series.append(finite)
    lo = float(min(np.min(s) for s in series))
    hi = float(max(np.max(s) for s in series))
    if hi <= lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.06
    lo -= pad
    hi += pad

    def y_of(price: float) -> float:
        return pad_t + (hi - price) / (hi - lo) * plot_h

    def x_of(i: int) -> float:
        return pad_l + (i + 0.5) * plot_w / n

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="K線">',
        f'<rect width="{width}" height="{height}" fill="#0b0e11"/>',
    ]
    for k in range(5):
        price = lo + (hi - lo) * k / 4
        y = y_of(price)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#21262d"/>'
        )
        parts.append(
            f'<text x="{width - pad_r + 6}" y="{y + 4:.1f}" fill="#8b949e" font-size="11">{price:,.0f}</text>'
        )

    def poly(values: np.ndarray, color: str) -> None:
        pts = []
        for i, val in enumerate(values):
            if not np.isfinite(val):
                continue
            pts.append(f"{x_of(i):.1f},{y_of(float(val)):.1f}")
        if len(pts) >= 2:
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{" ".join(pts)}"/>'
            )

    poly(ma200[left : right + 1], "#8d6e63")
    poly(ma25[left : right + 1], "#d28cff")
    poly(ma14[left : right + 1], "#4dd0e1")
    poly(ma7[left : right + 1], "#f0b90b")

    body_w = max(2.0, plot_w / n * 0.62)
    for i in range(n):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        color = "#3fb950" if c >= o else "#f85149"
        x = x_of(i)
        parts.append(
            f'<line x1="{x:.1f}" y1="{y_of(h):.1f}" x2="{x:.1f}" y2="{y_of(l):.1f}" stroke="{color}" stroke-width="1"/>'
        )
        top = min(y_of(o), y_of(c))
        bot = max(y_of(o), y_of(c))
        if bot - top < 1:
            bot = top + 1
        parts.append(
            f'<rect x="{x - body_w / 2:.1f}" y="{top:.1f}" width="{body_w:.1f}" height="{bot - top:.1f}" fill="{color}"/>'
        )

    def marker(idx: int, color: str, label: str, *, badge: bool) -> None:
        if idx < left or idx > right:
            return
        i = idx - left
        x = x_of(i)
        dash = "" if badge else ' stroke-dasharray="3 3"'
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{height - pad_b}" stroke="{color}" stroke-width="{"2.4" if badge else "1"}"{dash}/>'
        )
        y_px = y_of(float(closes[i]))
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y_px:.1f}" r="{"8" if badge else "4"}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
        top = min(y_of(float(opens[i])), y_of(float(closes[i])))
        bot = max(y_of(float(opens[i])), y_of(float(closes[i])))
        if bot - top < 1:
            bot = top + 1
        parts.append(
            f'<rect x="{x - body_w / 2 - 1.5:.1f}" y="{top - 1.5:.1f}" width="{body_w + 3:.1f}" height="{bot - top + 3:.1f}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        if not badge:
            parts.append(
                f'<text x="{x + 4:.1f}" y="{pad_t + 14}" fill="{color}" font-size="12">{label}</text>'
            )
            return
        label_w = 13 * len(label) + 10
        y_badge = y_of(float(highs[i])) - 26
        if y_badge < pad_t + 4:
            y_badge = y_of(float(lows[i])) + 8
        parts.append(
            f'<rect x="{x - label_w / 2:.1f}" y="{y_badge:.1f}" width="{label_w}" height="18" rx="4" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y_badge + 13:.1f}" fill="#0b0e11" font-size="12" font-weight="700" text-anchor="middle">{label}</text>'
        )

    marker(trade.entry_idx, "#f0b90b", mark_label, badge=True)
    if trade.exit_idx is not None:
        marker(trade.exit_idx, "#f85149", "出場", badge=False)

    label_at = {0, n - 1}
    if left <= trade.entry_idx <= right:
        label_at.add(trade.entry_idx - left)
    if trade.exit_idx is not None and left <= trade.exit_idx <= right:
        label_at.add(trade.exit_idx - left)
    for i in sorted(label_at):
        ts = sl.index[i]
        anchor = "start" if i < n * 0.15 else "end" if i > n * 0.85 else "middle"
        parts.append(
            f'<text x="{x_of(i):.1f}" y="{height - 12}" fill="#8b949e" font-size="11" text-anchor="{anchor}">{ts.strftime("%m-%d %H:%M")}</text>'
        )
    legend = [("MA7", "#f0b90b"), ("MA14", "#4dd0e1"), ("MA25", "#d28cff"), ("MA200", "#8d6e63")]
    lx = pad_l
    for name, color in legend:
        parts.append(f'<rect x="{lx}" y="8" width="12" height="3" fill="{color}"/>')
        parts.append(f'<text x="{lx + 16}" y="14" fill="#c9d1d9" font-size="11">{name}</text>')
        lx += 62
    parts.append("</svg>")
    return "".join(parts)


def render_html(
    df: pd.DataFrame,
    trades: Sequence[Trade],
    rejected: Sequence[tuple[int, str]],
    *,
    window_start: datetime,
    window_end: datetime,
    days: int,
    coverage_note: str = "",
) -> str:
    stats = summarize(trades)
    ma7 = sma(df["close"].to_numpy(float), 7)
    ma14 = sma(df["close"].to_numpy(float), 14)
    ma25 = sma(df["close"].to_numpy(float), 25)
    ma200 = sma(df["close"].to_numpy(float), 200)

    def card(trade: Trade) -> str:
        et = df.index[trade.entry_idx]
        xt = df.index[trade.exit_idx] if trade.exit_idx is not None else None
        mfe, mae = excursion(df, trade)
        pnl = trade.pnl_pct
        pnl_txt = f"{pnl * 100:+.2f}%" if pnl is not None else "未平"
        hold = (trade.exit_idx - trade.entry_idx) if trade.exit_idx is not None else "—"
        net = (pnl - FEE_ROUND_TRIP) * 100 if pnl is not None else None
        net_txt = f"{net:+.2f}%" if net is not None else "—"
        h4 = four_h_view(df, trade.entry_idx)
        h4_status = "已收" if h4["closed"] else "未收完"
        ma_txt = "—"
        if all(np.isfinite(h4[k]) for k in ("ma7", "ma14", "ma25", "ma200")):
            ma_txt = (
                f"MA7 {h4['ma7']:,.0f}　MA14 {h4['ma14']:,.0f}　"
                f"MA25 {h4['ma25']:,.0f}　MA200 {h4['ma200']:,.0f}"
            )
        return f"""
        <article class="card">
          <div class="row"><span>方向</span><b>做多</b></div>
          <div class="row"><span>進場</span><b>{escape(_fmt_ts(et))}　{trade.entry_price:,.2f}</b></div>
          <div class="row"><span>出場</span><b>{escape(_fmt_ts(xt) if xt else "—")}　{"" if trade.exit_price is None else f"{trade.exit_price:,.2f}"}</b></div>
          <div class="row"><span>原因</span><b>{escape(trade.reason)}</b></div>
          <div class="row"><span>持有</span><b>{hold} 根</b></div>
          <div class="row"><span>報酬</span><b class="{'up' if pnl and pnl > 0 else 'down'}">{pnl_txt}</b></div>
          <div class="row"><span>扣 0.08% 來回</span><b>{net_txt}</b></div>
          <div class="row"><span>持有高 / 低</span><b>{mfe * 100:+.2f}% / {mae * 100:+.2f}%</b></div>
          <div class="row"><span>當下 4h</span><b>{escape(h4['open_time'].strftime('%m-%d %H:%M'))} 開　第 {h4['hour']}/4 根{h4_status}</b></div>
          <div class="row"><span>4h OHLC</span><b>{h4['o']:,.2f} / {h4['h']:,.2f} / {h4['l']:,.2f} / {h4['c']:,.2f}</b></div>
          <div class="row"><span>4h 均線</span><b>{ma_txt}</b></div>
        </article>
        """

    rej_rows = []
    for i, why in rejected:
        ts = df.index[i]
        rej_rows.append(
            f"<li>{escape(_fmt_ts(ts))}　收盤 {df['close'].iloc[i]:,.2f}　{escape(why)}</li>"
        )
    rej_html = "\n".join(rej_rows) if rej_rows else "<li>沒有</li>"

    blocks: list[str] = []
    if not trades:
        blocks.append("<p class='empty'>這段沒有進場。</p>")
    for trade in trades:
        end = trade.exit_idx if trade.exit_idx is not None else len(df) - 1
        left = max(0, trade.entry_idx - 24)
        right = min(len(df) - 1, end + 12)
        blocks.append(card(trade))
        blocks.append('<p class="chart-title">1 小時</p>')
        blocks.append(candle_svg(df, ma7, ma14, ma25, ma200, left, right, trade))
        h4 = four_h_view(df, trade.entry_idx)
        h4_df = h4["bars"]
        h4_ma7, h4_ma14, h4_ma25, h4_ma200 = h4["ma_pack"]
        h4_right = len(h4_df) - 1
        h4_left = max(0, h4_right - 41)
        h4_trade = Trade(h4_right, None, h4["c"], None, "")
        status = "這根已收" if h4["closed"] else "這根還沒收完"
        blocks.append(
            f'<p class="chart-title">當下的 4 小時　{escape(h4["open_time"].strftime("%m-%d %H:%M"))} 開　'
            f'第 {h4["hour"]}/4 根，{status}</p>'
        )
        blocks.append(
            candle_svg(
                h4_df, h4_ma7, h4_ma14, h4_ma25, h4_ma200, h4_left, h4_right, h4_trade, mark_label="當下"
            )
        )
    win_txt = "—"
    if stats["win_rate"] is not None:
        win_txt = f"{stats['wins']}/{stats['closed']}　{stats['win_rate'] * 100:.1f}%"
    sum_txt = "—" if stats["sum"] is None else f"{stats['sum'] * 100:+.2f}%"
    net_txt = "—" if stats["net_sum"] is None else f"{stats['net_sum'] * 100:+.2f}%"
    avg_txt = "—" if stats["avg"] is None else f"{stats['avg'] * 100:+.2f}%"
    worst_txt = "—" if stats["worst"] is None else f"{stats['worst'] * 100:+.2f}%"
    dd_txt = "—" if stats["max_dd"] is None else f"{stats['max_dd'] * 100:.2f}%"
    cards = "\n".join(blocks)
    sum_class = "up" if stats["sum"] and stats["sum"] > 0 else "down"
    page = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>BTC 1h 多頭排列上 MA200　__DAYS__ 天</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0; background: #0b0e11; color: #e6edf3;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif;
    }
    .page { max-width: 720px; margin: 0 auto; padding: 16px 14px 40px; }
    h1 { font-size: 20px; margin: 0 0 8px; }
    h2 { font-size: 15px; margin: 22px 0 8px; }
    p, li { color: #c9d1d9; font-size: 14px; line-height: 1.55; }
    .muted { color: #8b949e; }
    .stats { display: flex; gap: 10px; flex-wrap: wrap; margin: 12px 0; }
    .stat {
      background: #161b22; border: 1px solid #30363d; border-radius: 12px;
      padding: 10px 12px; min-width: 120px;
    }
    .stat b { display: block; font-size: 18px; margin-top: 2px; }
    .card {
      background: #161b22; border: 1px solid #30363d; border-radius: 12px;
      padding: 8px 12px; margin: 8px 0 14px;
    }
    .row { display: flex; justify-content: space-between; gap: 12px; padding: 6px 0; border-bottom: 1px solid #21262d; font-size: 14px; }
    .row span { color: #8b949e; }
    .up { color: #3fb950; }
    .down { color: #f85149; }
    ol { padding-left: 18px; }
    .chart-title { margin: 4px 0 6px; color: #8b949e; font-size: 13px; }
    .chart { width: 100%; height: auto; display: block; margin: 0 0 18px; border: 1px solid #30363d; border-radius: 12px; }
  </style>
</head>
<body>
  <div class="page">
    <h1>BTC 1 小時　7／14／25 多頭排列上 MA200</h1>
    <p class="muted">現貨 BTCUSDT，24 小時都算，不是台股 09:00–13:30。進場窗 __WIN_START__ → __WIN_END__（台北）。__NOTE__</p>
    <div class="stats">
      <div class="stat">筆數<b>__CLOSED__ 平 / __OPEN__ 未平</b></div>
      <div class="stat">勝率<b>__WIN_TXT__</b></div>
      <div class="stat">平均<b>__AVG_TXT__</b></div>
      <div class="stat">加總<b class="__SUM_CLASS__">__SUM_TXT__</b></div>
      <div class="stat">扣 0.08%<b>__NET_TXT__</b></div>
      <div class="stat">最大單筆虧損<b>__WORST_TXT__</b></div>
      <div class="stat">最大回撤<b>__DD_TXT__</b></div>
    </div>
    <h2>規則</h2>
    <ol>
      <li>均線是收盤價的簡單移動平均。MA200 用進場窗之前的 K 線暖機。</li>
      <li>進場：前一根收盤 ≤ MA200，當根收盤 &gt; MA200，而且 MA7 &gt; MA14 &gt; MA25，收盤 &gt; MA7。進場價是該根收盤。</li>
      <li>出場：之後第一根不再是 MA7 &gt; MA14 &gt; MA25，或收盤跌破 MA200。出場價是該根收盤。收盤只碰到 MA7 下面、排列還在，不出場。</li>
      <li>沒有固定停損、停利，也沒有時間出場。同一時間只持有一筆。報酬 = 出場價 / 進場價 − 1，未扣手續費。扣 0.08% 是另列的來回估，不是成交假設。最大回撤是各筆報酬依序相加後的高點回落，不是複利。</li>
      <li>每筆下面的 4 小時圖，是 1 小時通知收盤那一刻看得到的 K。進行中的那根只累計到這根 1 小時，不看後面。4 小時不參與進出場。</li>
    </ol>
    <h2>交易</h2>
    __CARDS__
    <h2>收盤站上了 MA200，但這根沒進</h2>
    <ul>
      __REJ__
    </ul>
  </div>
</body>
</html>
"""
    return (
        page.replace("__DAYS__", str(days))
        .replace("__AVG_TXT__", avg_txt)
        .replace("__WIN_START__", escape(_fmt_ts(window_start)))
        .replace("__WIN_END__", escape(_fmt_ts(window_end)))
        .replace("__NOTE__", escape(coverage_note) if coverage_note else "資料到最後一根已收的 1 小時 K。")
        .replace("__CLOSED__", str(stats["closed"]))
        .replace("__OPEN__", str(stats["open"]))
        .replace("__WIN_TXT__", win_txt)
        .replace("__SUM_CLASS__", sum_class)
        .replace("__SUM_TXT__", sum_txt)
        .replace("__NET_TXT__", net_txt)
        .replace("__WORST_TXT__", worst_txt)
        .replace("__DD_TXT__", dd_txt)
        .replace("__CARDS__", cards)
        .replace("__REJ__", rej_html)
    )


def _run_on_frame(
    df: pd.DataFrame, window_start: datetime, window_end: datetime
) -> tuple[pd.DataFrame, list[Trade], list[tuple[int, str]], datetime, datetime]:
    """進場只看窗內。資料先裁到 window_end，出場不會用到窗之後的 K。"""
    kept = [ts.to_pydatetime() <= window_end for ts in df.index]
    df = df.loc[kept]
    if df.empty:
        raise RuntimeError("窗內沒有 K 線")
    close, ma7, ma14, ma25, ma200 = prepare(df)
    times = list(df.index)
    entry_from = next((i for i, ts in enumerate(times) if ts.to_pydatetime() >= window_start), None)
    if entry_from is None:
        raise RuntimeError("窗內沒有 K 線")
    entry_to = len(df) - 1
    trades = simulate(
        close, ma7, ma14, ma25, ma200, entry_from=entry_from, entry_to=entry_to
    )
    rejected = rejected_crosses(
        close, ma7, ma14, ma25, ma200, entry_from=entry_from, entry_to=entry_to
    )
    return df, trades, rejected, times[entry_from].to_pydatetime(), times[entry_to].to_pydatetime()


def run_backtest(days: int = 30) -> tuple[pd.DataFrame, list[Trade], list[tuple[int, str]], datetime, datetime]:
    # 先探最後一根：抓今天與昨天的日檔，沒有就退回已知月份。
    probe_end = datetime.now(TPE)
    probe_start = probe_end - timedelta(days=3)
    tail = load_btcusdt_1h(probe_start, probe_end)
    last = tail.index[-1].to_pydatetime()
    window_end = last
    window_start = last - timedelta(days=days)
    # 4 小時 MA200 要 200 根，約 34 天。多留一點，1 小時的進出場不受影響。
    warmup_start = window_start - timedelta(days=45)
    df = load_btcusdt_1h(warmup_start, window_end)
    return _run_on_frame(df, window_start, window_end)


def run_backtest_between(
    start: datetime, end: datetime
) -> tuple[pd.DataFrame, list[Trade], list[tuple[int, str]], datetime, datetime]:
    """start、end 都是台北時間。end 當天含到 23:00 那根 1 小時 K。"""
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start/end 需要時區")
    window_end = end.replace(hour=23, minute=0, second=0, microsecond=0)
    warmup_start = start - timedelta(days=45)
    df = load_btcusdt_1h(warmup_start, window_end)
    return _run_on_frame(df, start, window_end)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="BTC 1h 多頭排列上 MA200，回測最近 N 天")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--start", default=None, help="進場窗起日，台北 YYYY-MM-DD，含當天")
    parser.add_argument("--end", default=None, help="進場窗迄日，台北 YYYY-MM-DD，含當天 23:00")
    parser.add_argument("--html", type=Path, default=None)
    args = parser.parse_args(argv)
    coverage_note = ""
    if args.start or args.end:
        if not args.start or not args.end:
            parser.error("--start 和 --end 要一起給")
        start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=TPE)
        end = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=TPE)
        df, trades, rejected, window_start, window_end = run_backtest_between(start, end)
        requested_end = end.replace(hour=23, minute=0, second=0, microsecond=0)
        if window_end < requested_end:
            coverage_note = (
                f"要求到 {requested_end:%Y-%m-%d %H:%M}。"
                f"幣安日檔 BTCUSDT-1h-{requested_end:%Y-%m-%d}.zip 還沒公布，"
                f"這次回測用到 {window_end:%Y-%m-%d %H:%M}。"
            )
            print(coverage_note)
    else:
        df, trades, rejected, window_start, window_end = run_backtest(args.days)
    stats = summarize(trades)
    print(f"窗 {window_start:%Y-%m-%d %H:%M} → {window_end:%Y-%m-%d %H:%M} 台北")
    sum_txt = "—" if stats["sum"] is None else f"{stats['sum'] * 100:+.2f}%"
    net_txt = "—" if stats["net_sum"] is None else f"{stats['net_sum'] * 100:+.2f}%"
    avg_txt = "—" if stats["avg"] is None else f"{stats['avg'] * 100:+.2f}%"
    worst_txt = "—" if stats["worst"] is None else f"{stats['worst'] * 100:+.2f}%"
    dd_txt = "—" if stats["max_dd"] is None else f"{stats['max_dd'] * 100:.2f}%"
    win_txt = "—" if stats["win_rate"] is None else f"{stats['wins']}/{stats['closed']} {stats['win_rate'] * 100:.1f}%"
    print(
        f"平倉 {stats['closed']}  未平 {stats['open']}  勝率 {win_txt}  "
        f"加總 {sum_txt}  平均 {avg_txt}  最大單筆虧損 {worst_txt}  "
        f"最大回撤 {dd_txt}  扣0.08% {net_txt}"
    )
    close, ma7, ma14, ma25, ma200 = prepare(df)
    for t in trades:
        et = df.index[t.entry_idx]
        xt = df.index[t.exit_idx] if t.exit_idx is not None else None
        pnl = "" if t.pnl_pct is None else f"{t.pnl_pct*100:+.2f}%"
        mfe, mae = excursion(df, t)
        print(
            f"{et:%Y-%m-%d %H:%M} {t.entry_price:.2f} -> "
            f"{xt:%Y-%m-%d %H:%M} {t.exit_price:.2f}  {pnl}  {t.reason}  "
            f"高{mfe*100:+.2f}% 低{mae*100:+.2f}%"
            if xt is not None and t.exit_price is not None
            else f"{et:%Y-%m-%d %H:%M} {t.entry_price:.2f} 未平  窗末 {float(df['close'].iloc[-1]):.2f} 浮動 {(float(df['close'].iloc[-1]) / t.entry_price - 1) * 100:+.2f}%"
        )
        i = t.entry_idx
        print(
            f"  進場均線 MA7 {ma7[i]:.2f}  MA14 {ma14[i]:.2f}  MA25 {ma25[i]:.2f}  MA200 {ma200[i]:.2f}"
        )
        if t.exit_idx is not None:
            j = t.exit_idx
            print(
                f"  出場均線 MA7 {ma7[j]:.2f}  MA14 {ma14[j]:.2f}  MA25 {ma25[j]:.2f}  MA200 {ma200[j]:.2f}"
            )
    if rejected:
        print("沒進的穿越：")
        for i, why in rejected:
            print(f"  {df.index[i]:%Y-%m-%d %H:%M} {df['close'].iloc[i]:.2f}  {why}")
    else:
        print("沒有「收盤站上 MA200 但條件不足」的 K")
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(
            render_html(
                df,
                trades,
                rejected,
                window_start=window_start,
                window_end=window_end,
                days=max(1, round((window_end - window_start).total_seconds() / 86400)),
                coverage_note=coverage_note,
            ),
            encoding="utf-8",
        )
        print(f"html {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
