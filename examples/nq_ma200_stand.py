#!/usr/bin/env python3
"""NQ 一分 K：破兩小時低後站上 MA200。

現行規則（無五分 MA60 斜率）：
  1. MA5>10>20>30>60，且收盤在 MA60 上
  2. 站上 MA200 連 ≥3，且距離 ≤30
  3. 破兩小時低後 1 小時內
  4. 進場前 1 小時曾連續 ≥15 根在 MA200 下
  5. 美東 9:30–10:00 不進
  6. 紅 K 長上影跳過
  7. 停損 MA200−10，停利 +100
  8. 浮盈先到 +60 後，停損提到進場價（保本）
  9. 進場在 15m MA200 上被停損後，30 分鐘內站回原進場價再進一次。只再進一次，停損同上；再進也要距 MA200 ≤30。
  10. 五分 MA5/10/20/30/60/200 全均帶寬 <28 視為糾結，主場與再進都不進。再進另看五分 MA5–30 <20。已合格卻糾結，整次取消。
  11. 十五分 MA20 明顯下彎（1 小時至少掉 20）且收盤在其下 ≤15，不進；同一破底不再往後找。

用法:
  python3 examples/nq_ma200_stand.py backtest --period 30d --pages
  python3 examples/nq_ma200_stand.py backtest --period 8d --html output/nq_ma200_stand.html
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
PAGES_HTML = REPO_ROOT / "docs" / "nq-ma200-stand" / "index.html"

TWO_HOUR_BARS = 120
RECLAIM_BARS = 60
UNDER_LOOKBACK = 60
UNDER_STREAK = 15
ABOVE_STREAK = 3
MAX_DIST_MA200 = 30.0
STOP_BELOW_MA200 = 10.0
TAKE_PROFIT = 100.0
MIN_UPPER_WICK = 8.0
MIN_5M_RIBBON = 0.0  # 主場不看短均帶寬
MIN_5M_ALL = 28.0  # 五分 MA5–200 全均帶寬低於此＝糾結，不進
MIN_5M_REENTRY_RIBBON = 20.0  # 再進：五分 MA5–30 仍擠在一起也不進（MA200 在遠處撐不開全均）
NEAR_15M_MA20 = 15.0  # 收盤在下彎 15 分 MA20 下方不超過這麼多＝太近
MIN_15M_MA20_DROP = 20.0  # 4 根 15 分（1 小時）MA20 至少掉這麼多才算下彎
HTF_SLOPE_BARS = 4
BREAKEVEN_AFTER = 60.0
REENTRY_MINUTES = 30
ALL_5M_PERIODS = (5, 10, 20, 30, 60, 200)
# TQQQ 等非 NQ 報價：點數門檻 ÷ 這個基準價，再乘槓桿，變成該價格的距離。0 表示仍用絕對點數。
NQ_POINT_BASE = 27000.0


def price_points(price: float, nq_points: float, *, point_base: float = 0.0, leverage: float = 1.0) -> float:
    """NQ 點數換成這根價格上的距離。point_base<=0 時原樣回傳點數。"""
    pts = float(nq_points)
    if point_base <= 0:
        return pts
    if not np.isfinite(price) or price <= 0 or not np.isfinite(pts):
        return float("nan")
    return float(price) * (pts / float(point_base)) * float(leverage)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def parse_period_days(period: str) -> Optional[int]:
    p = (period or "").strip().lower()
    if p.endswith("mo") and p[:-2].isdigit():
        return int(p[:-2]) * 30
    if p.endswith("d") and p[:-1].isdigit():
        return int(p[:-1])
    if p.endswith("w") and p[:-1].isdigit():
        return int(p[:-1]) * 7
    return None


def load_yfinance(symbol: str = "NQ=F", interval: str = "1m", period: str = "5d") -> pd.DataFrame:
    df = yf.download(symbol, interval=interval, period=period, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    return df.dropna()


def load_yahoo_intraday(
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
    chunk_days: int = 7,
) -> pd.DataFrame:
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    chunks: List[pd.DataFrame] = []
    cur = start
    delta = timedelta(days=chunk_days)
    while cur < end:
        nxt = min(cur + delta, end)
        part = yf.download(
            symbol,
            interval=interval,
            start=cur,
            end=nxt,
            progress=False,
            auto_adjust=True,
        )
        if part is not None and len(part):
            if isinstance(part.columns, pd.MultiIndex):
                part.columns = part.columns.get_level_values(0)
            part = part.rename(columns=str.title)
            chunks.append(part)
            print(f"[data] {cur.date()} → {nxt.date()} bars={len(part)}", file=sys.stderr)
        else:
            print(f"[data] {cur.date()} → {nxt.date()} empty", file=sys.stderr)
        cur = nxt
        time.sleep(0.4)
    if not chunks:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.concat(chunks).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.dropna()


def load_bars(symbol: str, interval: str, period: str) -> pd.DataFrame:
    days = parse_period_days(period)
    if days is not None and days > 8:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        chunk = 3 if interval == "1m" else 7
        df = load_yahoo_intraday(symbol, interval, start, end, chunk_days=chunk)
        if not df.empty:
            return df
        print(f"[data] chunked {period} empty, fallback period download", file=sys.stderr)
    return load_yfinance(symbol, interval, period)


def to_et(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC").tz_convert(ET)
    else:
        out.index = out.index.tz_convert(ET)
    return out


def sma(arr, n: int) -> np.ndarray:
    return pd.Series(arr, dtype=float).rolling(n, min_periods=n).mean().to_numpy(float)


def ema(arr, n: int) -> np.ndarray:
    return pd.Series(arr, dtype=float).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy(float)


def macd(close, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """標準 MACD(12,26,9)：線、訊號、柱。"""
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def rolling_min_prev(arr, n: int) -> np.ndarray:
    return pd.Series(arr, dtype=float).shift(1).rolling(n, min_periods=n).min().to_numpy(float)


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


@dataclass
class Signal:
    break_idx: int
    entry_idx: int
    entry_price: float
    stop_price: float
    target_price: float
    break_low: float
    two_hr_low: float
    ma5: float
    ma10: float
    ma20: float
    ma30: float
    ma60: float
    ma200: float
    dist_ma200: float
    under_streak: int
    m5_ribbon: float = 0.0
    m5_all: float = 0.0
    m1_ribbon: float = 0.0
    ma200_15m: float = float("nan")
    dist_15m_ma200: float = float("nan")
    entry_kind: str = "primary"  # primary | reentry
    parent_entry_idx: Optional[int] = None
    parent_exit_idx: Optional[int] = None
    parent_entry_price: float = float("nan")
    parent_exit_price: float = float("nan")
    parent_stop_price: float = float("nan")


@dataclass
class TradeResult:
    signal: Signal
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    pnl_points: float
    exit_reason: str


def summarize_trades(trades: Sequence[TradeResult]) -> dict:
    pnls = [float(t.pnl_points) for t in trades]
    n = len(pnls)
    wins = sum(1 for p in pnls if p > 0)
    return {
        "count": n,
        "wins": wins,
        "win_rate": 100.0 * wins / n if n else 0.0,
        "total_points": float(sum(pnls)),
        "avg": float(sum(pnls) / n) if n else 0.0,
    }


def in_open_skip(ts) -> bool:
    """美東 9:30–10:00 不進（含 9:30，不含 10:00）。"""
    t = ts
    if getattr(t, "tzinfo", None) is None:
        t = t.replace(tzinfo=ET)
    else:
        t = t.astimezone(ET)
    minutes = t.hour * 60 + t.minute
    return 9 * 60 + 30 <= minutes < 10 * 60


def is_red_long_upper(o: float, h: float, l: float, c: float, min_wick: float = MIN_UPPER_WICK) -> bool:
    if c >= o:
        return False
    body = o - c
    upper = h - o
    return upper >= body and upper >= min_wick


def max_under_streak(close: np.ndarray, ma200: np.ndarray, end_idx: int, lookback: int) -> int:
    start = max(0, end_idx - lookback)
    run = 0
    best = 0
    for k in range(start, end_idx):
        if not np.isnan(ma200[k]) and close[k] < ma200[k]:
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    return best


def close_location(high: float, low: float, close: float) -> float:
    """收盤在這根振幅裡的位置。0＝最低，1＝最高。振幅為 0 時當作中間。"""
    span = float(high) - float(low)
    if span <= 0:
        return 0.5
    return (float(close) - float(low)) / span


def above_ma200_streak(close: np.ndarray, ma200: np.ndarray, j: int, need: int) -> bool:
    if j < need - 1:
        return False
    for k in range(j - need + 1, j + 1):
        if np.isnan(ma200[k]) or close[k] <= ma200[k]:
            return False
    return True


def detect_signals(
    df: pd.DataFrame,
    *,
    two_hour_bars: int = TWO_HOUR_BARS,
    reclaim_bars: int = RECLAIM_BARS,
    under_lookback: int = UNDER_LOOKBACK,
    under_streak: int = UNDER_STREAK,
    above_streak: int = ABOVE_STREAK,
    max_dist_ma200: float = MAX_DIST_MA200,
    stop_below_ma200: float = STOP_BELOW_MA200,
    take_profit: float = TAKE_PROFIT,
    min_upper_wick: float = MIN_UPPER_WICK,
    min_5m_ribbon: float = MIN_5M_RIBBON,
    min_5m_all: float = MIN_5M_ALL,
    near_15m_ma20: float = NEAR_15M_MA20,
    min_15m_ma20_drop: float = MIN_15M_MA20_DROP,
    df_15m: Optional[pd.DataFrame] = None,
    funnel: Optional[Dict[str, int]] = None,
    point_base: float = 0.0,
    leverage: float = 1.0,
    max_close_pos: float = 0.0,
) -> List[Signal]:
    close = df["Close"].to_numpy(float)
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    opn = df["Open"].to_numpy(float)
    ma5 = sma(close, 5)
    ma10 = sma(close, 10)
    ma20 = sma(close, 20)
    ma30 = sma(close, 30)
    ma60 = sma(close, 60)
    ma200 = sma(close, 200)
    two_hr_low = rolling_min_prev(low, two_hour_bars)
    m5_ribbon = overlay_5m_ribbon(df)
    m5_all = overlay_5m_all_spread(df)
    ma200_15m = overlay_15m_ma200(df, df_15m)
    ma20_15m = overlay_15m_sma(df, 20, df_15m)
    ma20_15m_slope = overlay_15m_sma_delta(df, 20, HTF_SLOPE_BARS, df_15m)

    fun = funnel if funnel is not None else {}

    def bump(key: str) -> None:
        fun[key] = fun.get(key, 0) + 1

    signals: List[Signal] = []
    n = len(close)
    warmup = max(200, two_hour_bars)
    i = warmup
    while i < n - 1:
        if np.isnan(two_hr_low[i]) or np.isnan(ma200[i]):
            i += 1
            continue
        support = float(two_hr_low[i])
        if low[i] >= support:
            i += 1
            continue

        bump("break")
        break_idx = i
        break_low = float(low[i])
        entered = False
        end_j = min(break_idx + reclaim_bars, n - 1)
        for j in range(break_idx + 1, end_j + 1):
            if np.isnan(ma5[j]) or np.isnan(ma60[j]) or np.isnan(ma200[j]):
                continue
            if not (ma5[j] > ma10[j] > ma20[j] > ma30[j] > ma60[j]):
                bump("skip_stack")
                continue
            if close[j] <= ma60[j]:
                bump("skip_ma60")
                continue
            if not above_ma200_streak(close, ma200, j, above_streak):
                bump("skip_above3")
                continue
            px = float(close[j])
            dist = px - float(ma200[j])
            max_dist = price_points(px, max_dist_ma200, point_base=point_base, leverage=leverage)
            if dist <= 0 or dist > max_dist:
                bump("skip_dist")
                continue
            streak = max_under_streak(close, ma200, j, under_lookback)
            if streak < under_streak:
                bump("skip_under")
                continue
            if in_open_skip(df.index[j]):
                bump("skip_open")
                continue
            wick_min = price_points(px, min_upper_wick, point_base=point_base, leverage=leverage)
            if is_red_long_upper(float(opn[j]), float(high[j]), float(low[j]), px, wick_min):
                bump("skip_wick")
                continue
            if max_close_pos > 0 and close_location(float(high[j]), float(low[j]), px) > max_close_pos:
                bump("skip_close_pos")
                continue
            ribbon = float(m5_ribbon[j])
            all_spread = float(m5_all[j])
            ribbon_1m = float(ma5[j] - ma60[j])
            m15_200 = float(ma200_15m[j])
            dist_15 = float("nan") if np.isnan(m15_200) else px - m15_200
            ribbon_min = price_points(px, min_5m_ribbon, point_base=point_base, leverage=leverage)
            all_min = price_points(px, min_5m_all, point_base=point_base, leverage=leverage)
            if min_5m_ribbon > 0 and (np.isnan(ribbon) or ribbon < ribbon_min):
                bump("skip_5m_ribbon")
                continue
            if min_5m_all > 0 and not np.isnan(all_spread) and all_spread < all_min:
                bump("skip_5m_tangle")
                continue
            near_lim = price_points(px, near_15m_ma20, point_base=point_base, leverage=leverage)
            drop_lim = price_points(px, min_15m_ma20_drop, point_base=point_base, leverage=leverage)
            if near_falling_15m_ma20(
                px,
                float(ma20_15m[j]),
                float(ma20_15m_slope[j]),
                near=near_lim,
                min_drop=drop_lim,
            ):
                bump("skip_15m_down")
                break
            entry = px
            stop_pad = price_points(px, stop_below_ma200, point_base=point_base, leverage=leverage)
            target_pad = price_points(px, take_profit, point_base=point_base, leverage=leverage)
            stop = float(ma200[j]) - stop_pad
            if entry <= stop:
                bump("skip_bad_stop")
                continue
            bump("taken")
            signals.append(
                Signal(
                    break_idx=break_idx,
                    entry_idx=j,
                    entry_price=entry,
                    stop_price=stop,
                    target_price=entry + target_pad,
                    break_low=break_low,
                    two_hr_low=support,
                    ma5=float(ma5[j]),
                    ma10=float(ma10[j]),
                    ma20=float(ma20[j]),
                    ma30=float(ma30[j]),
                    ma60=float(ma60[j]),
                    ma200=float(ma200[j]),
                    dist_ma200=dist,
                    under_streak=streak,
                    m5_ribbon=0.0 if (np.isnan(ribbon) or np.isinf(ribbon)) else ribbon,
                    m5_all=all_spread if np.isfinite(all_spread) else float("nan"),
                    m1_ribbon=0.0 if np.isnan(ribbon_1m) else ribbon_1m,
                    ma200_15m=m15_200,
                    dist_15m_ma200=dist_15,
                    entry_kind="primary",
                )
            )
            entered = True
            i = j + 1
            break
        if not entered:
            i = break_idx + 1
    return signals


def above_15m_ma200(dist_15m: float) -> bool:
    return bool(np.isfinite(dist_15m) and dist_15m > 0)


def make_reclaim_reentry(
    df: pd.DataFrame,
    parent: Signal,
    exit_idx: int,
    *,
    ma5: np.ndarray,
    ma10: np.ndarray,
    ma20: np.ndarray,
    ma30: np.ndarray,
    ma60: np.ndarray,
    ma200: np.ndarray,
    m5_ribbon: np.ndarray,
    ma200_15m: np.ndarray,
    m5_all: Optional[np.ndarray] = None,
    ma20_15m: Optional[np.ndarray] = None,
    ma20_15m_slope: Optional[np.ndarray] = None,
    min_5m_all: float = MIN_5M_ALL,
    min_5m_reentry_ribbon: float = MIN_5M_REENTRY_RIBBON,
    near_15m_ma20: float = NEAR_15M_MA20,
    min_15m_ma20_drop: float = MIN_15M_MA20_DROP,
    max_dist_ma200: float = MAX_DIST_MA200,
    stop_below_ma200: float = STOP_BELOW_MA200,
    take_profit: float = TAKE_PROFIT,
    window_minutes: int = REENTRY_MINUTES,
    parent_exit_price: float = float("nan"),
    point_base: float = 0.0,
    leverage: float = 1.0,
    max_close_pos: float = 0.0,
) -> Optional[Signal]:
    """停損後 window_minutes 內，收盤站回原進場價則再進一次。

    再進仍須是站上 MA200（距 ≤30）。距離不夠就繼續等；
    已合格卻五分全均或短均帶糾結，整次取消。
    """
    close = df["Close"].to_numpy(float)
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    n = len(close)
    reclaim = float(parent.entry_price)
    deadline = df.index[exit_idx] + pd.Timedelta(minutes=int(window_minutes))
    for j in range(exit_idx + 1, n - 1):
        ts = df.index[j]
        if ts > deadline:
            break
        if in_open_skip(ts):
            continue
        if float(close[j]) + 1e-9 < reclaim:
            continue
        if np.isnan(ma200[j]) or np.isnan(ma5[j]) or np.isnan(ma60[j]):
            continue
        if float(close[j]) <= float(ma60[j]):
            continue
        if max_close_pos > 0 and close_location(float(high[j]), float(low[j]), float(close[j])) > max_close_pos:
            continue
        entry = float(close[j])
        dist = entry - float(ma200[j])
        max_dist = price_points(entry, max_dist_ma200, point_base=point_base, leverage=leverage)
        if dist <= 0 or dist > max_dist:
            continue
        stop_pad = price_points(entry, stop_below_ma200, point_base=point_base, leverage=leverage)
        target_pad = price_points(entry, take_profit, point_base=point_base, leverage=leverage)
        stop = float(ma200[j]) - stop_pad
        if entry <= stop:
            continue
        ribbon = float(m5_ribbon[j])
        all_spread = float(m5_all[j]) if m5_all is not None else float("nan")
        all_min = price_points(entry, min_5m_all, point_base=point_base, leverage=leverage)
        ribbon_min = price_points(entry, min_5m_reentry_ribbon, point_base=point_base, leverage=leverage)
        if min_5m_all > 0 and not np.isnan(all_spread) and all_spread < all_min:
            return None
        if (
            min_5m_reentry_ribbon > 0
            and not np.isnan(ribbon)
            and ribbon < ribbon_min
        ):
            return None
        m20_15 = float(ma20_15m[j]) if ma20_15m is not None else float("nan")
        m20_15_slope = float(ma20_15m_slope[j]) if ma20_15m_slope is not None else float("nan")
        near_lim = price_points(entry, near_15m_ma20, point_base=point_base, leverage=leverage)
        drop_lim = price_points(entry, min_15m_ma20_drop, point_base=point_base, leverage=leverage)
        if near_falling_15m_ma20(
            entry,
            m20_15,
            m20_15_slope,
            near=near_lim,
            min_drop=drop_lim,
        ):
            return None
        ribbon_1m = float(ma5[j] - ma60[j])
        m15_200 = float(ma200_15m[j])
        dist_15 = float("nan") if np.isnan(m15_200) else entry - m15_200
        return Signal(
            break_idx=parent.break_idx,
            entry_idx=j,
            entry_price=entry,
            stop_price=stop,
            target_price=entry + target_pad,
            break_low=parent.break_low,
            two_hr_low=parent.two_hr_low,
            ma5=float(ma5[j]),
            ma10=float(ma10[j]),
            ma20=float(ma20[j]),
            ma30=float(ma30[j]),
            ma60=float(ma60[j]),
            ma200=float(ma200[j]),
            dist_ma200=dist,
            under_streak=parent.under_streak,
            m5_ribbon=0.0 if (np.isnan(ribbon) or np.isinf(ribbon)) else ribbon,
            m5_all=all_spread if np.isfinite(all_spread) else float("nan"),
            m1_ribbon=0.0 if np.isnan(ribbon_1m) else ribbon_1m,
            ma200_15m=m15_200,
            dist_15m_ma200=dist_15,
            entry_kind="reentry",
            parent_entry_idx=parent.entry_idx,
            parent_exit_idx=exit_idx,
            parent_entry_price=float(parent.entry_price),
            parent_exit_price=float(parent_exit_price),
            parent_stop_price=float(parent.stop_price),
        )
    return None


def _simulate_one(
    df: pd.DataFrame,
    sig: Signal,
    *,
    high: np.ndarray,
    low: np.ndarray,
    opn: np.ndarray,
    close: np.ndarray,
    breakeven_after: float,
    point_base: float = 0.0,
    leverage: float = 1.0,
) -> Optional[TradeResult]:
    n = len(close)
    if sig.entry_idx >= n - 1:
        return None
    hard_stop = sig.stop_price
    stop = hard_stop
    target = sig.target_price
    entry = sig.entry_price
    armed = False
    exit_idx = n - 1
    exit_price = float(close[-1])
    exit_reason = "eod"
    for k in range(sig.entry_idx + 1, n):
        o, h, l = float(opn[k]), float(high[k]), float(low[k])
        if o <= stop:
            exit_idx, exit_price, exit_reason = k, o, ("trail" if armed and stop > hard_stop + 1e-9 else "stop")
            break
        if o >= target:
            exit_idx, exit_price, exit_reason = k, o, "target"
            break
        be_dist = price_points(entry, breakeven_after, point_base=point_base, leverage=leverage)
        if (not armed) and be_dist > 0 and h >= entry + be_dist:
            armed = True
            stop = max(stop, entry)
        hit_hard = l <= hard_stop
        hit_trail = armed and l <= stop
        hit_tp = h >= target
        if hit_hard and hit_tp:
            exit_idx, exit_price, exit_reason = k, hard_stop, "stop"
            break
        if hit_hard:
            exit_idx, exit_price, exit_reason = k, hard_stop, "stop"
            break
        if hit_tp:
            exit_idx, exit_price, exit_reason = k, target, "target"
            break
        if hit_trail:
            exit_idx, exit_price, exit_reason = k, stop, "trail"
            break
    return TradeResult(
        signal=sig,
        entry_idx=sig.entry_idx,
        exit_idx=exit_idx,
        entry_price=sig.entry_price,
        exit_price=exit_price,
        stop_price=stop,
        target_price=target,
        pnl_points=float(exit_price - sig.entry_price),
        exit_reason=exit_reason,
    )


def simulate(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    *,
    breakeven_after: float = BREAKEVEN_AFTER,
    allow_reentry: bool = True,
    stop_below_ma200: float = STOP_BELOW_MA200,
    take_profit: float = TAKE_PROFIT,
    reentry_minutes: int = REENTRY_MINUTES,
    min_5m_all: float = MIN_5M_ALL,
    min_5m_reentry_ribbon: float = MIN_5M_REENTRY_RIBBON,
    near_15m_ma20: float = NEAR_15M_MA20,
    min_15m_ma20_drop: float = MIN_15M_MA20_DROP,
    df_15m: Optional[pd.DataFrame] = None,
    funnel: Optional[Dict[str, int]] = None,
    max_dist_ma200: float = MAX_DIST_MA200,
    point_base: float = 0.0,
    leverage: float = 1.0,
    max_close_pos: float = 0.0,
) -> List[TradeResult]:
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    opn = df["Open"].to_numpy(float)
    close = df["Close"].to_numpy(float)
    ma5 = sma(close, 5)
    ma10 = sma(close, 10)
    ma20 = sma(close, 20)
    ma30 = sma(close, 30)
    ma60 = sma(close, 60)
    ma200 = sma(close, 200)
    m5_ribbon = overlay_5m_ribbon(df)
    m5_all = overlay_5m_all_spread(df)
    ma200_15m = overlay_15m_ma200(df, df_15m)
    ma20_15m = overlay_15m_sma(df, 20, df_15m)
    ma20_15m_slope = overlay_15m_sma_delta(df, 20, HTF_SLOPE_BARS, df_15m)
    pending = list(signals)
    results: List[TradeResult] = []
    busy_until = -1
    i = 0
    while i < len(pending):
        sig = pending[i]
        i += 1
        if sig.entry_idx <= busy_until:
            continue
        trade = _simulate_one(
            df,
            sig,
            high=high,
            low=low,
            opn=opn,
            close=close,
            breakeven_after=breakeven_after,
            point_base=point_base,
            leverage=leverage,
        )
        if trade is None:
            continue
        results.append(trade)
        busy_until = trade.exit_idx
        if (
            allow_reentry
            and trade.exit_reason == "stop"
            and getattr(sig, "entry_kind", "primary") != "reentry"
            and above_15m_ma200(sig.dist_15m_ma200)
        ):
            retry = make_reclaim_reentry(
                df,
                sig,
                trade.exit_idx,
                ma5=ma5,
                ma10=ma10,
                ma20=ma20,
                ma30=ma30,
                ma60=ma60,
                ma200=ma200,
                m5_ribbon=m5_ribbon,
                ma200_15m=ma200_15m,
                m5_all=m5_all,
                ma20_15m=ma20_15m,
                ma20_15m_slope=ma20_15m_slope,
                min_5m_all=min_5m_all,
                min_5m_reentry_ribbon=min_5m_reentry_ribbon,
                near_15m_ma20=near_15m_ma20,
                min_15m_ma20_drop=min_15m_ma20_drop,
                stop_below_ma200=stop_below_ma200,
                take_profit=take_profit,
                max_dist_ma200=max_dist_ma200,
                window_minutes=reentry_minutes,
                parent_exit_price=trade.exit_price,
                point_base=point_base,
                leverage=leverage,
                max_close_pos=max_close_pos,
            )
            if retry is not None:
                if funnel is not None:
                    funnel["reentry"] = funnel.get("reentry", 0) + 1
                pending.insert(i, retry)
    return results


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


MA_COLORS = {
    5: "#ffa726",
    10: "#ffeb3b",
    20: "#66bb6a",
    30: "#26a69a",
    60: "#42a5f5",
    200: "#ab47bc",
}


def _equity_svg(pnls: List[float], width: int = 720, height: int = 180) -> str:
    if not pnls:
        return "<p class='muted'>no trades</p>"
    eq = np.cumsum(pnls)
    xs = np.linspace(0, width, len(eq) + 1)
    ys_src = np.concatenate([[0.0], eq])
    ymin, ymax = float(ys_src.min()), float(ys_src.max())
    pad = max(1.0, (ymax - ymin) * 0.12)
    ymin -= pad
    ymax += pad
    span = ymax - ymin or 1.0

    def yv(v: float) -> float:
        return height - (v - ymin) / span * height

    pts = " ".join(f"{xs[i]:.1f},{yv(ys_src[i]):.1f}" for i in range(len(ys_src)))
    zero = yv(0.0)
    color = "#16a34a" if eq[-1] >= 0 else "#dc2626"
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#0f172a;border-radius:8px">'
        f'<line x1="0" y1="{zero:.1f}" x2="{width}" y2="{zero:.1f}" stroke="#334155" stroke-dasharray="4 4"/>'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>'
        f"</svg>"
    )


def ribbon_spread(*values: float) -> float:
    """均線帶寬：max − min。缺值回 nan。"""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.any(np.isnan(arr)):
        return float("nan")
    return float(arr.max() - arr.min())


def ribbon_tangled(*values: float, min_spread: float) -> bool:
    spread = ribbon_spread(*values)
    return bool(np.isnan(spread) or spread < min_spread)


def align_htf(df_1m: pd.DataFrame, series_htf: pd.Series) -> np.ndarray:
    """把已收盤的高週期序列對齊到 1m（不偷看未收的那根）。"""
    idx = series_htf.index
    vals = series_htf.to_numpy(float)
    out = np.full(len(df_1m), np.nan, dtype=float)
    j = 0
    for i, ts in enumerate(df_1m.index):
        while j + 1 < len(idx) and idx[j + 1] <= ts:
            j += 1
        if j < len(idx) and idx[j] <= ts:
            out[i] = vals[j]
    return out


def load_15m_history(symbol: str, period: str = "60d") -> pd.DataFrame:
    """Yahoo 15m 可回約 60 天，用來算真正的 15 分 MA200。"""
    raw = load_bars(symbol, "15m", period)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    return to_et(raw)


def merge_15m_for_chart(df_1m: pd.DataFrame, df_15m: Optional[pd.DataFrame]) -> pd.DataFrame:
    """圖用 1m 重採樣的 15m，前面接上較長的 15m 歷史，讓 MA200 畫得出來。"""
    local = resample_15m(df_1m)
    if df_15m is None or df_15m.empty:
        return local
    extra = df_15m
    if not local.empty:
        extra = df_15m[df_15m.index < local.index[0]]
    if extra.empty:
        return local
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in extra.columns and c in local.columns]
    if not cols:
        cols = [c for c in ("Open", "High", "Low", "Close") if c in extra.columns or c in local.columns]
    return pd.concat([extra[cols], local[cols]]).sort_index()


def overlay_15m_sma(
    df_1m: pd.DataFrame,
    period: int,
    df_15m: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """已收盤十五分 SMA，對齊到 1m（不偷看未收的那根）。"""
    src = df_15m if df_15m is not None and not df_15m.empty else resample_15m(df_1m)
    ma = src["Close"].astype(float).rolling(int(period), min_periods=int(period)).mean()
    return align_htf(df_1m, ma)


def overlay_15m_sma_delta(
    df_1m: pd.DataFrame,
    period: int,
    lookback: int = HTF_SLOPE_BARS,
    df_15m: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """已收盤十五分 SMA 相對 lookback 根前的差值（負＝下彎）。"""
    src = df_15m if df_15m is not None and not df_15m.empty else resample_15m(df_1m)
    ma = src["Close"].astype(float).rolling(int(period), min_periods=int(period)).mean()
    return align_htf(df_1m, ma - ma.shift(int(lookback)))


def overlay_15m_ma200(
    df_1m: pd.DataFrame,
    df_15m: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """已收盤十五分 MA200，對齊到 1m（不偷看未收的那根）。"""
    return overlay_15m_sma(df_1m, 200, df_15m)


def near_falling_15m_ma20(
    close: float,
    ma20: float,
    slope: float,
    *,
    near: float = NEAR_15M_MA20,
    min_drop: float = MIN_15M_MA20_DROP,
) -> bool:
    """收盤貼在明顯下彎的 15 分 MA20 下方。缺資料不當下彎。"""
    if near <= 0 or min_drop <= 0:
        return False
    if not (np.isfinite(close) and np.isfinite(ma20) and np.isfinite(slope)):
        return False
    if slope > -min_drop:
        return False
    overhead = ma20 - close
    return 0.0 < overhead <= near


def overlay_5m_spread(df_1m: pd.DataFrame, periods: Sequence[int]) -> np.ndarray:
    """已收盤五分均線帶寬（max−min），對齊到 1m。缺任何一條則 nan。"""
    df5 = resample_5m(df_1m)
    close5 = df5["Close"].astype(float)
    mas = [align_htf(df_1m, close5.rolling(int(n), min_periods=int(n)).mean()) for n in periods]
    stacked = np.vstack(mas)
    with np.errstate(invalid="ignore"):
        spread = stacked.max(axis=0) - stacked.min(axis=0)
    spread[np.isnan(stacked).any(axis=0)] = np.nan
    return spread


def overlay_5m_ribbon(df_1m: pd.DataFrame) -> np.ndarray:
    """已收盤五分 MA5/10/20/30 帶寬。不把 MA60 算進去：短均只差 13 時 MA60 會把帶寬撐到 40。"""
    return overlay_5m_spread(df_1m, (5, 10, 20, 30))


def overlay_5m_all_spread(df_1m: pd.DataFrame) -> np.ndarray:
    """已收盤五分 MA5/10/20/30/60/200 全均帶寬。六條擠在一起＝糾結。"""
    return overlay_5m_spread(df_1m, ALL_5M_PERIODS)


def resample_htf(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """1m → N 分 OHLC（右標、右閉，不偷看未收的那根）。"""
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    out = df.resample(f"{int(minutes)}min", label="right", closed="right").agg(agg)
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def resample_5m(df: pd.DataFrame) -> pd.DataFrame:
    return resample_htf(df, 5)


def resample_15m(df: pd.DataFrame) -> pd.DataFrame:
    return resample_htf(df, 15)


def resample_1h(df: pd.DataFrame) -> pd.DataFrame:
    return resample_htf(df, 60)


def bar_index_at(df: pd.DataFrame, ts) -> Optional[int]:
    if df.empty:
        return None
    pos = int(df.index.searchsorted(ts, side="left"))
    if pos >= len(df):
        return len(df) - 1
    return pos


def _trade_window(df: pd.DataFrame, trade: TradeResult) -> tuple[int, int]:
    start = max(0, trade.signal.break_idx - 40)
    end = min(len(df) - 1, trade.exit_idx + 20)
    return start, end


def _rel_idx(abs_idx: Optional[int], start: int) -> Optional[int]:
    if abs_idx is None:
        return None
    return int(abs_idx) - start


def _shift_idx(
    df_1m: pd.DataFrame,
    df_htf: pd.DataFrame,
    abs_idx: Optional[int],
    start: int,
) -> Optional[int]:
    if abs_idx is None or abs_idx < 0 or abs_idx >= len(df_1m):
        return None
    found = bar_index_at(df_htf, df_1m.index[abs_idx])
    return None if found is None else found - start


def _chart_marks(
    trade: TradeResult,
    start: int,
    *,
    include_15m: bool,
    show_dist: bool = True,
    break_x: Optional[int] = None,
    entry_x: Optional[int] = None,
    exit_x: Optional[int] = None,
    parent_entry_x: Optional[int] = None,
    parent_exit_x: Optional[int] = None,
) -> dict:
    sig = trade.signal
    return {
        "break": trade.signal.break_idx - start if break_x is None else break_x,
        "entry": trade.entry_idx - start if entry_x is None else entry_x,
        "exit": trade.exit_idx - start if exit_x is None else exit_x,
        "parent_entry": (
            _rel_idx(getattr(sig, "parent_entry_idx", None), start) if parent_entry_x is None else parent_entry_x
        ),
        "parent_exit": (
            _rel_idx(getattr(sig, "parent_exit_idx", None), start) if parent_exit_x is None else parent_exit_x
        ),
        "parent_entry_price": getattr(sig, "parent_entry_price", float("nan")),
        "parent_exit_price": getattr(sig, "parent_exit_price", float("nan")),
        "ma200_15m": sig.ma200_15m if include_15m else None,
        "dist_15m": sig.dist_15m_ma200 if show_dist else None,
    }


def _setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in (
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=fp).get_name(), "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            break
    return plt


def _style_panel(ax) -> None:
    ax.set_facecolor("#101814")
    ax.tick_params(colors="#8aa193", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")


def _event_vlines(ax, marks: dict, n: int) -> None:
    ex = marks.get("entry")
    xx = marks.get("exit")
    if ex is not None and 0 <= ex < n:
        ax.axvline(ex, color="#3dba7a", ls="--", lw=0.8, alpha=0.7)
    if xx is not None and 0 <= xx < n:
        ax.axvline(xx, color="#f0c14b", ls=":", lw=0.8, alpha=0.7)


def _paint_ohlc(
    ax,
    window: pd.DataFrame,
    close_full: pd.Series,
    start: int,
    end: int,
    trade: TradeResult,
    marks: dict,
    title: str,
    *,
    show_xticks: bool = True,
) -> None:
    from matplotlib.patches import Rectangle

    xs = range(len(window))
    o, h, l, c = window["Open"], window["High"], window["Low"], window["Close"]
    _style_panel(ax)

    for k in range(len(window)):
        up = float(c.iloc[k]) >= float(o.iloc[k])
        col = "#3dba7a" if up else "#e35d5d"
        ax.vlines(xs[k], float(l.iloc[k]), float(h.iloc[k]), color=col, lw=0.65)
        y0, y1 = min(float(o.iloc[k]), float(c.iloc[k])), max(float(o.iloc[k]), float(c.iloc[k]))
        if y1 == y0:
            y1 = y0 + max(float(h.iloc[k]) - float(l.iloc[k]), 1e-12) * 0.02
        ax.add_patch(Rectangle((xs[k] - 0.35, y0), 0.7, y1 - y0, facecolor=col, edgecolor=col, lw=0.25))

    for n, col in MA_COLORS.items():
        ma = close_full.rolling(n, min_periods=n).mean().iloc[start : end + 1]
        ax.plot(list(xs), ma, color=col, lw=1.35 if n <= 20 else 1.05, label=f"MA{n}")

    hard_stop = float(trade.signal.stop_price)
    ax.axhline(hard_stop, color="#e35d5d", ls=":", lw=1.0, alpha=0.9)
    ax.annotate(
        "停損",
        (len(window) - 1, hard_stop),
        textcoords="offset points",
        xytext=(-2, 5),
        ha="right",
        color="#ff8a80",
        fontsize=8,
    )
    if abs(float(trade.stop_price) - hard_stop) > 1e-6:
        ax.axhline(float(trade.stop_price), color="#79c0ff", ls=":", lw=1.0, alpha=0.85)
        ax.annotate(
            "保本",
            (len(window) - 1, float(trade.stop_price)),
            textcoords="offset points",
            xytext=(-2, 5),
            ha="right",
            color="#79c0ff",
            fontsize=8,
        )
    ax.axhline(trade.target_price, color="#3dba7a", ls=":", lw=1.0, alpha=0.8)
    ax.axhline(trade.signal.two_hr_low, color="#8aa193", ls="--", lw=0.85, alpha=0.55)

    bx = marks.get("break")
    ex = marks.get("entry")
    xx = marks.get("exit")
    px_in = marks.get("parent_entry")
    px_out = marks.get("parent_exit")
    if bx is not None and 0 <= bx < len(window):
        ax.scatter([bx], [trade.signal.break_low], s=38, color="#f472b6", zorder=5)
        ax.annotate(
            "破底",
            (bx, trade.signal.break_low),
            textcoords="offset points",
            xytext=(0, -12),
            ha="center",
            color="#f9a8d4",
            fontsize=8,
        )
    ma200_15 = marks.get("ma200_15m")
    dist_15 = marks.get("dist_15m")
    extra_levels = [hard_stop, float(trade.target_price)]
    if ma200_15 is not None and not (isinstance(ma200_15, float) and np.isnan(ma200_15)):
        ax.axhline(float(ma200_15), color="#ce93d8", ls="-.", lw=1.35, alpha=0.95)
        extra_levels.append(float(ma200_15))
    parent_in_px = marks.get("parent_entry_price")
    parent_out_px = marks.get("parent_exit_price")
    if parent_in_px is not None and not (isinstance(parent_in_px, float) and np.isnan(parent_in_px)):
        extra_levels.append(float(parent_in_px))
    if parent_out_px is not None and not (isinstance(parent_out_px, float) and np.isnan(parent_out_px)):
        extra_levels.append(float(parent_out_px))
    ymin, ymax = ax.get_ylim()
    pad = max((ymax - ymin) * 0.08, 8.0)
    ax.set_ylim(min(ymin, *extra_levels) - pad, max(ymax, *extra_levels) + pad)

    if px_in is not None and 0 <= px_in < len(window) and parent_in_px is not None:
        ax.scatter([px_in], [float(parent_in_px)], s=36, color="#80cbc4", marker="^", zorder=5)
        ax.annotate(
            "原進",
            (px_in, float(parent_in_px)),
            textcoords="offset points",
            xytext=(0, -13),
            ha="center",
            color="#80cbc4",
            fontsize=8,
        )
    if px_out is not None and 0 <= px_out < len(window) and parent_out_px is not None:
        ax.scatter([px_out], [float(parent_out_px)], s=40, color="#ff8a80", marker="x", zorder=6)
        ax.annotate(
            "原停",
            (px_out, float(parent_out_px)),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            color="#ff8a80",
            fontsize=8,
        )

    is_retry = getattr(trade.signal, "entry_kind", "primary") == "reentry"
    if ex is not None and 0 <= ex < len(window):
        ax.axvline(ex, color="#3dba7a", ls="--", lw=0.9)
        ax.scatter([ex], [trade.entry_price], s=42, color="#00e676", marker="^", zorder=6)
        ax.annotate(
            "再進" if is_retry else "進場",
            (ex, trade.entry_price),
            textcoords="offset points",
            xytext=(-10, -14),
            ha="right",
            color="#69f0ae",
            fontsize=9,
        )
        if dist_15 is not None and not (isinstance(dist_15, float) and np.isnan(dist_15)):
            ax.annotate(
                f"距15mMA200 {_fmt_signed(float(dist_15))}",
                (ex, trade.entry_price),
                textcoords="offset points",
                xytext=(8, 14),
                ha="left",
                color="#e1bee7",
                fontsize=9,
            )
    if xx is not None and 0 <= xx < len(window):
        ax.axvline(xx, color="#f0c14b", ls=":", lw=0.9)
        ax.scatter(
            [xx],
            [trade.exit_price],
            s=40,
            color="#00c805" if trade.pnl_points > 0 else "#ff5252",
            marker="x",
            zorder=6,
        )
        exit_label = {"stop": "停損", "trail": "保本", "target": "停利"}.get(trade.exit_reason)
        if exit_label:
            ax.annotate(
                exit_label,
                (xx, trade.exit_price),
                textcoords="offset points",
                xytext=(8, -12 if trade.pnl_points > 0 else 10),
                ha="left",
                color="#00c805" if trade.pnl_points > 0 else "#ff8a80",
                fontsize=9,
            )
    ax.set_title(title, color="#e8f0ea", fontsize=11)
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=6)
    if show_xticks:
        step = max(1, len(window) // 6)
        ticks = list(range(0, len(window), step))
        ax.set_xticks(ticks)
        ax.set_xticklabels([window.index[i].strftime("%m-%d %H:%M") for i in ticks], color="#8aa193")
    else:
        ax.tick_params(labelbottom=False)


def _paint_volume(ax, window: pd.DataFrame, marks: dict) -> None:
    from matplotlib.patches import Rectangle

    _style_panel(ax)
    n = len(window)
    xs = range(n)
    _event_vlines(ax, marks, n)
    if "Volume" not in window.columns:
        ax.text(0.5, 0.5, "無成交量", transform=ax.transAxes, ha="center", va="center", color="#8aa193", fontsize=9)
        ax.set_ylabel("量", color="#8aa193", fontsize=8)
        ax.tick_params(labelbottom=False)
        return
    vol = window["Volume"].astype(float)
    o, c = window["Open"], window["Close"]
    for k in range(n):
        up = float(c.iloc[k]) >= float(o.iloc[k])
        col = "#3dba7a" if up else "#e35d5d"
        v = float(vol.iloc[k])
        if v <= 0 or np.isnan(v):
            continue
        ax.add_patch(Rectangle((xs[k] - 0.35, 0.0), 0.7, v, facecolor=col, edgecolor=col, lw=0.2, alpha=0.85))
    vmax = float(np.nanmax(vol.to_numpy(float))) if len(vol) else 0.0
    if vmax > 0:
        ax.set_ylim(0.0, vmax * 1.15)
        vma = vol.rolling(20, min_periods=1).mean()
        ax.plot(list(xs), vma, color="#f0c14b", lw=0.9, alpha=0.85)
    ax.set_ylabel("量", color="#8aa193", fontsize=8)
    ax.tick_params(labelbottom=False)


def _paint_macd(ax, close_full: pd.Series, start: int, end: int, window: pd.DataFrame, marks: dict) -> None:
    _style_panel(ax)
    n = len(window)
    xs = list(range(n))
    _event_vlines(ax, marks, n)
    line, sig, hist = macd(close_full.to_numpy(float))
    line_w = line[start : end + 1]
    sig_w = sig[start : end + 1]
    hist_w = hist[start : end + 1]
    for k, hv in enumerate(hist_w):
        if np.isnan(hv):
            continue
        col = "#3dba7a" if hv >= 0 else "#e35d5d"
        ax.vlines(k, 0.0, float(hv), color=col, lw=1.4, alpha=0.85)
    ax.plot(xs, line_w, color="#79c0ff", lw=1.15, label="MACD")
    ax.plot(xs, sig_w, color="#ff8a65", lw=1.05, label="訊號")
    ax.axhline(0.0, color="#2a3a33", lw=0.8)
    ax.set_ylabel("MACD", color="#8aa193", fontsize=8)
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=2)
    step = max(1, n // 6)
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([window.index[i].strftime("%m-%d %H:%M") for i in ticks], color="#8aa193")


def _render_chart(
    path: Path,
    window: pd.DataFrame,
    close_full: pd.Series,
    start: int,
    end: int,
    trade: TradeResult,
    marks: dict,
    title: str,
) -> Path:
    plt = _setup_mpl()
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10.4, 7.4),
        facecolor="#0c1210",
        sharex=True,
        gridspec_kw={"height_ratios": [3.4, 0.9, 1.2], "hspace": 0.08},
    )
    ax_px, ax_vol, ax_macd = axes
    _paint_ohlc(ax_px, window, close_full, start, end, trade, marks, title, show_xticks=False)
    _paint_volume(ax_vol, window, marks)
    _paint_macd(ax_macd, close_full, start, end, window, marks)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.94, bottom=0.07, hspace=0.08)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def draw_trade_png(df: pd.DataFrame, trade: TradeResult, path: Path, trade_no: int) -> Path:
    start, end = _trade_window(df, trade)
    window = df.iloc[start : end + 1]
    et = df.index[trade.entry_idx]
    xt = df.index[trade.exit_idx]
    sign = "+" if trade.pnl_points >= 0 else ""
    return _render_chart(
        path,
        window,
        df["Close"].astype(float),
        start,
        end,
        trade,
        _chart_marks(trade, start, include_15m=False),
        f"#{trade_no}  1m  {et.strftime('%m-%d %H:%M')} → {xt.strftime('%H:%M')}  "
        f"{'再進  ' if getattr(trade.signal, 'entry_kind', 'primary') == 'reentry' else ''}"
        f"{trade.exit_reason}  {sign}{trade.pnl_points:.1f}pt",
    )


def draw_htf_png(
    df_1m: pd.DataFrame,
    df_htf: pd.DataFrame,
    trade: TradeResult,
    path: Path,
    trade_no: int,
    *,
    label: str,
    lookback: int,
    lookforward: int,
) -> Optional[Path]:
    if df_htf.empty:
        return None
    br = bar_index_at(df_htf, df_1m.index[trade.signal.break_idx])
    en = bar_index_at(df_htf, df_1m.index[trade.entry_idx])
    ex = bar_index_at(df_htf, df_1m.index[trade.exit_idx])
    if en is None:
        return None
    start = max(0, (br if br is not None else en) - lookback)
    end = min(len(df_htf) - 1, (ex if ex is not None else en) + lookforward)
    if end <= start:
        return None
    window = df_htf.iloc[start : end + 1]
    et = df_1m.index[trade.entry_idx]
    xt = df_1m.index[trade.exit_idx]
    sign = "+" if trade.pnl_points >= 0 else ""
    dist_note = ""
    if label.startswith("15m"):
        dist_note = f"  距15mMA200 {_fmt_signed(trade.signal.dist_15m_ma200)}"
    return _render_chart(
        path,
        window,
        df_htf["Close"].astype(float),
        start,
        end,
        trade,
        _chart_marks(
            trade,
            start,
            include_15m=label.startswith("15m"),
            show_dist=label.startswith("15m"),
            break_x=None if br is None else br - start,
            entry_x=en - start,
            exit_x=None if ex is None else ex - start,
            parent_entry_x=_shift_idx(df_1m, df_htf, getattr(trade.signal, "parent_entry_idx", None), start),
            parent_exit_x=_shift_idx(df_1m, df_htf, getattr(trade.signal, "parent_exit_idx", None), start),
        ),
        f"#{trade_no}  {label}  {et.strftime('%m-%d %H:%M')} → {xt.strftime('%H:%M')}  "
        f"{'再進  ' if getattr(trade.signal, 'entry_kind', 'primary') == 'reentry' else ''}"
        f"{trade.exit_reason}  {sign}{trade.pnl_points:.1f}pt{dist_note}",
    )


def draw_5m_png(
    df_1m: pd.DataFrame,
    df_5m: pd.DataFrame,
    trade: TradeResult,
    path: Path,
    trade_no: int,
) -> Optional[Path]:
    return draw_htf_png(df_1m, df_5m, trade, path, trade_no, label="5m 對照", lookback=48, lookforward=8)


def draw_15m_png(
    df_1m: pd.DataFrame,
    df_15m: pd.DataFrame,
    trade: TradeResult,
    path: Path,
    trade_no: int,
) -> Optional[Path]:
    return draw_htf_png(df_1m, df_15m, trade, path, trade_no, label="15m 對照", lookback=32, lookforward=6)


def draw_1h_png(
    df_1m: pd.DataFrame,
    df_1h: pd.DataFrame,
    trade: TradeResult,
    path: Path,
    trade_no: int,
) -> Optional[Path]:
    return draw_htf_png(df_1m, df_1h, trade, path, trade_no, label="1h 對照", lookback=36, lookforward=4)


def _fmt_spread(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value:.1f}"


def _fmt_signed(value: float) -> str:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "—"
    return f"{value:+.1f}"


def _fmt_price(value: float) -> str:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "—"
    return f"{value:.1f}"


def _entry_kind(trade) -> str:
    sig = getattr(trade, "signal", None)
    return getattr(sig, "entry_kind", "primary") if sig is not None else "primary"


def display_trades(trades: Sequence[TradeResult]) -> List[TradeResult]:
    """報告排版：再進在最前，其餘賺錢在前、賠錢在後；同組內照進場時間。"""
    return sorted(
        trades,
        key=lambda t: (_entry_kind(t) != "reentry", t.pnl_points <= 0, t.entry_idx),
    )


def write_html_report(
    path: str | Path,
    df: pd.DataFrame,
    trades: List[TradeResult],
    symbol: str,
    period: str,
    funnel: Optional[Dict[str, int]] = None,
    df_15m: Optional[pd.DataFrame] = None,
    rules_note: Optional[str] = None,
    extra_note: str = "",
) -> Path:
    stats = summarize_trades(trades)
    pnls = [t.pnl_points for t in trades]
    out = Path(path)
    df5 = resample_5m(df)
    df15 = merge_15m_for_chart(df, df_15m)
    df1h = resample_1h(df)
    cards: List[str] = []
    shown_retry = False
    shown_win = False
    shown_loss = False
    for i, t in enumerate(display_trades(trades), 1):
        retry = _entry_kind(t) == "reentry"
        if retry and not shown_retry:
            cards.append("<h2 class='section'>再進</h2>")
            shown_retry = True
        elif (not retry) and t.pnl_points > 0 and not shown_win:
            cards.append("<h2 class='section'>賺錢</h2>")
            shown_win = True
        elif (not retry) and t.pnl_points <= 0 and not shown_loss:
            cards.append("<h2 class='section'>賠錢</h2>")
            shown_loss = True
        et = df.index[t.entry_idx]
        xt = df.index[t.exit_idx]
        cls = "pnl-win" if t.pnl_points > 0 else ("pnl-flat" if t.pnl_points == 0 else "pnl-loss")
        if t.exit_reason == "target":
            reason_cls = "tag-tp"
        elif t.exit_reason == "stop":
            reason_cls = "tag-sl"
        elif t.exit_reason == "trail":
            reason_cls = "tag-trail"
        else:
            reason_cls = "tag-time"
        img_name = f"t{i:02d}_{et.strftime('%m%d_%H%M')}.png"
        img5_name = f"t{i:02d}_{et.strftime('%m%d_%H%M')}_5m.png"
        img15_name = f"t{i:02d}_{et.strftime('%m%d_%H%M')}_15m.png"
        img1h_name = f"t{i:02d}_{et.strftime('%m%d_%H%M')}_1h.png"
        draw_trade_png(df, t, out.parent / "img" / img_name, i)
        png5 = draw_5m_png(df, df5, t, out.parent / "img" / img5_name, i)
        png15 = draw_15m_png(df, df15, t, out.parent / "img" / img15_name, i)
        png1h = draw_1h_png(df, df1h, t, out.parent / "img" / img1h_name, i)
        charts = (
            f"<div class='mini-chart'><div class='chart-label'>1m · 量 · MACD</div>"
            f"<img src='img/{escape(img_name)}' alt='#{i} 1m' "
            "style='width:100%;display:block;border-radius:10px'/></div>"
        )
        if png5 is not None:
            charts += (
                f"<div class='mini-chart'><div class='chart-label'>5m 對照 · 量 · MACD</div>"
                f"<img src='img/{escape(img5_name)}' alt='#{i} 5m' "
                "style='width:100%;display:block;border-radius:10px'/></div>"
            )
        if png15 is not None:
            charts += (
                f"<div class='mini-chart'><div class='chart-label'>15m 對照 · 量 · MACD</div>"
                f"<img src='img/{escape(img15_name)}' alt='#{i} 15m' "
                "style='width:100%;display:block;border-radius:10px'/></div>"
            )
        if png1h is not None:
            charts += (
                f"<div class='mini-chart'><div class='chart-label'>1h 對照 · 量 · MACD</div>"
                f"<img src='img/{escape(img1h_name)}' alt='#{i} 1h' "
                "style='width:100%;display:block;border-radius:10px'/></div>"
            )
        risk = t.entry_price - t.signal.stop_price
        pad = t.signal.ma200 - t.signal.stop_price
        cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div class='card-title'><span class='trade-no'>#{i}</span>"
            f"<span class='trade-time'>{escape(et.strftime('%Y-%m-%d %H:%M'))} → {escape(xt.strftime('%m-%d %H:%M'))}</span></div>"
            f"<div class='card-pnl {cls}'>{t.pnl_points:+.1f} pts</div>"
            "</header>"
            "<div class='tags'>"
            f"<span class='tag {reason_cls}'>{escape(t.exit_reason)}</span>"
            + ("<span class='tag tag-retry'>再進場</span>" if retry else "")
            + "<span class='tag tag-info'>1m</span>"
            "<span class='tag tag-info'>5m 對照</span>"
            "<span class='tag tag-info'>15m 對照</span>"
            "<span class='tag tag-info'>1h 對照</span>"
            f"<span class='tag tag-info'>距MA200 {t.signal.dist_ma200:.1f}</span>"
            f"<span class='tag tag-info'>距15mMA200 {_fmt_signed(t.signal.dist_15m_ma200)}</span>"
            f"<span class='tag tag-info'>停損 MA200−{pad:.2f}</span>"
            f"<span class='tag tag-info'>收&gt;MA60</span>"
            f"<span class='tag tag-info'>5m帶寬 {t.signal.m5_ribbon:.1f}</span>"
            f"<span class='tag tag-info'>5m全均 {_fmt_spread(t.signal.m5_all)}</span>"
            f"<span class='tag tag-info'>1m帶寬 {t.signal.m1_ribbon:.1f}</span>"
            "</div>"
            "<pre class='trade-detail'>"
            f"進場距 15m MA200  {_fmt_signed(t.signal.dist_15m_ma200)} pts"
            f"（15m MA200 {_fmt_price(t.signal.ma200_15m)}）\n"
            f"entry {t.entry_price:.2f}\n"
            f"stop  {t.signal.stop_price:.2f}  (−{risk:.2f}, "
            f"MA200−{pad:.2f}；浮盈達到停利距離的 60% 改保本"
            f"{'；15mMA200上停損後站回進場點再進' if retry else ''}）\n"
            f"target {t.target_price:.2f}  (+{t.target_price - t.entry_price:.2f})\n"
            f"exit  {t.exit_price:.2f}  {t.exit_reason}\n"
            f"破底 {t.signal.break_low:.2f} / 2h低 {t.signal.two_hr_low:.2f}\n"
            f"MA5 {t.signal.ma5:.1f} > MA10 {t.signal.ma10:.1f} > MA20 {t.signal.ma20:.1f} "
            f"> MA30 {t.signal.ma30:.1f} > MA60 {t.signal.ma60:.1f}\n"
            f"MA200 {t.signal.ma200:.1f}  先前連{t.signal.under_streak}根在下\n"
            f"15m MA200 {_fmt_price(t.signal.ma200_15m)}  進場距 {_fmt_signed(t.signal.dist_15m_ma200)} pts\n"
            f"5m MA5–30 帶寬 {t.signal.m5_ribbon:.1f} · 5m 全均 {_fmt_spread(t.signal.m5_all)} · 1m MA5–60 帶寬 {t.signal.m1_ribbon:.1f}"
            "</pre>"
            f"{charts}"
            "</article>"
        )

    funnel_line = ""
    if funnel:
        funnel_line = (
            f"<p class='muted'>漏斗：破底 {funnel.get('break', 0)} → 進場 {funnel.get('taken', 0)}"
            f"（排列 {funnel.get('skip_stack', 0)} · 未上MA60 {funnel.get('skip_ma60', 0)} · "
            f"未連3 {funnel.get('skip_above3', 0)} · "
            f"距離 {funnel.get('skip_dist', 0)} · 未洗15 {funnel.get('skip_under', 0)} · "
            f"9:30檔 {funnel.get('skip_open', 0)} · 長上影 {funnel.get('skip_wick', 0)} · "
            f"五分糾結 {funnel.get('skip_5m_tangle', 0)} · "
            f"15m下彎 {funnel.get('skip_15m_down', 0)} · "
            f"再進 {funnel.get('reentry', 0)}）</p>"
        )
    start = df.index[0].strftime("%Y-%m-%d %H:%M")
    end = df.index[-1].strftime("%Y-%m-%d %H:%M")
    total_cls = "pnl-win" if stats["total_points"] >= 0 else "pnl-loss"
    if rules_note:
        rules_html = escape(rules_note)
        baseline_html = ""
    else:
        rules_html = (
            "MA5&gt;10&gt;20&gt;30&gt;60且收在MA60上 · 站上MA200連3且距≤30 · 破2h低後1小時 · "
            "先前連15根在MA200下 · 9:30–10:00不進 · 紅K長上影跳過 · SL=MA200−10 / TP=+100 · "
            "浮盈+60改保本 · 15mMA200上被停損後30分內站回進場點再進一次（再進也距MA200≤30） · "
            "五分全均&lt;28或再進短均帶&lt;20不進 · 15分MA20明顯下彎且收在其下≤15不進 · "
            "5m / 15m / 1h 圖只對照（含成交量、MACD 12/26/9）"
        )
        baseline_html = '<p class="muted">基準對照：一個月 55 筆 / 約 +1301（視 Yahoo 1m 窗口而定）</p>'
    extra_html = f'<p class="muted">{escape(extra_note)}</p>' if extra_note else ""
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<title>{escape(symbol)} 破底站上 MA200</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans TC",sans-serif}}
.page{{max-width:560px;margin:0 auto;padding:14px 12px 32px}}
h1{{font-size:18px;margin:0 0 6px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.5}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:20px;margin-top:4px}}
.equity{{margin:10px 0 4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 14px 10px;margin-bottom:14px;overflow:hidden}}
.card-header{{display:flex;justify-content:space-between;gap:10px;margin-bottom:8px}}
.trade-no{{font-size:15px;font-weight:700}}
.trade-time{{font-size:12px;color:#8b949e}}
.card-pnl{{font-size:16px;font-weight:700;white-space:nowrap}}
.pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.tags{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}}
.tag{{font-size:11px;font-weight:600;padding:3px 8px;border-radius:999px;border:1px solid transparent}}
.tag-tp{{background:rgba(0,200,5,0.15);color:#3ddc68;border-color:rgba(0,200,5,0.35)}}
.tag-sl{{background:rgba(255,82,82,0.15);color:#ff7b72;border-color:rgba(255,82,82,0.35)}}
.tag-time{{background:rgba(255,193,7,0.12);color:#f0c14b;border-color:rgba(255,193,7,0.3)}}
.tag-trail{{background:rgba(121,192,255,0.14);color:#79c0ff;border-color:rgba(121,192,255,0.35)}}
.tag-info{{background:rgba(88,166,255,0.12);color:#79c0ff;border-color:rgba(88,166,255,0.28)}}
.tag-retry{{background:rgba(187,134,252,0.14);color:#d0bcff;border-color:rgba(187,134,252,0.35)}}
.trade-detail{{margin:0 0 10px;padding:10px 12px;background:#0d1117;border-radius:10px;border:1px solid #21262d;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;line-height:1.55;color:#c9d1d9;white-space:pre-wrap}}
.mini-chart{{margin:0 -6px 8px;border-radius:10px;overflow:hidden}}
.mini-chart:last-child{{margin-bottom:-4px}}
.chart-label{{font-size:11px;color:#8b949e;font-weight:600;padding:8px 10px 4px}}
.empty{{text-align:center;color:#8b949e;padding:40px 16px;background:#161b22;border-radius:14px;border:1px solid #30363d}}
h2.section{{font-size:15px;margin:18px 0 10px;color:#e6edf3}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>{escape(symbol)} 破底站上 MA200</h1>
<p class="muted">{escape(period)} · {escape(start)} → {escape(end)} ET · bars={len(df)}</p>
<p class="muted">{rules_html}</p>
<div class="cards">
<div class="card">筆數<b>{stats['count']}</b></div>
<div class="card">勝率<b>{stats['win_rate']:.1f}%</b></div>
<div class="card">總點數<b class="{total_cls}">{stats['total_points']:+.1f}</b></div>
<div class="card">勝/負<b>{stats['wins']}/{stats['count']-stats['wins']}</b></div>
</div>
{baseline_html}
{extra_html}
{funnel_line}
<div class="equity">{_equity_svg(pnls)}</div>
</section>
{''.join(cards) or "<div class='empty'>無交易</div>"}
</div>
</body></html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    view = out.parent / "view.html"
    if out.name == "index.html":
        view.write_text(html.replace("img/", "./img/"), encoding="utf-8")
    _purge_orphan_pngs(out.parent / "img", html)
    return out


def _purge_orphan_pngs(img_dir: Path, html: str) -> None:
    if not img_dir.is_dir():
        return
    keep = {name for name in (p.name for p in img_dir.glob("*.png")) if name in html}
    for png in img_dir.glob("*.png"):
        if png.name not in keep:
            png.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_backtest(args) -> int:
    df = to_et(load_bars(args.symbol, "1m", args.period))
    if df.empty:
        print("no data", file=sys.stderr)
        return 1
    funnel: Dict[str, int] = {}
    df_15m = load_15m_history(args.symbol)
    if df_15m.empty:
        print("[data] 15m 60d empty, fallback resample from 1m", file=sys.stderr)
    else:
        print(f"[data] 15m bars={len(df_15m)} {df_15m.index[0]} -> {df_15m.index[-1]}", file=sys.stderr)
    sigs = detect_signals(df, funnel=funnel, df_15m=df_15m)
    trades = simulate(df, sigs, df_15m=df_15m, funnel=funnel)
    stats = summarize_trades(trades)
    print(f"{args.symbol} {args.period} bars={len(df)} {df.index[0]} -> {df.index[-1]}")
    print(f"trades={stats['count']} WR={stats['win_rate']:.1f}% pnl={stats['total_points']:+.1f}")
    print(
        "funnel "
        f"break={funnel.get('break', 0)} taken={funnel.get('taken', 0)} "
        f"stack={funnel.get('skip_stack', 0)} ma60={funnel.get('skip_ma60', 0)} "
        f"above3={funnel.get('skip_above3', 0)} "
        f"dist={funnel.get('skip_dist', 0)} under={funnel.get('skip_under', 0)} "
        f"open={funnel.get('skip_open', 0)} wick={funnel.get('skip_wick', 0)} "
        f"tangle={funnel.get('skip_5m_tangle', 0)} "
        f"down15={funnel.get('skip_15m_down', 0)} "
        f"reentry={funnel.get('reentry', 0)}"
    )
    for i, t in enumerate(trades, 1):
        print(
            f"[{i}] {df.index[t.entry_idx].strftime('%m-%d %H:%M')} "
            f"-> {df.index[t.exit_idx].strftime('%m-%d %H:%M')} "
            f"{'再進 ' if getattr(t.signal, 'entry_kind', 'primary') == 'reentry' else ''}"
            f"{t.exit_reason} {t.pnl_points:+.1f}"
        )
    html_path = args.html
    if getattr(args, "pages", False):
        html_path = html_path or str(PAGES_HTML)
    if html_path:
        out = write_html_report(
            html_path, df, trades, args.symbol, args.period, funnel=funnel, df_15m=df_15m
        )
        print(f"html={out}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="NQ 一分K 破底站上 MA200")
    sub = p.add_subparsers(dest="cmd")
    b = sub.add_parser("backtest", help="Yahoo 1m 回測")
    b.add_argument("--symbol", default="NQ=F")
    b.add_argument("--period", default="30d")
    b.add_argument("--html", default="")
    b.add_argument("--pages", action="store_true")
    b.set_defaults(func=cmd_backtest)
    p.add_argument("--symbol", default="NQ=F")
    p.add_argument("--period", default="30d")
    p.add_argument("--html", default="")
    p.add_argument("--pages", action="store_true")
    args = p.parse_args(argv)
    if args.cmd is None or args.cmd == "backtest":
        return cmd_backtest(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
