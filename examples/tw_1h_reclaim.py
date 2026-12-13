#!/usr/bin/env python3
"""台股 1h 破底翻（元晶型）— 認定一波後，破底 36 小時內收盤站上 MA5/10/20 發訊號。

預設對齊 6443 元晶 2026-09-16 那波（深度 4.4%、下面 9 根、0 假站、隔根翻上、低點彈 3.1%）；
下面天數放寬到 36 根，讓 6456 GIS-KY 那種先磨再翻也算：
  • 1h 收盤從 MA20 上方跌到下方，開始算。
  • 在下面待 6～36 根。中間不准假站上。
  • 之後要再有一根收盤站回 MA20 這波才算數。
  • 相對過程中最高 MA20，最低點深度 ≥ 3.5%。
  • 最低點必須是近 16 根新低（破底）。更高低點的 W 不算。
  • 破底跟翻上不能同一根（先破、隔根再翻，不要單根錘）。
  • 進場價相對破底低點至少彈回 3%。
  • 破底之後 36 根內，第一根同時 收盤 > MA5 MA10 MA20 → 進場／通知。

--strict 只多一道：進場還要 MA5>MA10>MA20 多頭排列。
--relative-strength：加權近 5 根漲幅須低於 5%，個股同期報酬不得低於加權。
--tight-pattern：相對強度版再篩選盤底長度、MA20 方向、陽線實體與收盤位置。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scan_tw_ma_reclaim import (  # noqa: E402
    REPO,
    TPE,
    _chart_payload_to_df,
    _get_json,
    fetch_top_turnover,
    filter_by_max_price,
    last_tw_session_yyyymmdd,
    resolve_twse_date,
)

PAGES = REPO / "docs" / "tw-1h-reclaim" / "index.html"
MA_COLORS = {5: "#f0c14b", 10: "#79c0ff", 20: "#f472b6", 60: "#a78bfa"}


# ---------------------------------------------------------------------------
# Params / types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReclaimParams:
    min_below: int = 6
    max_below: int = 36
    max_fakes: int = 0
    min_depth: float = 0.035
    min_bounce: float = 0.03
    max_bounce: float = 10.0
    separate_trough: bool = True
    lookback: int = 16
    entry_window: int = 36
    require_stack: bool = False
    target_r: float = 0.8
    time_bars: int = 20
    # 停損最多離進場這段%。破底低更遠時改停在進場價下方這段，避免單筆重傷。
    stop_cap: Optional[float] = 0.05
    # 加權 1h 過去 N 根報酬須 >= index_ret_min 才進場。0 表示關閉。
    index_ret_bars: int = 5
    index_ret_min: float = 0.0
    # 進場那根收盤也須 > MA(trend_ma)。0 表示不要求；預設 60（約兩週多頭生命線）。
    trend_ma: int = 60
    # 第一根合格突破棒的收盤位置 (close - low) / (high - low) 須 >= min_close_pos；
    # 若留超過 35% 長上影線，視為衝高倒貨，整波放棄不追。0 表示不檢查。
    min_close_pos: float = 0.65
    relative_strength: bool = False
    tight_pattern: bool = False

    @property
    def use_relative_strength(self) -> bool:
        return self.relative_strength or self.tight_pattern


INDEX_SYMBOL = "^TWII"
INDEX_RET_CEILING = 0.05
TIGHT_MIN_BELOW = 10
TIGHT_CLOSE_POS = 0.90
TIGHT_BODY = 1 / 3


def loose_params(**overrides: Any) -> ReclaimParams:
    return ReclaimParams(**overrides)


def strict_params(**overrides: Any) -> ReclaimParams:
    data = dict(max_fakes=0, require_stack=True)
    data.update(overrides)
    return ReclaimParams(**data)


@dataclass(frozen=True)
class Wave:
    start_idx: int
    reclaim_idx: int
    trough_idx: int
    trough_low: float
    max_ma20: float
    depth_pct: float
    bars_below: int
    fake_stands: int


@dataclass(frozen=True)
class Signal:
    entry_idx: int
    entry_price: float
    ma5: float
    ma10: float
    ma20: float
    wave: Wave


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
    pnl_pct: float
    exit_reason: str
    fwd_1d: Optional[float] = None
    fwd_3d: Optional[float] = None
    fwd_5d: Optional[float] = None

    @property
    def pnl_r(self) -> float:
        return self.pnl_points / (self.entry_price - self.stop_price)


@dataclass
class TwHit:
    row: dict
    trade: TradeResult
    df: pd.DataFrame


# ---------------------------------------------------------------------------
# Detect
# ---------------------------------------------------------------------------


def sma(values: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=float)
    if n <= 0 or len(values) < n:
        return out
    c = np.cumsum(np.asarray(values, dtype=float))
    out[n - 1] = c[n - 1] / n
    if len(values) > n:
        out[n:] = (c[n:] - c[:-n]) / n
    return out


def _is_16h_new_low(low: np.ndarray, trough_idx: int, trough_low: float, lookback: int) -> bool:
    if trough_idx < lookback:
        return False
    prev = low[trough_idx - lookback : trough_idx]
    if len(prev) < lookback or np.isnan(prev).all():
        return False
    return float(trough_low) < float(np.nanmin(prev)) - 1e-12


def detect_signals(
    df: pd.DataFrame,
    params: Optional[ReclaimParams] = None,
    funnel: Optional[Dict[str, int]] = None,
) -> List[Signal]:
    """依寬鬆版規則抓 1h 破底翻進場點。小時 = 1h 根數。"""
    p = params or loose_params()
    fun = funnel if funnel is not None else {}

    def bump(key: str) -> None:
        fun[key] = fun.get(key, 0) + 1

    close = df["Close"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    high = df["High"].to_numpy(float)
    ma5 = sma(close, 5)
    ma10 = sma(close, 10)
    ma20 = sma(close, 20)
    trend = sma(close, p.trend_ma) if p.trend_ma > 0 else None
    n = len(close)
    warmup = max(20, p.lookback)
    signals: List[Signal] = []
    i = warmup

    while i < n:
        if np.isnan(ma20[i]) or np.isnan(ma20[i - 1]):
            i += 1
            continue
        if not (close[i - 1] >= ma20[i - 1] and close[i] < ma20[i]):
            i += 1
            continue
        bump("cross_below")

        start = i
        max_ma20 = float(ma20[i])
        trough_low = float(low[i])
        trough_idx = i
        fake_stands = 0
        streak_above = 0
        bars_below = 0
        confirmed: Optional[Wave] = None
        fail_reason = "timeout"
        span_limit = p.max_below + p.max_fakes

        for j in range(start, min(n, start + span_limit + 1)):
            if not np.isnan(ma20[j]) and float(ma20[j]) > max_ma20:
                max_ma20 = float(ma20[j])
            if float(low[j]) < trough_low:
                trough_low = float(low[j])
                trough_idx = j

            standing = (not np.isnan(ma20[j])) and close[j] > ma20[j]
            if not standing:
                bars_below += 1
                if streak_above:
                    fake_stands += streak_above
                    streak_above = 0
                if bars_below > p.max_below:
                    fail_reason = "timeout"
                    break
                continue

            depth = (max_ma20 - trough_low) / max_ma20 if max_ma20 > 0 else 0.0
            new_low = _is_16h_new_low(low, trough_idx, trough_low, p.lookback)
            qualifies = (
                bars_below >= p.min_below
                and bars_below <= p.max_below
                and depth >= p.min_depth
                and new_low
            )
            if qualifies:
                confirmed = Wave(
                    start_idx=start,
                    reclaim_idx=j,
                    trough_idx=trough_idx,
                    trough_low=trough_low,
                    max_ma20=max_ma20,
                    depth_pct=depth,
                    bars_below=bars_below,
                    fake_stands=fake_stands,
                )
                bump("wave_ok")
                break

            streak_above += 1
            if fake_stands + streak_above > p.max_fakes:
                if bars_below < p.min_below:
                    fail_reason = "too_short"
                elif not new_low:
                    fail_reason = "not_16h_low"
                elif depth < p.min_depth:
                    fail_reason = "shallow"
                else:
                    fail_reason = "too_many_fakes"
                break
        else:
            fail_reason = "timeout"

        if confirmed is None:
            bump(fail_reason)
            k = start + 1
            while k < n:
                if not np.isnan(ma20[k]) and close[k] > ma20[k]:
                    break
                k += 1
            i = max(k, start + 1)
            continue

        lo = confirmed.reclaim_idx
        hi = min(confirmed.trough_idx + p.entry_window, n - 1)
        found = False
        fail_entry = "entry_timeout"
        if lo <= hi:
            for e in range(lo, hi + 1):
                if np.isnan(ma5[e]) or np.isnan(ma10[e]) or np.isnan(ma20[e]):
                    continue
                if p.separate_trough and e == confirmed.trough_idx:
                    fail_entry = "same_bar"
                    continue
                stacked = (not p.require_stack) or (ma5[e] > ma10[e] > ma20[e])
                if close[e] > ma5[e] and close[e] > ma10[e] and close[e] > ma20[e] and stacked:
                    bounce = (
                        (float(close[e]) / confirmed.trough_low - 1.0)
                        if confirmed.trough_low > 0
                        else 0.0
                    )
                    if bounce < p.min_bounce or bounce > p.max_bounce:
                        fail_entry = "weak_bounce" if bounce < p.min_bounce else "chase"
                        continue
                    if trend is not None:
                        if np.isnan(trend[e]) or float(close[e]) <= float(trend[e]):
                            fail_entry = "below_trend_ma"
                            continue
                    if p.min_close_pos > 0:
                        rng = float(high[e]) - float(low[e])
                        cpos = (float(close[e]) - float(low[e])) / rng if rng > 1e-9 else 1.0
                        if cpos < p.min_close_pos:
                            fail_entry = "upper_wick"
                            break
                    signals.append(
                        Signal(
                            entry_idx=e,
                            entry_price=float(close[e]),
                            ma5=float(ma5[e]),
                            ma10=float(ma10[e]),
                            ma20=float(ma20[e]),
                            wave=confirmed,
                        )
                    )
                    bump("entry")
                    found = True
                    i = max(confirmed.reclaim_idx + 1, e + 1)
                    break
        if not found:
            bump(fail_entry)
            i = confirmed.reclaim_idx + 1

    return signals


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


def _session_close_indices(index: pd.DatetimeIndex) -> List[int]:
    last: Dict[Any, int] = {}
    for i, ts in enumerate(index):
        last[ts.date()] = i
    return [last[d] for d in sorted(last)]


def _fwd_pct(close: np.ndarray, session_ends: Sequence[int], entry_idx: int, sessions: int) -> Optional[float]:
    after = [i for i in session_ends if i > entry_idx]
    if len(after) < sessions:
        return None
    nxt = after[sessions - 1]
    if close[entry_idx] == 0:
        return None
    return float(close[nxt] / close[entry_idx] - 1.0)


def simulate(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    params: Optional[ReclaimParams] = None,
) -> List[TradeResult]:
    p = params or loose_params()
    close = df["Close"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    high = df["High"].to_numpy(float)
    ends = _session_close_indices(df.index)
    n = len(close)
    trades: List[TradeResult] = []

    for sig in signals:
        entry_idx = sig.entry_idx
        entry = float(sig.entry_price)
        stop = float(sig.wave.trough_low)
        risk = entry - stop
        if risk <= 0:
            stop = entry * 0.99
            risk = entry - stop
        if p.stop_cap is not None and p.stop_cap > 0 and risk > entry * p.stop_cap:
            stop = entry * (1.0 - p.stop_cap)
            risk = entry - stop
        target = entry + p.target_r * risk
        exit_idx = entry_idx
        exit_px = entry
        reason = "open"
        last = min(n - 1, entry_idx + p.time_bars)
        for k in range(entry_idx + 1, last + 1):
            if float(low[k]) <= stop:
                exit_idx, exit_px, reason = k, stop, "stop"
                break
            if float(high[k]) >= target:
                exit_idx, exit_px, reason = k, target, "target"
                break
        else:
            if last > entry_idx:
                exit_idx, exit_px, reason = last, float(close[last]), "time"
                if last == n - 1 and last < entry_idx + p.time_bars:
                    reason = "open"
            else:
                exit_idx, exit_px, reason = entry_idx, entry, "open"
        trades.append(
            TradeResult(
                signal=sig,
                entry_idx=entry_idx,
                exit_idx=exit_idx,
                entry_price=entry,
                exit_price=exit_px,
                stop_price=stop,
                target_price=target,
                pnl_points=exit_px - entry,
                pnl_pct=(exit_px / entry - 1.0) if entry else 0.0,
                exit_reason=reason,
                fwd_1d=_fwd_pct(close, ends, entry_idx, 1),
                fwd_3d=_fwd_pct(close, ends, entry_idx, 3),
                fwd_5d=_fwd_pct(close, ends, entry_idx, 5),
            )
        )
    return trades


def summarize_trades(trades: Sequence[TradeResult]) -> dict:
    pnls = [float(t.pnl_points) for t in trades]
    pcts = [float(t.pnl_pct) for t in trades]
    n = len(pnls)
    wins = sum(1 for p in pnls if p > 0)
    closed = [t for t in trades if t.exit_reason != "open"]
    closed_pcts = [float(t.pnl_pct) for t in closed]
    closed_wins = sum(1 for t in closed if t.pnl_points > 0)
    reasons: Dict[str, int] = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

    def _avg_fwd(attr: str) -> Optional[float]:
        xs = [getattr(t, attr) for t in trades if getattr(t, attr) is not None]
        return float(sum(xs) / len(xs)) if xs else None

    return {
        "count": n,
        "wins": wins,
        "win_rate": 100.0 * wins / n if n else 0.0,
        "total_points": float(sum(pnls)),
        "total_pct": float(sum(pcts)),
        "avg_pct": float(sum(pcts) / n) if n else 0.0,
        "closed": len(closed),
        "open": n - len(closed),
        "closed_win_rate": 100.0 * closed_wins / len(closed) if closed else 0.0,
        "closed_avg_pct": float(sum(closed_pcts) / len(closed_pcts)) if closed_pcts else 0.0,
        "reasons": reasons,
        "fwd_1d": _avg_fwd("fwd_1d"),
        "fwd_3d": _avg_fwd("fwd_3d"),
        "fwd_5d": _avg_fwd("fwd_5d"),
        "median_pct": float(np.median(pcts)) if n else 0.0,
        "best_pct": float(max(pcts)) if n else 0.0,
        "worst_pct": float(min(pcts)) if n else 0.0,
    }


def _r_curve(by_exit: Dict[pd.Timestamp, float]) -> tuple[float, float]:
    total = peak = drawdown = 0.0
    for ts in sorted(by_exit):
        total += by_exit[ts]
        peak = max(peak, total)
        drawdown = max(drawdown, peak - total)
    return total, drawdown


def summarize_hits(hits: Sequence[TwHit]) -> dict:
    """同時出場先合併，未平按最後一根估值。另試算同根進場均分 1R，不改交易。"""
    stats = summarize_trades([h.trade for h in hits])
    batch_size = Counter(h.df.index[h.trade.entry_idx] for h in hits)
    by_exit: Dict[pd.Timestamp, float] = {}
    shared: Dict[pd.Timestamp, float] = {}
    for hit in hits:
        entry = hit.df.index[hit.trade.entry_idx]
        exit_ts = hit.df.index[hit.trade.exit_idx]
        r = hit.trade.pnl_r
        by_exit[exit_ts] = by_exit.get(exit_ts, 0.0) + r
        shared[exit_ts] = shared.get(exit_ts, 0.0) + r / batch_size[entry]
    total, drawdown = _r_curve(by_exit)
    stats.update(total_r=total, avg_r=total / len(hits) if hits else 0.0, max_drawdown_r=drawdown)
    stats["shared_total_r"], stats["shared_drawdown_r"] = _r_curve(shared)
    return stats


def filter_entry_window(df: pd.DataFrame, signals: Sequence[Signal], days: int) -> List[Signal]:
    if not len(df) or days <= 0:
        return list(signals)
    end = df.index[-1]
    start = end - pd.Timedelta(days=days)
    return [s for s in signals if df.index[s.entry_idx] >= start]


def _parse_ymd_dates(values: Optional[Sequence[str]]) -> List[datetime]:
    out: List[datetime] = []
    if not values:
        return out
    for raw in values:
        text = str(raw).strip()
        if not text:
            continue
        out.append(datetime.strptime(text[:10], "%Y-%m-%d"))
    return out


def drop_skip_dates(df: pd.DataFrame, skip_dates: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """休市日的 1h K 直接拿掉，不計入波段根數。"""
    if df.empty or not skip_dates:
        return df
    skip = {d.date() for d in _parse_ymd_dates(skip_dates)}
    if not skip:
        return df
    keep = [ts.date() not in skip for ts in df.index]
    return df.loc[keep].copy()


def index_return_map(index_df: pd.DataFrame, bars: int) -> Dict[pd.Timestamp, float]:
    """每根加權 1h 的 N 根報酬：close[i] / close[i-bars] - 1。鍵是那根 K 的時間。"""
    if index_df is None or index_df.empty or bars <= 0:
        return {}
    close = index_df["Close"].to_numpy(float)
    out: Dict[pd.Timestamp, float] = {}
    for i in range(bars, len(index_df)):
        prev = close[i - bars]
        if prev:
            out[index_df.index[i]] = float(close[i] / prev - 1.0)
    return out


def filter_index_return(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    ret_map: Dict[pd.Timestamp, float],
    min_ret: float,
    funnel: Optional[Dict[str, int]] = None,
    *,
    comparison_starts: Optional[Dict[pd.Timestamp, pd.Timestamp]] = None,
) -> List[Signal]:
    """提供加權的回看起點時，另排除過熱和相對弱勢。個股缺 K 不改用更早的價格。"""
    kept: List[Signal] = []
    for sig in signals:
        ts = df.index[sig.entry_idx]
        ret = ret_map.get(ts)
        reject = None
        if ret is None or not np.isfinite(ret):
            reject = "index_missing"
        elif ret < min_ret:
            reject = "index_down"
        elif comparison_starts is not None:
            start = comparison_starts.get(ts)
            prev = df["Close"].get(start) if start is not None and start < ts else None
            if ret >= INDEX_RET_CEILING:
                reject = "index_hot"
            elif prev is None or not np.isfinite(prev) or prev <= 0:
                reject = "stock_missing"
            elif sig.entry_price / prev - 1.0 < ret:
                reject = "relative_weak"
        if reject:
            if funnel is not None:
                funnel[reject] = funnel.get(reject, 0) + 1
            continue
        kept.append(sig)
    return kept


def pattern_rejection(df: pd.DataFrame, sig: Signal) -> Optional[str]:
    """只檢驗原訊號當根，不重找後續進場點。回傳第一個不符原因。"""
    if sig.wave.bars_below < TIGHT_MIN_BELOW:
        return "short_base"
    i = sig.entry_idx
    # MA20[i] - MA20[i-1] = (close[i] - close[i-20]) / 20。
    if i < 20 or not (sig.entry_price > df["Close"].iat[i - 20]):
        return "ma20_not_rising"
    high, low = df["High"].iat[i], df["Low"].iat[i]
    span = high - low
    if not (span > 0 and (sig.entry_price - low) / span >= TIGHT_CLOSE_POS):
        return "weak_close"
    if not ((sig.entry_price - df["Open"].iat[i]) / span >= TIGHT_BODY):
        return "small_body"
    return None


def filter_entry_range(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    start: Optional[str] = None,
    end: Optional[str] = None,
    skip_dates: Optional[Sequence[str]] = None,
) -> List[Signal]:
    """只留進場日落在 [start, end]（含）且不在休市日的訊號。日期用 K 線時區。"""
    if not len(df):
        return []
    start_d = datetime.strptime(start[:10], "%Y-%m-%d").date() if start else None
    end_d = datetime.strptime(end[:10], "%Y-%m-%d").date() if end else None
    skip = {d.date() for d in _parse_ymd_dates(skip_dates)}
    kept: List[Signal] = []
    for sig in signals:
        day = df.index[sig.entry_idx].date()
        if start_d is not None and day < start_d:
            continue
        if end_d is not None and day > end_d:
            continue
        if day in skip:
            continue
        kept.append(sig)
    return kept


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def fetch_yahoo_1h(symbol: str, range_: str = "2mo") -> pd.DataFrame:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=60m&range={range_}&includePrePost=false"
    )
    return _chart_payload_to_df(_get_json(url))


def backtest_bars(df: pd.DataFrame, end: Optional[str], skip_dates: Optional[Sequence[str]]) -> pd.DataFrame:
    """保留起日前的均線暖機資料；模擬、期末估值和畫圖都不可讀取截止日後的 K。"""
    if end and not df.empty:
        df = df.loc[:end]
    return drop_skip_dates(df, skip_dates)


# ---------------------------------------------------------------------------
# Chart / HTML
# ---------------------------------------------------------------------------


def _setup_cjk() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in (
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.sans-serif"] = [
                font_manager.FontProperties(fname=fp).get_name(),
                "DejaVu Sans",
            ]
            plt.rcParams["axes.unicode_minus"] = False
            break


def _trade_window(df: pd.DataFrame, trade: TradeResult, pad_left: int = 16, pad_right: int = 10) -> tuple[int, int]:
    sig = trade.signal
    start = max(0, min(sig.wave.start_idx, sig.wave.trough_idx, trade.entry_idx) - pad_left)
    end = min(len(df) - 1, max(trade.exit_idx, trade.entry_idx, sig.wave.reclaim_idx) + pad_right)
    return start, end


def draw_trade_png(
    df: pd.DataFrame,
    trade: TradeResult,
    path: Path,
    trade_no: int,
    title_extra: str = "",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    _setup_cjk()
    sig = trade.signal
    start, end = _trade_window(df, trade)
    window = df.iloc[start : end + 1]
    xs = range(len(window))
    o, h, l, c = window["Open"], window["High"], window["Low"], window["Close"]
    vol = window["Volume"] if "Volume" in window.columns else None
    close_full = df["Close"].astype(float)

    fig, (ax, axv) = plt.subplots(
        2,
        1,
        figsize=(10.4, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1]},
        facecolor="#0c1210",
    )
    for a in (ax, axv):
        a.set_facecolor("#101814")
        a.tick_params(colors="#8aa193", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#2a3a33")

    colors_v = []
    for k in range(len(window)):
        up = float(c.iloc[k]) >= float(o.iloc[k])
        col = "#3dba7a" if up else "#e35d5d"
        ax.vlines(xs[k], float(l.iloc[k]), float(h.iloc[k]), color=col, lw=0.8)
        y0, y1 = min(float(o.iloc[k]), float(c.iloc[k])), max(float(o.iloc[k]), float(c.iloc[k]))
        if y1 == y0:
            y1 = y0 + max(float(h.iloc[k]) - float(l.iloc[k]), 1e-12) * 0.02
        ax.add_patch(Rectangle((xs[k] - 0.35, y0), 0.7, y1 - y0, facecolor=col, edgecolor=col, lw=0.25))
        colors_v.append("#3dba7a99" if up else "#e35d5d99")
    if vol is not None:
        axv.bar(list(xs), vol.astype(float), width=0.8, color=colors_v, linewidth=0)

    for n, col in MA_COLORS.items():
        ma = close_full.rolling(n, min_periods=n).mean().iloc[start : end + 1]
        ax.plot(list(xs), ma, color=col, lw=1.35, label=f"MA{n}")

    ax.axhline(trade.stop_price, color="#e35d5d", ls=":", lw=1.0, alpha=0.85)
    ax.axhline(trade.target_price, color="#3dba7a", ls=":", lw=1.0, alpha=0.8)

    bx = sig.wave.trough_idx - start
    ex = trade.entry_idx - start
    xx = trade.exit_idx - start
    sx = sig.wave.start_idx - start
    rx = sig.wave.reclaim_idx - start
    if 0 <= sx < len(window):
        ax.axvline(sx, color="#8aa193", ls=":", lw=0.7, alpha=0.6)
    if 0 <= bx < len(window):
        ax.scatter([bx], [sig.wave.trough_low], s=38, color="#f472b6", zorder=5)
        ax.annotate(
            "破底",
            (bx, sig.wave.trough_low),
            textcoords="offset points",
            xytext=(0, -12),
            ha="center",
            color="#f9a8d4",
            fontsize=8,
        )
    if 0 <= rx < len(window):
        ax.axvline(rx, color="#79c0ff", ls=":", lw=0.8, alpha=0.7)
    if 0 <= ex < len(window):
        ax.axvline(ex, color="#ff9f1a", ls="--", lw=0.9)
        ax.scatter(
            [ex],
            [trade.entry_price],
            s=260,
            facecolors="none",
            edgecolors="#ff9f1a",
            linewidths=2.1,
            marker="o",
            zorder=6,
        )
        ax.annotate(
            "進",
            (ex, trade.entry_price),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            color="#ff9f1a",
            fontsize=8,
            fontweight="bold",
        )
    if 0 <= xx < len(window):
        is_open = trade.exit_reason == "open"
        exit_col = "#79c0ff" if is_open else ("#00c805" if trade.pnl_points > 0 else "#ff5252")
        ax.axvline(xx, color=exit_col, ls=":", lw=0.9)
        ax.scatter(
            [xx],
            [trade.exit_price],
            s=260,
            facecolors="none",
            edgecolors=exit_col,
            linewidths=2.1,
            marker="o",
            zorder=6,
        )
        ax.annotate(
            "估" if is_open else "出",
            (xx, trade.exit_price),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            color=exit_col,
            fontsize=8,
            fontweight="bold",
        )

    et = df.index[trade.entry_idx]
    xt = df.index[trade.exit_idx]
    extra = f"{title_extra}  " if title_extra else ""
    ax.set_title(
        f"#{trade_no}  {extra}{et.strftime('%m-%d %H:%M')} → {xt.strftime('%m-%d %H:%M')}  "
        f"{trade.exit_reason}  {trade.pnl_pct*100:+.2f}%",
        color="#e8f0ea",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=3)
    step = max(1, len(window) // 6)
    ticks = list(range(0, len(window), step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([window.index[i].strftime("%m-%d %H:%M") for i in ticks], color="#8aa193")
    fig.tight_layout(pad=0.45)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=110, facecolor=fig.get_facecolor(), format="png")
    plt.close(fig)
    data = buf.getvalue()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def draw_trade_b64(
    df: pd.DataFrame,
    trade: TradeResult,
    trade_no: int,
    title_extra: str = "",
) -> str:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.png"
        draw_trade_png(df, trade, p, trade_no, title_extra=title_extra)
        return base64.b64encode(p.read_bytes()).decode("ascii")


def _git_branch() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=REPO,
            text=True,
        )
        return out.strip() or "main"
    except Exception:  # noqa: BLE001
        return "main"


def write_view_html(src: Path) -> Path:
    src = src.resolve()
    rel = src.parent.relative_to(REPO).as_posix()
    base = f"https://raw.githubusercontent.com/yubogoodman-droid/NQ/{_git_branch()}/{rel}/"
    text = src.read_text(encoding="utf-8").replace("src='img/", f"src='{base}img/")
    out = src.with_name("view.html")
    out.write_text(text, encoding="utf-8")
    return out


def _fmt_fwd(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value*100:+.2f}%"


def _market_rule(params: ReclaimParams) -> str:
    rule = f"加權近 {params.index_ret_bars} 根報酬 ≥ {params.index_ret_min:.0%}"
    if params.use_relative_strength:
        rule += f" 且 &lt; {INDEX_RET_CEILING:.0%}；個股同期報酬 ≥ 加權（起訖時間須對齊，缺價不進）"
    return rule + "。"


def _pattern_rule(params: ReclaimParams) -> str:
    if not params.tight_pattern:
        return ""
    return (
        f"型態精選：原訊號還須收盤不高於 MA20 至少 {TIGHT_MIN_BELOW} 根，進場時 MA20 高於前一根，"
        f"收盤位置 ≥ {TIGHT_CLOSE_POS:.0%}，陽線實體（收盤 − 開盤）≥ 振幅的 1/3。"
        "無振幅或任一項不符就略過，不追後面的 K。"
    )


def _pattern_counts(params: ReclaimParams, fun: Dict[str, int]) -> str:
    if not params.tight_pattern:
        return ""
    return (
        f"<br/>型態剔除（只計第一項）：盤底太短 {fun.get('short_base', 0)}"
        f" · MA20 未上揚 {fun.get('ma20_not_rising', 0)}"
        f" · 收盤不夠高或無振幅 {fun.get('weak_close', 0)} · 陽線實體不足 {fun.get('small_body', 0)}"
    )


def entry_day_return(hit: TwHit) -> Optional[float]:
    """進場相對上一個有資料交易日末根收盤的漲幅，並非交易所漲停判定。"""
    df, trade = hit.df, hit.trade
    first = df.index.searchsorted(df.index[trade.entry_idx].normalize())
    if first == 0:
        return None
    prev = df["Close"].iat[first - 1]
    return float(trade.entry_price / prev - 1) if prev > 0 else None


def _pattern_tags(hit: TwHit) -> str:
    df, trade = hit.df, hit.trade
    i = trade.entry_idx
    bar = df.iloc[i]
    span = bar["High"] - bar["Low"]
    if span <= 0:
        return ""
    body = (trade.entry_price - bar["Open"]) / span
    pos = (trade.entry_price - bar["Low"]) / span
    tags = (
        f"<span class='tag'>收盤位置 {pos:.1%}</span>"
        f"<span class='tag'>陽線實體 {body:.1%}</span>"
    )
    change = entry_day_return(hit)
    if change is not None and change >= 0.095:
        tags += f"<span class='tag' style='color:#f0c14b'>較前日末根 {change:+.2%}・成交風險</span>"
    return tags


def write_tw_html(
    path: Path,
    hits: List[TwHit],
    universe: List[dict],
    period: str,
    date: str,
    funnel: Optional[Dict[str, int]] = None,
    strict: bool = False,
    params: Optional[ReclaimParams] = None,
) -> Path:
    stats = summarize_hits(hits)
    cards: List[str] = []
    for i, hit in enumerate(hits, 1):
        t = hit.trade
        df = hit.df
        et = df.index[t.entry_idx]
        xt = df.index[t.exit_idx]
        cls = "pnl-win" if t.pnl_points > 0 else ("pnl-flat" if t.pnl_points == 0 else "pnl-loss")
        risk = t.entry_price - t.stop_price
        img_name = f"t{i:02d}_{hit.row['code']}_{et.strftime('%m%d_%H%M')}.png"
        label = f"{hit.row['code']} {hit.row['name']}"
        draw_trade_png(df, t, path.parent / "img" / img_name, i, title_extra=label)
        w = t.signal.wave
        cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div class='card-title'><span class='trade-no'>#{i} · {escape(label)}</span>"
            f"<span class='trade-time'>{escape(et.strftime('%Y-%m-%d %H:%M'))} → {escape(xt.strftime('%m-%d %H:%M'))}</span></div>"
            f"<div class='card-pnl {cls}'>{t.pnl_pct*100:+.2f}%</div>"
            "</header>"
            f"<div class='tags'><span class='tag tag-info'>{escape(hit.row['symbol'])}</span>"
            f"{_pattern_tags(hit) if params and params.tight_pattern else ''}"
            f"<span class='tag'>{escape(t.exit_reason)}</span>"
            f"<span class='tag'>深度 {w.depth_pct*100:.1f}%</span>"
            f"<span class='tag'>下面 {w.bars_below} 根</span>"
            f"<span class='tag'>彈 {t.entry_price / w.trough_low * 100 - 100:.1f}%</span></div>"
            "<pre class='trade-detail'>"
            f"entry {t.entry_price:.2f}  stop {t.stop_price:.2f} (−{risk:.2f})\n"
            f"target {t.target_price:.2f}  exit {t.exit_price:.2f} {t.exit_reason}  {t.pnl_points:+.2f}\n"
            f"破底 {w.trough_low:.2f} @ {df.index[w.trough_idx].strftime('%m-%d %H:%M')}  "
            f"站回 {df.index[w.reclaim_idx].strftime('%m-%d %H:%M')}\n"
            f"MA5 {t.signal.ma5:.2f} / MA10 {t.signal.ma10:.2f} / MA20 {t.signal.ma20:.2f}\n"
            f"fwd +1d {_fmt_fwd(t.fwd_1d)}  +3d {_fmt_fwd(t.fwd_3d)}  +5d {_fmt_fwd(t.fwd_5d)}"
            "</pre>"
            f"<div class='mini-chart'><img src='img/{escape(img_name)}' alt='{escape(label)}' "
            "style='width:100%;display:block;border-radius:10px'/></div>"
            "</article>"
        )

    cutoff = universe[-1]["amount"] / 1e8 if universe else 0
    params = params or loose_params()
    mode = "型態精選" if params.tight_pattern else ("嚴格" if strict else "元晶型")
    fun = funnel or {}
    fwd1 = _fmt_fwd(stats.get("fwd_1d"))
    fwd3 = _fmt_fwd(stats.get("fwd_3d"))
    fwd5 = _fmt_fwd(stats.get("fwd_5d"))
    reasons = stats.get("reasons") or {}
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>台股 1h 破底翻 · {mode}版</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,sans-serif}}
.page{{max-width:560px;margin:0 auto;padding:14px 12px 32px}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
h1{{font-size:18px;margin:0 0 6px}} .muted{{color:#8b949e;font-size:13px;line-height:1.55}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:20px;margin-top:4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px;margin-bottom:14px}}
.card-header{{display:flex;justify-content:space-between;gap:10px}}
.trade-no{{font-weight:700}} .trade-time{{font-size:12px;color:#8b949e}}
.card-pnl{{font-weight:700}} .pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.tags{{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}}
.tag{{font-size:11px;padding:3px 8px;border-radius:999px;border:1px solid #30363d;color:#79c0ff}}
.trade-detail{{background:#0d1117;padding:10px;border-radius:10px;font-size:12px;white-space:pre-wrap}}
.empty{{text-align:center;color:#8b949e;padding:40px 12px;border:1px solid #30363d;border-radius:14px}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>台股 1h 破底翻 · {mode}版 · 成交額前 {len(universe)}</h1>
<p class="muted">{escape(period)} · 基準日 {escape(date)} · {len(universe)} 檔 · 成交額末名約 {cutoff:.1f} 億
<br/>跌破 MA20 後待 6～36 根（不准假站上），深度 ≥ 3.5%，最低點為近 16 根新低，破底與翻上不同根，從低點至少彈 3%，再站回 MA20。
破底後 36 根內第一根收盤 &gt; MA5 / MA10 / MA20 / MA60 且 K 棒收在當根振幅上緣 ≥ 65% 進場（留長上影倒貨棒整波放棄）。
{_market_rule(params)}{_pattern_rule(params)}
回測出場：停損在破底低（最多離進場 5%）、停利 0.8R、或 20 根時間停。加總％是各筆報酬相加，不是組合複利。</p>
<p class="muted">含暖機資料：跌破 {fun.get('cross_below', 0)} → 成波 {fun.get('wave_ok', 0)} → 候選 {fun.get('entry', 0)}
· 太短 {fun.get('too_short', 0)} · 不夠深 {fun.get('shallow', 0)} · 非破底 {fun.get('not_16h_low', 0)}
· 假站過多 {fun.get('too_many_fakes', 0)} · 逾時 {fun.get('timeout', 0)} · 沒站上均線 {fun.get('entry_timeout', 0)}
· 同根錘 {fun.get('same_bar', 0)} · 彈太弱 {fun.get('weak_bounce', 0)} · 壓在 MA60 下 {fun.get('below_trend_ma', 0)} · 長上影 {fun.get('upper_wick', 0)} · 進場價過高 {fun.get('price_cap', 0)}
· 大盤在跌 {fun.get('index_down', 0)} · 對不到加權 {fun.get('index_missing', 0)}
· 加權過熱 {fun.get('index_hot', 0)} · 個股落後 {fun.get('relative_weak', 0)} · 缺基期價 {fun.get('stock_missing', 0)}
{_pattern_counts(params, fun)}
<br/>出場：停利 {reasons.get('target', 0)} · 停損 {reasons.get('stop', 0)} · 時間 {reasons.get('time', 0)} · 未平 {reasons.get('open', 0)}
· 收盤後 +1d {fwd1} · +3d {fwd3} · +5d {fwd5}</p>
<div class="cards">
<div class="card">筆數<b>{stats['count']}</b></div>
<div class="card">總 R（含未平）<b>{stats['total_r']:+.2f}R</b></div>
<div class="card">最大回撤<b>{stats['max_drawdown_r']:.2f}R</b></div>
<div class="card">已平勝率<b>{stats['closed_win_rate']:.1f}%</b></div>
<div class="card">平均<b class="{'pnl-win' if stats['avg_pct']>=0 else 'pnl-loss'}">{stats['avg_pct']*100:+.2f}%</b></div>
<div class="card">標的<b>{len({h.row['code'] for h in hits})}</b></div>
</div>
</section>
{''.join(cards) or "<div class='empty'>這段期間沒有寬鬆版破底翻訊號</div>"}
</div></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def _params_rules_html(
    params: ReclaimParams,
    universe_n: int,
    max_price: Optional[float],
    start: Optional[str],
    end: Optional[str],
    skip_dates: Optional[Sequence[str]],
    date: str,
    strict: bool,
) -> str:
    skip_txt = "、".join(skip_dates) if skip_dates else "無"
    cap = f"收盤價與進場價均須 &lt; {max_price:g}" if max_price else "不限股價"
    mode = "均線多頭排列（--strict）" if strict else "不要求均線多頭排列"
    window = f"{start or '—'} ～ {end or '—'}（含）"
    return f"""
<ol class="rules">
<li><b>週期</b>：Yahoo Finance <code>interval=60m</code> 一小時 K；時區 Asia/Taipei。
<code>_chart_payload_to_df</code> 再套 <code>session_mask</code>：只留 <code>09:00–13:30</code>（含）正規盤，
<code>includePrePost=false</code>，試搓／盤前集合競價不進資料。</li>
<li><b>回測窗</b>：進場日 {window}。休市日 {escape(skip_txt)} 的 K 線先刪掉（不計波段根數），週末本來就沒盤。</li>
<li><b>標的範圍</b>：上市（TWSE MI_INDEX ALLBUT0999）＋上櫃（TPEx 主板報價）四位數字普通股。
基準日 {escape(date)} 先取成交額前 400，再套 {cap}，最後留成交額前 {universe_n}。
進場當根收盤 ≥ 股價上限者再剔除（<code>price_cap</code>）。</li>
<li><b>均線</b>：收盤價簡單移動平均 MA5／MA10／MA20{f"／MA{params.trend_ma}" if params.trend_ma > 0 else ""}（<code>sma</code>）。熱身 <code>max(20, lookback={params.lookback})</code> 根後才開始找跌破。</li>
<li><b>波段起點</b>：前一根 <code>close ≥ MA20</code> 且當根 <code>close &lt; MA20</code>。</li>
<li><b>待在均線下</b>：從跌破根起，<code>close ≤ MA20</code> 計入 <code>bars_below</code>，須 <code>{params.min_below} ≤ bars_below ≤ {params.max_below}</code>。
超過 {params.max_below} 根仍未成波 → timeout。搜尋跨度 <code>max_below + max_fakes = {params.max_below + params.max_fakes}</code>。</li>
<li><b>假站上</b>：<code>max_fakes={params.max_fakes}</code>。未達成波條件就收盤站上 MA20，計一次假站；超過則失敗
（太短／不夠深／非 16 根新低／假站過多）。</li>
<li><b>成波確認</b>：之後第一根 <code>close &gt; MA20</code> 才算站回。同時要
深度 <code>(過程最高 MA20 − 波谷低) / 過程最高 MA20 ≥ {params.min_depth*100:.1f}%</code>，
且波谷低 &lt; 前 {params.lookback} 根最低價（16 根新低；波谷 index &lt; {params.lookback} 直接否決）。</li>
<li><b>破底與翻上不同根</b>：<code>separate_trough={params.separate_trough}</code>，進場根不可等於波谷根（排除單根錘）。</li>
<li><b>進場</b>：站回後、波谷起 {params.entry_window} 根內（含站回根），第一根同時
<code>close &gt; MA5</code> 且 <code>close &gt; MA10</code> 且 <code>close &gt; MA20</code>{f" 且 <code>close &gt; MA{params.trend_ma}</code>（季線級生命線之上，排除空頭段死貓跳）" if params.trend_ma > 0 else ""}。
彈回 <code>close / 波谷低 − 1 ≥ {params.min_bounce*100:.1f}%</code>。{f" 且該根收盤位置 <code>(close − low) / (high − low) ≥ {params.min_close_pos*100:.0f}%</code>（上影線不超過 {100 - params.min_close_pos*100:.0f}%；若第一根留長上影倒貨則整波放棄不追）。" if params.min_close_pos > 0 else ""}
本回測模式：{mode}；<code>require_stack={params.require_stack}</code>
（True 才再要求 MA5&gt;MA10&gt;MA20）。</li>
<li><b>大盤濾網</b>：進場那根要對上加權 <code>{INDEX_SYMBOL}</code> 同一根 1h。
{_market_rule(params)}報酬以兩根收盤價相除減一計算。
對不到同一根，或加權這段在跌，這筆不進。用的是同一根收盤，沒有看到之後的 K。</li>
{f"<li><b>額外篩選</b>：{_pattern_rule(params)}</li>" if params.tight_pattern else ""}
<li><b>進場價</b>：進場那根<strong>收盤價</strong>（<code>Signal.entry_price = close[e]</code>）。</li>
<li><b>停損</b>：先放在波谷低 <code>wave.trough_low</code>。若進場價 − 停損 ≤ 0，改用進場價 × 0.99。
{("若這樣離進場仍超過 %.0f%%，停損改收在進場價下方 %.0f%%（<code>stop_cap</code>）。" % (params.stop_cap*100, params.stop_cap*100)) if params.stop_cap else "不另收緊。"}
進場後每一根先看 <code>low ≤ 停損</code>，打到則以停損價出場（<code>stop</code>）。</li>
<li><b>停利</b>：<code>進場價 + {params.target_r:g} × (進場價 − 停損)</code>（{params.target_r:g}R）。同一根停損沒打到才看
<code>high ≥ 停利</code>，打到則以停利價出場（<code>target</code>）。</li>
<li><b>時間出場</b>：從進場根起最多再看 {params.time_bars} 根。都沒打到停損／停利，出場價＝該根收盤（<code>time</code>）。
若資料已到最後一根且尚未滿 {params.time_bars} 根，以最後收盤標記未平（<code>open</code>）。</li>
<li><b>報酬</b>：<code>pnl_pct = 出場價 / 進場價 − 1</code>。未扣手續費、交易稅、滑價。加總％是各筆相加，不是組合複利。</li>
</ol>
"""


def write_embed_html(
    path: Path,
    hits: List[TwHit],
    universe: List[dict],
    period: str,
    date: str,
    params: ReclaimParams,
    funnel: Optional[Dict[str, int]] = None,
    strict: bool = False,
    start: Optional[str] = None,
    end: Optional[str] = None,
    skip_dates: Optional[Sequence[str]] = None,
    max_price: Optional[float] = None,
) -> Path:
    stats = summarize_hits(hits)
    best_hit = max(hits, key=lambda h: h.trade.pnl_pct) if hits else None
    worst_hit = min(hits, key=lambda h: h.trade.pnl_pct) if hits else None

    def _hit_label(hit: Optional[TwHit]) -> str:
        if hit is None:
            return "—"
        t = hit.trade
        et = hit.df.index[t.entry_idx]
        return (
            f"{hit.row['code']} {hit.row['name']} "
            f"{et.strftime('%Y-%m-%d %H:%M')} {t.pnl_pct*100:+.2f}%"
        )

    cards: List[str] = []
    for i, hit in enumerate(hits, 1):
        t = hit.trade
        df = hit.df
        et = df.index[t.entry_idx]
        xt = df.index[t.exit_idx]
        cls = "pnl-win" if t.pnl_points > 0 else ("pnl-flat" if t.pnl_points == 0 else "pnl-loss")
        risk = t.entry_price - t.stop_price
        label = f"{hit.row['code']} {hit.row['name']}"
        b64 = draw_trade_b64(df, t, i, title_extra=label)
        w = t.signal.wave
        cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div class='card-title'><span class='trade-no'>#{i} · {escape(label)}</span>"
            f"<span class='trade-time'>{escape(et.strftime('%Y-%m-%d %H:%M'))} → {escape(xt.strftime('%m-%d %H:%M'))}</span></div>"
            f"<div class='card-pnl {cls}'>{t.pnl_pct*100:+.2f}%</div>"
            "</header>"
            f"<div class='tags'><span class='tag tag-info'>{escape(hit.row['symbol'])}</span>"
            f"<span class='tag'>{escape(t.exit_reason)}</span>"
            f"<span class='tag'>做多 {t.pnl_r:+.2f}R</span>"
            f"{_pattern_tags(hit) if params.tight_pattern else ''}"
            f"<span class='tag'>深度 {w.depth_pct*100:.1f}%</span>"
            f"<span class='tag'>下面 {w.bars_below} 根</span>"
            f"<span class='tag'>彈 {t.entry_price / w.trough_low * 100 - 100:.1f}%</span></div>"
            "<pre class='trade-detail'>"
            f"entry {t.entry_price:.2f}  stop {t.stop_price:.2f} (−{risk:.2f})\n"
            f"target {t.target_price:.2f}  exit {t.exit_price:.2f} {t.exit_reason}  {t.pnl_points:+.2f}\n"
            f"破底 {w.trough_low:.2f} @ {df.index[w.trough_idx].strftime('%m-%d %H:%M')}  "
            f"站回 {df.index[w.reclaim_idx].strftime('%m-%d %H:%M')}\n"
            f"MA5 {t.signal.ma5:.2f} / MA10 {t.signal.ma10:.2f} / MA20 {t.signal.ma20:.2f}\n"
            f"fwd +1d {_fmt_fwd(t.fwd_1d)}  +3d {_fmt_fwd(t.fwd_3d)}  +5d {_fmt_fwd(t.fwd_5d)}"
            "</pre>"
            f"<div class='mini-chart'><img src='data:image/png;base64,{b64}' alt='{escape(label)}' "
            "style='width:100%;display:block;border-radius:10px'/></div>"
            "</article>"
        )

    cutoff = universe[-1]["amount"] / 1e8 if universe else 0
    mode = "型態精選" if params.tight_pattern else ("嚴格" if strict else "元晶型")
    fun = funnel or {}
    fwd1 = _fmt_fwd(stats.get("fwd_1d"))
    fwd3 = _fmt_fwd(stats.get("fwd_3d"))
    fwd5 = _fmt_fwd(stats.get("fwd_5d"))
    reasons = stats.get("reasons") or {}
    rules = _params_rules_html(
        params, len(universe), max_price, start, end, skip_dates, date, strict
    )
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>台股 1h 破底翻 · {mode}版 · {escape(start or '')}–{escape(end or '')}</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,"Noto Sans TC",sans-serif}}
.page{{max-width:720px;margin:0 auto;padding:14px 12px 32px}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
h1{{font-size:18px;margin:0 0 6px}} h2{{font-size:15px;margin:16px 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.55}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:18px;margin-top:4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px;margin-bottom:14px}}
.card-header{{display:flex;justify-content:space-between;gap:10px}}
.trade-no{{font-weight:700}} .trade-time{{font-size:12px;color:#8b949e;display:block}}
.card-pnl{{font-weight:700}} .pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.tags{{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}}
.tag{{font-size:11px;padding:3px 8px;border-radius:999px;border:1px solid #30363d;color:#79c0ff}}
.trade-detail{{background:#0d1117;padding:10px;border-radius:10px;font-size:12px;white-space:pre-wrap}}
.empty{{text-align:center;color:#8b949e;padding:40px 12px;border:1px solid #30363d;border-radius:14px}}
.rules{{margin:0;padding-left:1.2em;color:#c9d1d9;font-size:13px;line-height:1.65}}
.rules li{{margin-bottom:6px}}
code{{font-size:12px;background:#0d1117;padding:1px 4px;border-radius:4px}}
.note{{margin-top:8px;padding:8px 10px;background:#0d1117;border-radius:8px;color:#f0c14b;font-size:12px}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>台股 1h 破底翻 · {mode}版 · 成交額前 {len(universe)}</h1>
<p class="muted">{escape(period)} · 基準日 {escape(date)} · {len(universe)} 檔 · 成交額末名約 {cutoff:.1f} 億</p>
<h2>觸發規則（對齊 repo 程式，不是口頭版）</h2>
{rules}
<p class="note">報酬未扣手續費與交易稅。圖：橘圈「進」＝進場；綠圈「出」＝獲利出場、紅圈「出」＝虧損出場；藍圈「估」＝未平估值；粉點＝破底；黃／藍／粉／紫線＝MA5／MA10／MA20／MA60；紅點橫線＝停損；綠點橫線＝停利。時間是 K 線標籤，進場在該根收盤。</p>
<h2>回測統計</h2>
<p class="muted">含暖機資料：跌破 {fun.get('cross_below', 0)} → 成波 {fun.get('wave_ok', 0)} → 候選 {fun.get('entry', 0)}
· 太短 {fun.get('too_short', 0)} · 不夠深 {fun.get('shallow', 0)} · 非破底 {fun.get('not_16h_low', 0)}
· 假站過多 {fun.get('too_many_fakes', 0)} · 逾時 {fun.get('timeout', 0)} · 沒站上均線 {fun.get('entry_timeout', 0)}
· 同根錘 {fun.get('same_bar', 0)} · 彈太弱 {fun.get('weak_bounce', 0)} · 壓在 MA60 下 {fun.get('below_trend_ma', 0)} · 長上影 {fun.get('upper_wick', 0)} · 進場價過高 {fun.get('price_cap', 0)}
· 大盤在跌 {fun.get('index_down', 0)} · 對不到加權 {fun.get('index_missing', 0)}
· 加權過熱 {fun.get('index_hot', 0)} · 個股落後 {fun.get('relative_weak', 0)} · 缺基期價 {fun.get('stock_missing', 0)}
{_pattern_counts(params, fun)}
<br/>出場：停利 {reasons.get('target', 0)} · 停損 {reasons.get('stop', 0)} · 時間 {reasons.get('time', 0)} · 未平 {reasons.get('open', 0)}
· 收盤後 +1d {fwd1} · +3d {fwd3} · +5d {fwd5}
<br/>最好一筆：{escape(_hit_label(best_hit))}
<br/>最差一筆：{escape(_hit_label(worst_hit))}</p>
<div class="cards">
<div class="card">訊號數<b>{stats['count']}</b></div>
<div class="card">總 R（含未平）<b>{stats['total_r']:+.2f}R</b></div>
<div class="card">平均 R<b>{stats['avg_r']:+.2f}R</b></div>
<div class="card">最大回撤<b>{stats['max_drawdown_r']:.2f}R</b></div>
<div class="card">勝率<b>{stats['win_rate']:.1f}%</b></div>
<div class="card">已平勝率<b>{stats['closed_win_rate']:.1f}%</b></div>
<div class="card">平均<b class="{'pnl-win' if stats['avg_pct']>=0 else 'pnl-loss'}">{stats['avg_pct']*100:+.2f}%</b></div>
<div class="card">中位數<b class="{'pnl-win' if stats['median_pct']>=0 else 'pnl-loss'}">{stats['median_pct']*100:+.2f}%</b></div>
<div class="card">最好<b class="pnl-win">{stats['best_pct']*100:+.2f}%</b></div>
<div class="card">最差<b class="pnl-loss">{stats['worst_pct']*100:+.2f}%</b></div>
<div class="card">標的<b>{len({h.row['code'] for h in hits})}</b></div>
</div>
<p class="muted">每筆初始風險為 1R；依出場或期末估值的 K 線時間合併累加，計算峰谷回撤。不是投資組合逐時淨值回撤。
另試算同一根 K 的進場訊號均分 1R：總計 {stats['shared_total_r']:+.2f}R，最大回撤 {stats['shared_drawdown_r']:.2f}R。這不是全帳戶風險上限。</p>
</section>
{''.join(cards) or "<div class='empty'>這段期間沒有破底翻訊號</div>"}
</div></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------


def scan_symbol(
    row: dict,
    range_: str,
    params: ReclaimParams,
    days: int,
    funnel: Optional[Dict[str, int]] = None,
    max_price: Optional[float] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    skip_dates: Optional[Sequence[str]] = None,
    index_returns: Optional[Dict[pd.Timestamp, float]] = None,
    index_starts: Optional[Dict[pd.Timestamp, pd.Timestamp]] = None,
) -> tuple[List[TwHit], dict]:
    meta = {**row, "bars": 0, "error": "", "n_sig": 0, "n_trade": 0}
    try:
        df = fetch_yahoo_1h(row["symbol"], range_)
    except Exception as exc:  # noqa: BLE001
        meta["error"] = str(exc)[:80]
        return [], meta
    df = backtest_bars(df, end, skip_dates)
    meta["bars"] = int(len(df))
    if len(df) < 40:
        meta["error"] = "too_few_bars"
        return [], meta
    local_fun: Dict[str, int] = {}
    sigs = detect_signals(df, params, funnel=local_fun)
    if funnel is not None:
        for k, v in local_fun.items():
            funnel[k] = funnel.get(k, 0) + v
    sigs = filter_entry_window(df, sigs, days)
    if start or end or skip_dates:
        sigs = filter_entry_range(df, sigs, start=start, end=end, skip_dates=skip_dates)
    if max_price is not None:
        n_hi = sum(1 for s in sigs if s.entry_price >= max_price)
        if n_hi and funnel is not None:
            funnel["price_cap"] = funnel.get("price_cap", 0) + n_hi
        sigs = [s for s in sigs if s.entry_price < max_price]
    if params.index_ret_bars > 0:
        if index_returns is None or (params.use_relative_strength and index_starts is None):
            raise ValueError("缺少加權指數資料，無法套用大盤濾網")
        sigs = filter_index_return(
            df, sigs, index_returns, params.index_ret_min, funnel=funnel,
            comparison_starts=index_starts if params.use_relative_strength else None,
        )
    if params.tight_pattern:
        kept = []
        for sig in sigs:
            reason = pattern_rejection(df, sig)
            if reason is None:
                kept.append(sig)
            elif funnel is not None:
                funnel[reason] = funnel.get(reason, 0) + 1
        sigs = kept
    trades = simulate(df, sigs, params)
    meta["n_sig"] = len(sigs)
    meta["n_trade"] = len(trades)
    return [TwHit(row, t, df) for t in trades], meta


def dump_hits_json(path: Path, hits: List[TwHit], stats: dict, funnel: dict, extra: dict) -> Path:
    rows = []
    for hit in hits:
        t = hit.trade
        df = hit.df
        w = t.signal.wave
        rows.append(
            {
                "code": hit.row["code"],
                "name": hit.row["name"],
                "symbol": hit.row["symbol"],
                "entry_time": str(df.index[t.entry_idx]),
                "exit_time": str(df.index[t.exit_idx]),
                "entry": t.entry_price,
                "exit": t.exit_price,
                "stop": t.stop_price,
                "target": t.target_price,
                "pnl": t.pnl_points,
                "pnl_pct": t.pnl_pct,
                "pnl_r": t.pnl_r,
                "direction": "long",
                "reason": t.exit_reason,
                "depth_pct": w.depth_pct,
                "trough": w.trough_low,
                "trough_time": str(df.index[w.trough_idx]),
                "reclaim_time": str(df.index[w.reclaim_idx]),
                "fake_stands": w.fake_stands,
                "bars_below": w.bars_below,
                "bounce_pct": (t.entry_price / w.trough_low - 1.0) if w.trough_low else None,
                "fwd_1d": t.fwd_1d,
                "fwd_3d": t.fwd_3d,
                "fwd_5d": t.fwd_5d,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"stats": stats, "funnel": funnel, "extra": extra, "hits": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="台股成交額前 100 · 1h 破底翻回測")
    p.add_argument("--date", default="", help="YYYYMMDD，預設上一個交易日")
    p.add_argument("--limit", type=int, default=100, help="成交額前 N；預設 100；0 = 不限成交額")
    p.add_argument("--pool", type=int, default=400, help="先取成交額前 N 再套股價過濾")
    p.add_argument("--max-price", type=float, default=1000, help="股價達此值以上剔除，預設 1000；0 不過濾")
    p.add_argument("--days", type=int, default=14, help="只統計進場落在最近 N 日的訊號；有 --start/--end 時忽略")
    p.add_argument("--start", default="", help="進場日起 YYYY-MM-DD（含）")
    p.add_argument("--end", default="", help="回測截止日 YYYY-MM-DD（含），未平以當時最後收盤估值")
    p.add_argument("--skip-dates", default="", help="休市日 YYYY-MM-DD，逗號分隔")
    p.add_argument("--range", dest="range_", default="2mo", help="Yahoo 1h 下載區間")
    p.add_argument("--sleep", type=float, default=0.18)
    p.add_argument("--strict", action="store_true", help="不准假站上，進場要 MA5>MA10>MA20")
    p.add_argument("--relative-strength", action="store_true", help="加權近 5 根漲幅低於 5%% 且個股同期不弱於加權")
    p.add_argument("--tight-pattern", action="store_true", help="含相對強度，再要求盤底 ≥ 10 根、MA20 上揚、陽線實體 ≥ 1/3、收盤位置 ≥ 90%%")
    p.add_argument("--pages", action="store_true")
    p.add_argument("--embed", action="store_true", help="單一 HTML 內嵌 K 線圖")
    p.add_argument("--html", default="")
    p.add_argument("--json", dest="json_path", default="")
    args = p.parse_args(argv)

    params = (strict_params if args.strict else loose_params)(
        relative_strength=args.relative_strength, tight_pattern=args.tight_pattern
    )
    date = resolve_twse_date(args.date or last_tw_session_yyyymmdd())
    pool = 0 if args.limit <= 0 else max(args.limit, args.pool if args.max_price else args.limit)
    start = args.start.strip() or None
    end = args.end.strip() or None
    skip_dates = [x.strip() for x in args.skip_dates.split(",") if x.strip()]
    days = 0 if (start or end) else args.days
    print(
        f"universe date={date} limit={args.limit} days={days} start={start} end={end} "
        f"skip={skip_dates} range={args.range_} strict={args.strict} max_price={args.max_price}"
    )
    raw = fetch_top_turnover(date, pool)
    # 預設刪 1000 以上（含 1000）。共用 helper 是「> 才刪」，所以 cap 往下壓一點。
    price_cap = None if args.max_price is None or args.max_price <= 0 else float(args.max_price)
    helper_cap = None if price_cap is None else price_cap - 1e-9
    universe, dropped = filter_by_max_price(raw, helper_cap, args.limit)
    args.max_price = price_cap
    if dropped:
        print(
            "drop price>="
            + str(args.max_price)
            + ": "
            + ", ".join(f"{r['code']} {r['close']}" for r in dropped[:12])
            + (" …" if len(dropped) > 12 else "")
        )
    if not universe:
        print("no universe", file=sys.stderr)
        return 1
    index_returns: Optional[Dict[pd.Timestamp, float]] = None
    index_starts = None
    if params.index_ret_bars > 0:
        index_df = backtest_bars(fetch_yahoo_1h(INDEX_SYMBOL, args.range_), end, skip_dates)
        index_returns = index_return_map(index_df, params.index_ret_bars)
        if params.use_relative_strength:
            times = index_df.index
            index_starts = dict(zip(times[params.index_ret_bars:], times))
        if len(index_returns) < params.index_ret_bars:
            print(f"index {INDEX_SYMBOL} too short", file=sys.stderr)
            return 1
        print(f"index {INDEX_SYMBOL} bars={len(index_df)} ret{params.index_ret_bars}>={params.index_ret_min:g}")
    print(
        f"keep {len(universe)}  {universe[0]['code']} {universe[0]['name']} "
        f"{universe[0]['amount']/1e8:.1f}億 / {universe[0]['close']} · "
        f"末 {universe[-1]['code']} {universe[-1]['amount']/1e8:.1f}億 / {universe[-1]['close']}"
    )

    hits: List[TwHit] = []
    funnel: Dict[str, int] = {}
    errors = 0
    scanned = 0
    for i, row in enumerate(universe, 1):
        stock_hits, meta = scan_symbol(
            row,
            args.range_,
            params,
            days,
            funnel=funnel,
            max_price=price_cap,
            start=start,
            end=end,
            skip_dates=skip_dates,
            index_returns=index_returns,
            index_starts=index_starts,
        )
        scanned += 1
        if meta["error"]:
            errors += 1
        hits.extend(stock_hits)
        flag = f" trades={meta['n_trade']}" if meta["n_trade"] else ""
        err = f" {meta['error']}" if meta["error"] else ""
        print(f"[{i:3d}/{len(universe)}] {row['symbol']} {row['name']} bars={meta['bars']}{flag}{err}")
        time.sleep(max(0.05, args.sleep))

    hits.sort(key=lambda h: h.df.index[h.trade.entry_idx])
    stats = summarize_hits(hits)
    print(
        f"done scanned={scanned} errors={errors} trades={stats['count']} "
        f"WR={stats['win_rate']:.1f}% pnl%={stats['total_pct']*100:+.2f} "
        f"R={stats['total_r']:+.2f} DD={stats['max_drawdown_r']:.2f}R funnel={funnel}"
    )
    for i, hit in enumerate(hits, 1):
        t = hit.trade
        ts = hit.df.index[t.entry_idx]
        print(
            f"  [{i}] {hit.row['code']} {hit.row['name']} {ts.strftime('%m-%d %H:%M')} "
            f"{t.exit_reason} {t.pnl_pct*100:+.2f}%"
        )

    extra = {
        "date": date,
        "days": days,
        "start": start,
        "end": end,
        "skip_dates": skip_dates,
        "strict": args.strict,
        "relative_strength": params.use_relative_strength,
        "tight_pattern": params.tight_pattern,
        "index_ret_ceiling": INDEX_RET_CEILING if params.use_relative_strength else None,
        "range": args.range_,
        "limit": args.limit,
        "max_price": args.max_price,
        "generated": datetime.now(TPE).isoformat(timespec="seconds"),
    }
    html_path = Path(args.html).resolve() if args.html else None
    if html_path is None and args.pages:
        html_path = PAGES
    if html_path:
        if start or end:
            period_label = f"{start or '—'}～{end or '—'} · Yahoo {args.range_} 1h"
        else:
            period_label = f"{days}d · Yahoo {args.range_} 1h"
        if skip_dates:
            period_label += " · 略過 " + ",".join(skip_dates)
        if args.max_price is not None:
            period_label += f" · 股價<{args.max_price:g}"
        if args.embed:
            out = write_embed_html(
                html_path,
                hits,
                universe,
                period_label,
                date,
                params,
                funnel=funnel,
                strict=args.strict,
                start=start,
                end=end,
                skip_dates=skip_dates,
                max_price=args.max_price,
            )
        else:
            out = write_tw_html(html_path, hits, universe, period_label, date, funnel=funnel, strict=args.strict, params=params)
            write_view_html(out)
        print(f"html={out}")
    json_path = Path(args.json_path).resolve() if args.json_path else None
    if json_path is None and html_path:
        json_path = html_path.with_name("hits.json")
    if json_path:
        dump_hits_json(json_path, hits, stats, funnel, extra)
        print(f"json={json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
