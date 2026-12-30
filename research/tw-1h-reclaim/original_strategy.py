#!/usr/bin/env python3
"""原版「台股 1h 破底翻（寬鬆版）」訊號與出場。

規則逐條對齊附件 `tw_1h_reclaim.py`（watch 腳本呼叫同一套 `detect_signals`）：

- 1h 收盤從 MA20 上方跌到下方，開始算一波。
- 在 MA20 下面待 4～36 根；中間允許 1～2 根假站上。
- 之後要再有一根收盤站回 MA20，這波才算數。
- 相對過程中最高 MA20，最低點深度 ≥ 1.8%。
- 最低點必須是近 16 根新低。
- 破底之後 36 根內，第一根收盤同時 > MA5、MA10、MA20 進場。
- 進場價 = 該根收盤。停損 = 破底低點；停利 = 2R；否則最多再看 20 根，以收盤出場。
- 同一根先判停損，再判停利。

本檔只做訊號與模擬，不含任何下單。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ReclaimParams:
    min_below: int = 4
    max_below: int = 36
    max_fakes: int = 2
    min_depth: float = 0.018
    lookback: int = 16
    entry_window: int = 36
    require_stack: bool = False
    target_r: float = 2.0
    time_bars: int = 20
    stop_cap: Optional[float] = None


def loose_params(**overrides) -> ReclaimParams:
    return ReclaimParams(**overrides)


def strict_params(**overrides) -> ReclaimParams:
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
    """依寬鬆版規則抓 1h 破底翻進場點。只使用已收盤 K，不用未來資料。"""
    p = params or loose_params()
    fun = funnel if funnel is not None else {}

    def bump(key: str) -> None:
        fun[key] = fun.get(key, 0) + 1

    close = df["Close"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    ma5 = sma(close, 5)
    ma10 = sma(close, 10)
    ma20 = sma(close, 20)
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
        if lo <= hi:
            for e in range(lo, hi + 1):
                if np.isnan(ma5[e]) or np.isnan(ma10[e]) or np.isnan(ma20[e]):
                    continue
                stacked = (not p.require_stack) or (ma5[e] > ma10[e] > ma20[e])
                if close[e] > ma5[e] and close[e] > ma10[e] and close[e] > ma20[e] and stacked:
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
                    break
        if not found:
            bump("entry_timeout")
        i = confirmed.reclaim_idx + 1

    return signals


def simulate(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    params: Optional[ReclaimParams] = None,
) -> List[TradeResult]:
    """原版出場：停在破底低、2R、或 20 根時間停。同一根先停損再停利。"""
    p = params or loose_params()
    close = df["Close"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    high = df["High"].to_numpy(float)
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
            )
        )
    return trades
