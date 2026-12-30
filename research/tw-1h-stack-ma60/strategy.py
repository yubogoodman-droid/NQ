#!/usr/bin/env python3
"""原版 tw-1h-stack-ma60 訊號：已收盤 1h，MA5>MA10>MA20 且本根才站上 MA60。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


def sma(values: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=float)
    if n <= 0 or len(values) < n:
        return out
    c = np.cumsum(np.asarray(values, dtype=float))
    out[n - 1] = c[n - 1] / n
    if len(values) > n:
        out[n:] = (c[n:] - c[:-n]) / n
    return out


@dataclass(frozen=True)
class Signal:
    idx: int
    close: float
    ma5: float
    ma10: float
    ma20: float
    ma60: float


def stacked_at(i: int, ma5: np.ndarray, ma10: np.ndarray, ma20: np.ndarray) -> bool:
    if i < 0 or i >= len(ma5):
        return False
    vals = (ma5[i], ma10[i], ma20[i])
    if np.isnan(vals).any():
        return False
    return bool(ma5[i] > ma10[i] > ma20[i])


def above_ma60_at(i: int, close: np.ndarray, ma60: np.ndarray) -> bool:
    if i < 0 or i >= len(close):
        return False
    if np.isnan(close[i]) or np.isnan(ma60[i]):
        return False
    return bool(close[i] > ma60[i])


def detect_signals(df: pd.DataFrame) -> List[Signal]:
    """本根多頭排列且站上 MA60，上一根收盤還沒站上 MA60。"""
    if df is None or len(df) < 61:
        return []
    close = df["Close"].to_numpy(float)
    ma5 = sma(close, 5)
    ma10 = sma(close, 10)
    ma20 = sma(close, 20)
    ma60 = sma(close, 60)
    out: List[Signal] = []
    for i in range(1, len(close)):
        if (
            stacked_at(i, ma5, ma10, ma20)
            and above_ma60_at(i, close, ma60)
            and not above_ma60_at(i - 1, close, ma60)
        ):
            out.append(
                Signal(
                    idx=i,
                    close=float(close[i]),
                    ma5=float(ma5[i]),
                    ma10=float(ma10[i]),
                    ma20=float(ma20[i]),
                    ma60=float(ma60[i]),
                )
            )
    return out


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"].to_numpy(float)
    high = out["High"].to_numpy(float)
    low = out["Low"].to_numpy(float)
    vol = out["Volume"].to_numpy(float) if "Volume" in out.columns else np.zeros(len(out))
    out["ma5"] = sma(close, 5)
    out["ma10"] = sma(close, 10)
    out["ma20"] = sma(close, 20)
    out["ma60"] = sma(close, 60)
    prev_close = np.roll(close, 1)
    prev_close[0] = np.nan
    tr = np.nanmax(
        np.vstack(
            [
                high - low,
                np.abs(high - prev_close),
                np.abs(low - prev_close),
            ]
        ),
        axis=0,
    )
    out["atr14"] = sma(tr, 14)
    vol_ma = sma(vol, 20)
    out["vol_ma20"] = vol_ma
    out["vol_ratio"] = np.where(vol_ma > 0, vol / vol_ma, np.nan)
    rng = high - low
    out["close_pos"] = np.divide(close - low, rng, out=np.full(len(close), np.nan), where=rng > 0)
    out["ext_ma60"] = np.divide(close, out["ma60"].to_numpy(float), out=np.full(len(close), np.nan), where=out["ma60"].to_numpy(float) > 0) - 1.0
    out["ma60_slope"] = out["ma60"] / out["ma60"].shift(5) - 1.0
    below = (out["Close"] <= out["ma60"]).astype(float)
    # 本根之前連續未站上 MA60 的根數（不含本根）。
    run = np.zeros(len(out), dtype=float)
    c = 0.0
    below_np = below.to_numpy(float)
    for i in range(len(out)):
        run[i] = c
        if np.isnan(out["ma60"].iloc[i]):
            c = 0.0
        elif below_np[i] > 0:
            c += 1.0
        else:
            c = 0.0
    out["bars_below_ma60"] = run
    return out


def session_close_indices(index: pd.DatetimeIndex) -> List[int]:
    last: dict = {}
    for i, ts in enumerate(index):
        last[ts.date()] = i
    return [last[d] for d in sorted(last)]


def next_session_close_idx(index: pd.DatetimeIndex, entry_idx: int, sessions: int) -> Optional[int]:
    ends = session_close_indices(index)
    entry_date = index[entry_idx].date()
    later = [i for i in ends if index[i].date() > entry_date]
    if len(later) < sessions:
        return None
    return later[sessions - 1]
