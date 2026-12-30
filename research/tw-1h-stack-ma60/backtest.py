#!/usr/bin/env python3
"""事件回測：訊號用已收盤 K，下一根開盤進場。純研究，不含下單。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from strategy import add_indicators, detect_signals, next_session_close_idx

# 台股現股當沖以外的一般來回成本（未打折牌告）。
FEE_RATE = 0.001425  # 買賣各一次
TAX_RATE = 0.003  # 賣出證交稅
SLIPPAGE = 0.001  # 買賣各一次，熱門股合理滑價


def buy_fill(price: float) -> float:
    return float(price) * (1.0 + SLIPPAGE)


def sell_fill(price: float) -> float:
    return float(price) * (1.0 - SLIPPAGE)


def net_return(entry_raw: float, exit_raw: float) -> tuple[float, float]:
    """回傳 (毛報酬, 淨報酬)。毛報酬用未滑價進出場價。"""
    if entry_raw <= 0:
        return 0.0, 0.0
    gross = exit_raw / entry_raw - 1.0
    buy = buy_fill(entry_raw)
    sell = sell_fill(exit_raw)
    buy_cost = buy * (1.0 + FEE_RATE)
    sell_proceeds = sell * (1.0 - FEE_RATE - TAX_RATE)
    net = sell_proceeds / buy_cost - 1.0
    return float(gross), float(net)


@dataclass
class Trade:
    code: str
    name: str
    symbol: str
    signal_time: str
    entry_time: str
    exit_time: str
    entry_idx: int
    exit_idx: int
    signal_close: float
    entry_raw: float
    exit_raw: float
    gross: float
    net: float
    bars_held: int
    exit_reason: str
    hour: int
    ext_ma60: float
    vol_ratio: float
    close_pos: float
    ma60_slope: float
    bars_below_ma60: float
    index_above_ma20: Optional[bool]
    index_ret5: Optional[float]
    month: str
    split: str


FilterFn = Callable[[dict], bool]


def original_filter(_feat: dict) -> bool:
    return True


def _index_features(index_df: pd.DataFrame) -> pd.DataFrame:
    idx = add_indicators(index_df)
    close = idx["Close"]
    idx["index_ret5"] = close / close.shift(5) - 1.0
    idx["index_above_ma20"] = idx["Close"] > idx["ma20"]
    idx["index_above_ma60"] = idx["Close"] > idx["ma60"]
    return idx


def _align_index(index_feat: pd.DataFrame, ts: pd.Timestamp) -> tuple[Optional[bool], Optional[float], Optional[bool]]:
    if ts in index_feat.index:
        row = index_feat.loc[ts]
    else:
        # 對不到同一根就不進優化濾網；原版不依賴大盤。
        return None, None, None
    above20 = bool(row["index_above_ma20"]) if pd.notna(row["index_above_ma20"]) else None
    above60 = bool(row["index_above_ma60"]) if pd.notna(row["index_above_ma60"]) else None
    ret5 = float(row["index_ret5"]) if pd.notna(row["index_ret5"]) else None
    return above20, ret5, above60


def simulate_symbol(
    row: dict,
    df: pd.DataFrame,
    index_feat: pd.DataFrame,
    *,
    start: str,
    end: str,
    split_of,
    filter_fn: FilterFn = original_filter,
    exit_mode: str = "hold_5d",
    stop_pct: Optional[float] = None,
    target_pct: Optional[float] = None,
    time_bars: Optional[int] = None,
    trail_ma: Optional[int] = None,
    one_position: bool = True,
    allowed_day=None,
) -> list[Trade]:
    if df is None or len(df) < 62:
        return []
    feat = add_indicators(df)
    signals = detect_signals(df)
    trades: list[Trade] = []
    busy_until = -1
    start_d = pd.Timestamp(start).date()
    end_d = pd.Timestamp(end).date()
    opens = feat["Open"].to_numpy(float)
    highs = feat["High"].to_numpy(float)
    lows = feat["Low"].to_numpy(float)
    closes = feat["Close"].to_numpy(float)
    index = feat.index

    for sig in signals:
        i = sig.idx
        ts = index[i]
        day = ts.date()
        if day < start_d or day > end_d:
            continue
        if allowed_day is not None and not allowed_day(day):
            continue
        if one_position and i <= busy_until:
            continue
        if i + 1 >= len(feat):
            continue
        # 下一根必須仍在回測截止日內，否則無法成交。
        entry_i = i + 1
        entry_ts = index[entry_i]
        if entry_ts.date() > end_d:
            continue
        entry_raw = float(opens[entry_i])
        if not np.isfinite(entry_raw) or entry_raw <= 0:
            continue
        # 漲停附近開盤視為買不到。
        prev_close = float(closes[i])
        if prev_close > 0 and entry_raw >= prev_close * 1.095:
            continue
        if entry_raw >= 1000:
            continue

        above20, ret5, above60 = _align_index(index_feat, ts)
        feature = {
            "hour": int(ts.hour),
            "minute": int(ts.minute),
            "ext_ma60": float(feat["ext_ma60"].iloc[i]) if pd.notna(feat["ext_ma60"].iloc[i]) else np.nan,
            "vol_ratio": float(feat["vol_ratio"].iloc[i]) if pd.notna(feat["vol_ratio"].iloc[i]) else np.nan,
            "close_pos": float(feat["close_pos"].iloc[i]) if pd.notna(feat["close_pos"].iloc[i]) else np.nan,
            "ma60_slope": float(feat["ma60_slope"].iloc[i]) if pd.notna(feat["ma60_slope"].iloc[i]) else np.nan,
            "bars_below_ma60": float(feat["bars_below_ma60"].iloc[i]),
            "index_above_ma20": above20,
            "index_above_ma60": above60,
            "index_ret5": ret5,
            "signal_close": float(sig.close),
            "volume": float(feat["Volume"].iloc[i]),
        }
        if not filter_fn(feature):
            continue

        exit_i, exit_raw, reason = _resolve_exit(
            feat,
            entry_i,
            entry_raw,
            exit_mode=exit_mode,
            stop_pct=stop_pct,
            target_pct=target_pct,
            time_bars=time_bars,
            trail_ma=trail_ma,
            end_d=end_d,
        )
        if exit_i is None or exit_raw is None:
            continue
        gross, net = net_return(entry_raw, float(exit_raw))
        trade = Trade(
            code=row["code"],
            name=row.get("name") or "",
            symbol=row["symbol"],
            signal_time=str(ts),
            entry_time=str(entry_ts),
            exit_time=str(index[exit_i]),
            entry_idx=entry_i,
            exit_idx=exit_i,
            signal_close=float(sig.close),
            entry_raw=entry_raw,
            exit_raw=float(exit_raw),
            gross=gross,
            net=net,
            bars_held=int(exit_i - entry_i + 1),
            exit_reason=reason,
            hour=int(ts.hour),
            ext_ma60=feature["ext_ma60"] if np.isfinite(feature["ext_ma60"]) else 0.0,
            vol_ratio=feature["vol_ratio"] if np.isfinite(feature["vol_ratio"]) else 0.0,
            close_pos=feature["close_pos"] if np.isfinite(feature["close_pos"]) else 0.0,
            ma60_slope=feature["ma60_slope"] if np.isfinite(feature["ma60_slope"]) else 0.0,
            bars_below_ma60=feature["bars_below_ma60"],
            index_above_ma20=above20,
            index_ret5=ret5,
            month=ts.strftime("%Y-%m"),
            split=split_of(day),
        )
        trades.append(trade)
        busy_until = exit_i
    return trades


def _resolve_exit(
    feat: pd.DataFrame,
    entry_i: int,
    entry_raw: float,
    *,
    exit_mode: str,
    stop_pct: Optional[float],
    target_pct: Optional[float],
    time_bars: Optional[int],
    trail_ma: Optional[int],
    end_d,
) -> tuple[Optional[int], Optional[float], str]:
    index = feat.index
    n = len(feat)
    last_allowed = n - 1
    while last_allowed >= entry_i and index[last_allowed].date() > end_d:
        last_allowed -= 1
    if last_allowed < entry_i:
        return None, None, "none"

    stop = entry_raw * (1.0 - stop_pct) if stop_pct else None
    target = entry_raw * (1.0 + target_pct) if target_pct else None

    if exit_mode == "hold_5d":
        j = next_session_close_idx(index, entry_i, 5)
        if j is None or j > last_allowed:
            # 資料尾端未滿 5 日：以截止日最後收盤估值，標記 open。
            return last_allowed, float(feat["Close"].iloc[last_allowed]), "open"
        return j, float(feat["Close"].iloc[j]), "time"

    max_i = last_allowed
    if time_bars is not None:
        max_i = min(last_allowed, entry_i + time_bars - 1)

    for j in range(entry_i, max_i + 1):
        low = float(feat["Low"].iloc[j])
        high = float(feat["High"].iloc[j])
        close = float(feat["Close"].iloc[j])
        # 同一根先看停損（保守）。
        if stop is not None and low <= stop:
            fill = min(float(feat["Open"].iloc[j]), stop) if j > entry_i else stop
            # 進場當根若開盤已低於停損，以開盤出場。
            if j == entry_i and float(feat["Open"].iloc[j]) <= stop:
                fill = float(feat["Open"].iloc[j])
            elif j > entry_i and float(feat["Open"].iloc[j]) <= stop:
                fill = float(feat["Open"].iloc[j])
            else:
                fill = stop
            return j, float(fill), "stop"
        if target is not None and high >= target:
            if j > entry_i and float(feat["Open"].iloc[j]) >= target:
                fill = float(feat["Open"].iloc[j])
            else:
                fill = target
            return j, float(fill), "target"
        if trail_ma:
            ma = feat[f"ma{trail_ma}"].iloc[j]
            if pd.notna(ma) and close < float(ma) and j > entry_i:
                return j, close, "trail"
    reason = "time" if max_i < last_allowed or (time_bars is not None and entry_i + time_bars - 1 <= last_allowed) else "open"
    if time_bars is not None and entry_i + time_bars - 1 > last_allowed:
        reason = "open"
    return max_i, float(feat["Close"].iloc[max_i]), reason


def trades_to_frame(trades: list[Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([asdict(t) for t in trades])
