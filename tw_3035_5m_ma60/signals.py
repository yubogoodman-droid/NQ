"""原版訊號：已收盤 5 分 K，MA5>MA10>MA20 且收盤向上穿越 MA60。"""

from __future__ import annotations

import pandas as pd

from .config import SESSION_END, SESSION_START


def session_filter(df: pd.DataFrame) -> pd.DataFrame:
    t = df.index.time
    return df[(t >= SESSION_START) & (t < SESSION_END)].copy()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    o = session_filter(df)
    close = o["Close"]
    for n in (5, 10, 20, 60):
        o[f"MA{n}"] = close.rolling(n, min_periods=n).mean()
    o["MA60_slope6"] = o["MA60"] - o["MA60"].shift(6)
    o["MA60_slope6_pct"] = o["MA60_slope6"] / o["MA60"]
    o["stack_spread"] = (o["MA5"] - o["MA20"]) / close
    o["break_pct"] = (close - o["MA60"]) / close
    vol = o["Volume"].mask(o["Volume"] <= 0)
    o["vol_ma20"] = vol.rolling(20, min_periods=5).mean()
    o["vol_ratio"] = o["Volume"] / o["vol_ma20"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            o["High"] - o["Low"],
            (o["High"] - prev_close).abs(),
            (o["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    o["ATR14"] = tr.rolling(14, min_periods=14).mean()
    o["ATR_pct"] = o["ATR14"] / close
    # 原版：前一根收盤仍在 MA60 下或等於，本根收盤站上，且短均多頭排列
    o["sig"] = (
        (o["MA5"] > o["MA10"])
        & (o["MA10"] > o["MA20"])
        & (o["Close"].shift(1) <= o["MA60"].shift(1))
        & (o["Close"] > o["MA60"])
        & o["MA60"].notna()
        & o["MA20"].notna()
    )
    o["cross_ma60"] = (o["Close"].shift(1) <= o["MA60"].shift(1)) & (o["Close"] > o["MA60"]) & o["MA60"].notna()
    return o


def original_signal_mask(df: pd.DataFrame) -> pd.Series:
    o = add_indicators(df) if "sig" not in df.columns else df
    return o["sig"].fillna(False)


def daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(df.index.date)
    daily = pd.DataFrame(
        {
            "Open": g["Open"].first(),
            "High": g["High"].max(),
            "Low": g["Low"].min(),
            "Close": g["Close"].last(),
            "Volume": g["Volume"].sum(),
        }
    )
    daily.index = pd.to_datetime(daily.index)
    daily["MA20"] = daily["Close"].rolling(20, min_periods=20).mean()
    daily["ret1"] = daily["Close"].pct_change()
    return daily
