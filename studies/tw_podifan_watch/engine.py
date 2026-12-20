#!/usr/bin/env python3
"""台股破底翻回測引擎：對齊 core.py、已收盤 K、無未來函數、真實成本。

純訊號分析，不含任何下單或券商 API。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from core import HOLD, scan_one

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "tw_podifan_watch"

COMMISSION = 0.001425  # 手續費，買賣各一次
TAX = 0.003  # 證交稅，賣出
SLIPPAGE = 0.001  # 滑價，買賣各一次（熱門股合理假設）

SESSION_HOURS = (9, 10, 11, 12, 13)


@dataclass(frozen=True)
class CostModel:
    commission: float = COMMISSION
    tax: float = TAX
    slippage: float = SLIPPAGE

    def net_return(self, entry_px: float, exit_px: float) -> tuple[float, float]:
        """回傳 (毛報酬, 淨報酬)。進出場價先加滑價，再扣手續費與賣出證交稅。"""
        buy = entry_px * (1.0 + self.slippage)
        sell = exit_px * (1.0 - self.slippage)
        buy_cash = buy * (1.0 + self.commission)
        sell_cash = sell * (1.0 - self.commission - self.tax)
        gross = exit_px / entry_px - 1.0
        net = sell_cash / buy_cash - 1.0
        return gross, net


def load_universe_index() -> dict[str, list[str]]:
    path = DATA / "universe_index.json"
    return json.loads(path.read_text())


def month_universe_map(universe_index: dict[str, list[str]]) -> dict[str, set[str]]:
    """月份 YYYY-MM -> 該月可交易代碼（用上個月月底排名）。"""
    months = sorted(universe_index)
    out: dict[str, set[str]] = {}
    for asof in months:
        # asof 是某月最後交易日，供「下一個月」使用
        y, m, _ = asof.split("-")
        year, month = int(y), int(m)
        if month == 12:
            nxt = f"{year + 1}-01"
        else:
            nxt = f"{year}-{month + 1:02d}"
        out[nxt] = set(universe_index[asof])
    return out


def in_universe(code: str, ts: pd.Timestamp, umap: dict[str, set[str]]) -> bool:
    key = pd.Timestamp(ts).strftime("%Y-%m")
    members = umap.get(key)
    return bool(members) and code in members


def load_daily(code: str) -> pd.DataFrame:
    path = DATA / "daily" / f"{code}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["date"])
    if df.empty:
        return df
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("date")
    df = df.drop_duplicates("date", keep="last")
    return df.reset_index(drop=True)


def load_hourly(symbol: str) -> pd.DataFrame:
    path = DATA / "hourly" / f"{symbol.replace('.', '_')}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["datetime"])
    if df.empty:
        return df
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime")
    df = df.drop_duplicates("datetime", keep="last")
    minutes = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    df = df[(minutes >= 9 * 60) & (minutes <= 13 * 60 + 30)]
    df = df[df["datetime"].dt.hour.isin(SESSION_HOURS)]
    return df.reset_index(drop=True)


def load_index_daily() -> pd.DataFrame:
    df = pd.read_csv(DATA / "index" / "TWII_daily.csv", parse_dates=["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def load_index_hourly() -> pd.DataFrame:
    df = pd.read_csv(DATA / "index" / "TWII_60m.csv", parse_dates=["datetime"])
    minutes = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    df = df[(minutes >= 9 * 60) & (minutes <= 13 * 60 + 30)]
    return df.sort_values("datetime").reset_index(drop=True)


def daily_grid(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    x = df.set_index("date")[["open", "high", "low", "close", "volume"]].copy()
    x = x.reindex(calendar)
    x.index.name = "datetime"
    return x.reset_index()


def hourly_grid(df: pd.DataFrame, session_index: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    if session_index is None:
        days = pd.DatetimeIndex(sorted(df["datetime"].dt.normalize().unique()))
        stamps = []
        for day in days:
            if day.weekday() >= 5:
                continue
            for hh in SESSION_HOURS:
                stamps.append(day + pd.Timedelta(hours=hh))
        session_index = pd.DatetimeIndex(stamps)
    x = df.set_index("datetime")[["open", "high", "low", "close", "volume"]]
    x = x.reindex(session_index)
    x.index.name = "datetime"
    return x.reset_index()


def scan_frame(grid: pd.DataFrame) -> list[dict]:
    o = grid["open"]
    h = grid["high"]
    l = grid["low"]
    c = grid["close"]
    return scan_one(o, h, l, c)


def _locked_bar(row: pd.Series) -> bool:
    """高低相同視為鎖死，無法合理假設能在該開盤成交。"""
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    if not all(np.isfinite([o, h, l, c])):
        return True
    return abs(h - l) < 1e-9


def simulate_trade(
    grid: pd.DataFrame,
    signal_i: int,
    *,
    hold: int = HOLD,
    stop_mode: str = "none",
    stop_cap: float | None = None,
    trail_ma: bool = False,
    max_hold: int | None = None,
    left_low: float | None = None,
    pattern_low: float | None = None,
    cost: CostModel | None = None,
) -> dict | None:
    """訊號已收盤後，下一根開盤進場。出場只用之後已走完的 K 棒資訊。"""
    cost = cost or CostModel()
    n = len(grid)
    entry_i = signal_i + 1
    if entry_i >= n:
        return None
    entry_row = grid.iloc[entry_i]
    if not np.isfinite(entry_row["open"]):
        return None
    if _locked_bar(entry_row):
        return None

    entry_px = float(entry_row["open"])
    hold_n = max_hold if max_hold is not None else hold
    last_i = min(n - 1, entry_i + hold_n)  # 持有 hold_n 根後，在下一根開盤賣；若資料不足則用最後收盤
    # 原版：買在 entry_i 開盤，持有 hold 根，賣在 entry_i+hold 開盤
    target_exit_i = entry_i + hold_n

    stop_px = None
    if stop_mode == "left" and left_low is not None:
        stop_px = float(left_low)
    elif stop_mode == "pattern" and pattern_low is not None:
        stop_px = float(pattern_low)
    elif stop_mode == "pct" and stop_cap is not None:
        stop_px = entry_px * (1.0 - stop_cap)
    if stop_px is not None and stop_cap is not None and stop_mode != "pct":
        floor = entry_px * (1.0 - stop_cap)
        stop_px = max(stop_px, floor) if stop_px < entry_px else floor
    if stop_px is not None and stop_px >= entry_px:
        stop_px = entry_px * (1.0 - (stop_cap or 0.06))

    ma = grid["close"].rolling(20).mean()
    exit_i = None
    exit_px = None
    reason = "time"
    # 從進場當根開始，用該根高低檢查停損（開盤已成交）
    for j in range(entry_i, min(n, target_exit_i)):
        row = grid.iloc[j]
        if not np.isfinite(row["low"]) or not np.isfinite(row["close"]):
            continue
        if stop_px is not None and float(row["low"]) <= stop_px:
            # 若開盤已跳空低於停損，用開盤價；否則用停損價
            exit_i = j
            exit_px = float(row["open"]) if float(row["open"]) <= stop_px else stop_px
            reason = "stop"
            break
        if trail_ma and j > entry_i and np.isfinite(ma.iloc[j]) and float(row["close"]) < float(ma.iloc[j]):
            # 收盤跌破月線，下一根開盤走
            if j + 1 < n and np.isfinite(grid.iloc[j + 1]["open"]):
                exit_i = j + 1
                exit_px = float(grid.iloc[j + 1]["open"])
                reason = "trail_ma"
                break
    if exit_px is None:
        # 時間出場：目標根若缺開盤，改用之後第一根有效開盤。不可跳到樣本尾端亂估。
        exit_i = None
        if target_exit_i < n:
            for k in range(target_exit_i, n):
                if np.isfinite(grid.iloc[k]["open"]):
                    exit_i = k
                    exit_px = float(grid.iloc[k]["open"])
                    reason = "time"
                    break
        if exit_px is None:
            # 樣本尾端尚未走完持有期：用最後一根有效收盤估值，並標記未平倉
            k = n - 1
            while k > entry_i and not np.isfinite(grid.iloc[k]["close"]):
                k -= 1
            if k <= entry_i:
                return None
            exit_i = k
            exit_px = float(grid.iloc[k]["close"])
            reason = "eod_mtm"

    gross, net = cost.net_return(entry_px, exit_px)
    return {
        "entry_i": entry_i,
        "exit_i": exit_i,
        "entry_time": str(grid.iloc[entry_i]["datetime"]),
        "exit_time": str(grid.iloc[exit_i]["datetime"]),
        "entry_px": entry_px,
        "exit_px": exit_px,
        "gross": gross,
        "net": net,
        "reason": reason,
        "hold_bars": int(exit_i - entry_i),
        "closed": reason != "eod_mtm",
    }


def enrich_signal(grid: pd.DataFrame, sig: dict) -> dict:
    t = int(sig["t"])
    close = float(grid.iloc[t]["close"])
    ma = float(grid["close"].rolling(20).mean().iloc[t])
    vol = grid["volume"]
    vol_ma = vol.rolling(20).mean().iloc[t]
    left_low = float(grid.iloc[int(sig["left"])]["low"])
    brk_low = float(grid.iloc[int(sig["b"])]["low"])
    right_low = float(grid.iloc[int(sig["r"])]["low"]) if sig.get("r") is not None else np.nan
    peak_close = float(grid.iloc[int(sig["p"])]["close"]) if sig.get("p") is not None else np.nan
    chase = close / ma - 1.0 if ma else np.nan
    vol_ratio = float(vol.iloc[t] / vol_ma) if np.isfinite(vol_ma) and vol_ma > 0 else np.nan
    pullback = (peak_close - right_low) / peak_close if np.isfinite(peak_close) and peak_close else np.nan
    return {
        "signal_time": str(grid.iloc[t]["datetime"]),
        "signal_close": close,
        "ma20": ma,
        "chase": chase,
        "vol_ratio": vol_ratio,
        "left_low": left_low,
        "break_low": brk_low,
        "right_low": right_low,
        "peak_close": peak_close,
        "pullback": pullback,
        "bounce": close / brk_low - 1.0 if brk_low else np.nan,
    }


def metrics(trades: pd.DataFrame, ret_col: str = "net") -> dict:
    if trades is None or trades.empty:
        return {
            "n": 0,
            "closed_n": 0,
            "win_rate": None,
            "payoff": None,
            "profit_factor": None,
            "avg_ret": None,
            "median_ret": None,
            "sum_ret": None,
            "mdd": None,
            "worst": None,
            "best": None,
            "avg_win": None,
            "avg_loss": None,
        }
    x = trades[trades["closed"]].copy() if "closed" in trades.columns else trades.copy()
    if x.empty:
        x = trades.copy()
    r = x[ret_col].astype(float)
    wins = r[r > 0]
    losses = r[r <= 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float((-losses).sum()) if len(losses) else 0.0
    avg_win = float(wins.mean()) if len(wins) else None
    avg_loss = float(losses.mean()) if len(losses) else None
    payoff = (avg_win / abs(avg_loss)) if avg_win is not None and avg_loss not in (None, 0) else None
    pf = (gp / gl) if gl > 0 else (None if gp == 0 else float("inf"))
    equity = r.cumsum()
    peak = equity.cummax()
    dd = equity - peak
    mdd = float(dd.min()) if len(dd) else 0.0
    return {
        "n": int(len(trades)),
        "closed_n": int(len(x)),
        "win_rate": float((r > 0).mean()) if len(r) else None,
        "payoff": payoff,
        "profit_factor": pf,
        "avg_ret": float(r.mean()) if len(r) else None,
        "median_ret": float(r.median()) if len(r) else None,
        "sum_ret": float(r.sum()) if len(r) else None,
        "mdd": mdd,
        "worst": float(r.min()) if len(r) else None,
        "best": float(r.max()) if len(r) else None,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
    }


def equity_curve(trades: pd.DataFrame, ret_col: str = "net") -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["exit_time", "equity"])
    x = trades.sort_values("exit_time")
    eq = x[ret_col].astype(float).cumsum()
    return pd.DataFrame({"exit_time": pd.to_datetime(x["exit_time"]), "equity": eq.to_numpy()})
