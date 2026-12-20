"""下載並快取 Yahoo 5 分 K；FinMind 日線交叉核對。"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

from .config import SESSION_END, SESSION_START, YF_INTERVAL, YF_PERIOD

TPE = ZoneInfo("Asia/Taipei")
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CACHE.mkdir(parents=True, exist_ok=True)


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = _flatten(df).copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is None:
        idx = idx.tz_localize(TPE)
    else:
        idx = idx.tz_convert(TPE)
    out.index = idx.tz_localize(None)
    cols = {}
    for src, dst in [("Open", "Open"), ("High", "High"), ("Low", "Low"), ("Close", "Close"), ("Volume", "Volume")]:
        if src not in out.columns:
            raise ValueError(f"missing column {src}")
        cols[dst] = pd.to_numeric(out[src], errors="coerce")
    out = pd.DataFrame(cols, index=out.index).dropna(subset=["Close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    t = out.index.time
    out = out[(t >= SESSION_START) & (t < SESSION_END)]
    return out.astype(float)


def cache_path(symbol: str, interval: str = YF_INTERVAL) -> Path:
    safe = symbol.replace("^", "IDX_").replace(".", "_")
    return CACHE / f"{safe}_{interval}.csv"


def download_yahoo(symbol: str, period: str = YF_PERIOD, interval: str = YF_INTERVAL, retries: int = 4) -> pd.DataFrame:
    last_err = None
    for i in range(retries):
        try:
            raw = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
            df = normalize_ohlcv(raw)
            if df.empty:
                raise RuntimeError(f"{symbol} empty")
            return df
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"download failed {symbol}: {last_err}")


def load_symbol(symbol: str, refresh: bool = False, period: str = YF_PERIOD, interval: str = YF_INTERVAL) -> pd.DataFrame:
    path = cache_path(symbol, interval)
    if path.exists() and not refresh:
        df = pd.read_csv(path, parse_dates=["Datetime"]).set_index("Datetime")
        df.index = pd.to_datetime(df.index)
        return df.astype(float)
    df = download_yahoo(symbol, period=period, interval=interval)
    out = df.copy()
    out.index.name = "Datetime"
    out.to_csv(path)
    return df


def load_many(symbols: Iterable[str], refresh: bool = False) -> dict[str, pd.DataFrame]:
    data = {}
    for sym in symbols:
        data[sym] = load_symbol(sym, refresh=refresh)
    return data


def finmind_daily(stock_id: str, start: str, end: str) -> pd.DataFrame:
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset": "TaiwanStockPrice",
        "data_id": stock_id,
        "start_date": start,
        "end_date": end,
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    payload = r.json()
    rows = payload.get("data") or []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def finmind_trading_dates(start: str, end: str) -> list[str]:
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {"dataset": "TaiwanStockTradingDate", "start_date": start, "end_date": end}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return [row["date"] for row in (r.json().get("data") or [])]


def describe_bars(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"bars": 0}
    days = pd.Index(df.index.date).unique()
    bpd = df.groupby(df.index.date).size()
    last_times = df.groupby(df.index.date).tail(1).index.time
    vol0_open = df[df.index.time == SESSION_START]
    return {
        "bars": int(len(df)),
        "days": int(len(days)),
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "bars_per_day_min": int(bpd.min()),
        "bars_per_day_max": int(bpd.max()),
        "bars_per_day_median": float(bpd.median()),
        "days_missing_1325": int((bpd < 54).sum()),
        "open_bar_volume_zero_days": int((vol0_open["Volume"] == 0).sum()) if len(vol0_open) else 0,
        "last_bar_is_1320_days": int(sum(t.hour == 13 and t.minute == 20 for t in last_times)),
        "price_low": float(df["Low"].min()),
        "price_high": float(df["High"].max()),
        "first_open": float(df["Open"].iloc[0]),
        "last_close": float(df["Close"].iloc[-1]),
        "downloaded_at": datetime.now(TPE).strftime("%Y-%m-%d %H:%M:%S%z"),
    }


def save_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
