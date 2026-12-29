#!/usr/bin/env python3
"""幣安 5 分 K 均線糾結假突破 → 破帶轉空加速策略（對齊 SOXLUSDT 2026-12-28 09:05 起跌點）。

與現有「空頭趨勢中繼反彈測 MA99/120（SOXS 型）」互補，專抓盤整糾結後的誘多陷阱轉空頭瀑布：
  1. 長均線帶極度糾結：MA60 / MA99 / MA120 / MA200 收斂於狹窄帶內（假突破前最小寬度 <= 1.0%，起跌時寬度 <= 0.85%）。
  2. 向上假突破（Bull Trap）：近 60 根內曾有收盤站上長均線帶上緣，且高點衝出帶上緣 >= 0.7%（如 12/28 05:40 急拉至 39.30）。
  3. 貫穿壓盤轉空：跌破長均線帶下緣後連續 4–36 根收在帶下方、無法反攻站回，同時短均線完整轉空並下穿長均線帶
     （MA7 < MA14 < MA25 < MA30 < min(MA60, 99, 120, 200)）。
  4. 二段破底起跌：當根收強陰線（收盤落於當根振幅下緣 <= 35%）並收破整理區最低收盤價（如 12/28 09:05 @ 37.64），
     且 ATR14 >= 0.25%、排除美股週末休市時段（週五 17:00 ET ～ 週日 18:00 ET，自動對齊夏冬令）。
  5. 多週期共振（零未來函數，僅讀取已完成收盤的大週期 K 棒）：
     - `mtf_1h4h`（主力預設）：5m 結構 + 1H < 1H MA60 + 4H < 4H MA25（對齊 12/28 SOXLUSDT）。
     - `mtf_4h`：5m 結構 + 4H < 4H MA25。
     - `mtf_15m`：5m 結構 + 15m MA25 < 15m MA60（高勝率順勢版）。
     - `ribbon_5m`：純 5m 結構 + 排除週末（無大週期限制）。
     - `baseline`：寬鬆對照組（免 MA30 限制、全時段含週末、固定 2R）。
  6. 停損與分批出場：停損置於長均線帶上緣上方 0.1%（價格重返長均線帶之上即宣告破位失效），
     2R 先平 50% 並移停損至保本（含手續費），餘 50% 沿 5m MA25 追蹤（最長 72 根 / 6 小時）；
     全數扣除 0.08% 來回手續費，同根先判停損。

使用方式：
    # 離線單元測試
    python3 examples/test_binance_5m_ribbon_fakeout_short.py

    # SOXLUSDT 單檔回測 + 五版本比較 + 輸出圖文報告
    python3 examples/binance_5m_ribbon_fakeout_short.py --symbol SOXLUSDT --days 175 --preset mtf_1h4h --compare --pages

    # 美股/ETF 永續前 25 檔（60 天）多版本比較 + 輸出報告
    python3 examples/binance_5m_ribbon_fakeout_short.py --universe tradfi --top 25 --days 60 --preset mtf_1h4h --compare --html docs/binance-5m-tradfi25-fakeout-short/index.html

    # 即時 5m 收盤監看與 Telegram 推播
    python3 examples/binance_5m_ribbon_fakeout_short.py watch --symbol SOXLUSDT --preset mtf_1h4h --once
    python3 examples/binance_5m_ribbon_fakeout_short.py watch --universe tradfi --top 25 --preset mtf_1h4h
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib import font_manager

# —— Telegram 即時推播（也可透過環境變數 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 設定）——
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""

TPE = ZoneInfo("Asia/Taipei")
NY = ZoneInfo("America/New_York")
REPO = Path(__file__).resolve().parents[1]
PAGES = REPO / "docs" / "binance-5m-soxl-fakeout-short" / "index.html"
SEEN_PATH = REPO / "output" / "binance_5m_ribbon_fakeout_seen.json"
INTERVAL = "5m"
BAR_MS = 5 * 60 * 1000
WARMUP = 230
WARMUP_DAYS = 5  # 確保 1h MA60 (60h) 與 4h MA25 (100h) 暖身完整
FEE_PCT = 0.08  # 來回手續費估計 (%)
STOP_BUFFER = 0.001  # 停損外緩衝 0.1%
HOSTS = ("https://www.binance.com", "https://fapi.binance.com")
KEEP = ("SOXLUSDT",)
WORKERS = 6
MAX_CHARTS = 60

MA_COLORS = {
    7: "#f0c14a",
    14: "#79c0ff",
    25: "#f472b6",
    30: "#60a5fa",
    60: "#22c55e",
    99: "#818cf8",
    120: "#4ade80",
    200: "#f87171",
}

for _fp in (
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
):
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=_fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

_TLS = threading.local()
_RATE_LOCK = threading.Lock()
_PAUSE_UNTIL = 0.0


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    label: str
    fakeout_lookback: int = 60
    max_pre_ribbon_spread_pct: float = 1.0
    max_cur_ribbon_spread_pct: float = 0.85
    min_fakeout_pct: float = 0.70
    min_below_bars: int = 4
    max_below_bars: int = 36
    require_full_short_stack: bool = True  # MA7 < MA14 < MA25 < MA30 < ribbon_lo
    min_close_from_top: float = 0.65  # 強陰線：收盤位於當根振幅下緣 <= 35%
    min_atr_pct: float = 0.25
    exclude_weekend_closed: bool = True  # 排除 Fri 17:00 ET ～ Sun 18:00 ET
    # 多週期共振條件（皆僅讀取已收盤大週期 K 棒，零未來函數）
    require_15m_bear: bool = False  # 15m MA25 < 15m MA60
    require_1h_below_ma60: bool = False  # 1h close < 1h MA60
    require_4h_below_ma25: bool = False  # 4h close < 4h MA25
    stop_mode: str = "ribbon"  # "ribbon" | "shelf_or_ribbon"
    min_risk_pct: float = 0.35
    max_risk_pct: float = 4.5
    partial_r: float | None = 2.0
    rr: float | None = None
    trail_ma: int | None = 25
    max_hold: int = 72


PRESETS: dict[str, StrategyConfig] = {
    "baseline": StrategyConfig(
        name="baseline",
        label="原始 5m 破帶基準（免 MA30 限制、全時段含週末、整理高停損、固定 2R）",
        max_cur_ribbon_spread_pct=1.50,
        require_full_short_stack=False,
        exclude_weekend_closed=False,
        stop_mode="shelf_or_ribbon",
        partial_r=None,
        rr=2.0,
        trail_ma=None,
        max_hold=72,
    ),
    "ribbon_5m": StrategyConfig(
        name="ribbon_5m",
        label="純 5m 糾結假突破破帶（全短均空排下穿長均線帶、排除週末、帶上緣停損、50%@2R+MA25）",
        max_cur_ribbon_spread_pct=0.85,
        require_full_short_stack=True,
        exclude_weekend_closed=True,
        stop_mode="ribbon",
        partial_r=2.0,
        rr=None,
        trail_ma=25,
        max_hold=72,
    ),
    "mtf_4h": StrategyConfig(
        name="mtf_4h",
        label="4H 順空共振（5m 破帶結構 + 4H<MA25，排除週末、50%@2R+保本+MA25 追蹤）",
        require_4h_below_ma25=True,
    ),
    "mtf_1h4h": StrategyConfig(
        name="mtf_1h4h",
        label="主力雙大週期共振（5m 破帶結構 + 1H<MA60 + 4H<MA25，對齊 12/28 SOXL）",
        require_1h_below_ma60=True,
        require_4h_below_ma25=True,
    ),
    "mtf_15m": StrategyConfig(
        name="mtf_15m",
        label="15m 順勢共振（5m 破帶結構 + 15m MA25<MA60，高勝率濾網）",
        require_15m_bear=True,
    ),
}


@dataclass
class Signal:
    symbol: str
    bar_idx: int
    timestamp: str
    entry: float
    stop: float
    tp1: float
    peak_idx: int
    peak_high: float
    fakeout_pct: float
    below_bars: int
    pre_ribbon_spread_pct: float
    cur_ribbon_spread_pct: float
    ribbon_lo: float
    ribbon_hi: float
    risk_pct: float
    atr_pct: float
    mtf_15m_ok: bool
    mtf_1h_ok: bool
    mtf_4h_ok: bool
    c_1h: float | None
    ma60_1h: float | None
    c_4h: float | None
    ma25_4h: float | None
    ma7: float
    ma25: float
    ma60: float
    ma200: float


@dataclass
class Trade:
    signal: Signal
    exit_idx: int
    exit_time: str
    exit_price: float
    exit_reason: str
    tp1_hit: bool
    tp1_idx: int | None
    pnl_gross_pct: float
    pnl_net_pct: float
    r_mult: float
    mae_pct: float
    mfe_pct: float
    fwd_1h: float | None
    fwd_2h: float | None
    fwd_4h: float | None


def _session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(
            {"User-Agent": "Mozilla/5.0", "Clienttype": "web", "Accept": "application/json"}
        )
        _TLS.session = s
    return s


def get_json(path: str, params: dict[str, Any] | None = None, retries: int = 6) -> Any:
    global _PAUSE_UNTIL
    last: Exception | None = None
    for i in range(retries):
        wait = _PAUSE_UNTIL - time.time()
        if wait > 0:
            time.sleep(wait)
        for host in HOSTS:
            try:
                r = _session().get(host + path, params=params, timeout=25)
                used = int(r.headers.get("x-mbx-used-weight-1m") or 0)
                if used > 2100:
                    with _RATE_LOCK:
                        nxt = (int(time.time()) // 60 + 1) * 60 + 1.2
                        _PAUSE_UNTIL = max(_PAUSE_UNTIL, nxt)
                if r.status_code in (418, 429):
                    ra = float(r.headers.get("Retry-After") or (1.5 * (i + 1)))
                    with _RATE_LOCK:
                        _PAUSE_UNTIL = max(_PAUSE_UNTIL, time.time() + ra)
                    last = RuntimeError(f"HTTP {r.status_code} {path}")
                    continue
                r.raise_for_status()
                data = r.json()
                if isinstance(data, dict) and data.get("code") not in (None, 0, 200):
                    raise RuntimeError(str(data)[:200])
                return data
            except Exception as exc:  # noqa: BLE001
                last = exc
        time.sleep(0.35 * (i + 1))
    raise RuntimeError(f"{path}: {last}")


def sma(values: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=float)
    if len(values) < n:
        return out
    cs = np.cumsum(np.insert(np.asarray(values, dtype=float), 0, 0.0))
    out[n - 1 :] = (cs[n:] - cs[:-n]) / n
    return out


def klines_to_df(raw: list) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "quote_vol"])
    idx = pd.to_datetime([int(x[0]) for x in raw], unit="ms", utc=True).tz_convert(TPE)
    df = pd.DataFrame(
        {
            "open": [float(x[1]) for x in raw],
            "high": [float(x[2]) for x in raw],
            "low": [float(x[3]) for x in raw],
            "close": [float(x[4]) for x in raw],
            "volume": [float(x[5]) for x in raw],
            "quote_vol": [float(x[7]) for x in raw],
        },
        index=idx,
    )
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "datetime"
    return df


def fetch_klines_days(
    symbol: str,
    days: int = 60,
    *,
    end_dt: datetime | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """分頁抓取指定天數（含 5 天多週期暖身）的 5m 完整收盤 K 線。"""
    if cache_dir is not None:
        cp = cache_dir / f"{symbol}.pkl"
        if cp.exists() and cp.stat().st_size > 10_000:
            cached = pd.read_pickle(cp)
            if not cached.empty:
                return cached

    end_ms = int((end_dt or datetime.now(TPE)).timestamp() * 1000)
    start_ms = end_ms - (days + WARMUP_DAYS) * 86400 * 1000
    rows: list = []
    cur = start_ms
    while cur < end_ms:
        batch = get_json(
            "/fapi/v1/klines",
            {"symbol": symbol, "interval": INTERVAL, "startTime": cur, "endTime": end_ms, "limit": 1500},
        )
        if not batch:
            break
        rows.extend(batch)
        nxt = int(batch[-1][0]) + BAR_MS
        if nxt <= cur or len(batch) < 1500:
            break
        cur = nxt
        time.sleep(0.05)

    df = klines_to_df(rows)
    if df.empty:
        return df
    now_ms = int(time.time() * 1000)
    last_open = int(df.index[-1].tz_convert("UTC").timestamp() * 1000)
    if last_open + BAR_MS > now_ms:
        df = df.iloc[:-1]
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache_dir / f"{symbol}.pkl")
    return df


def fetch_latest_klines(symbol: str, interval: str = INTERVAL, limit: int = 300) -> pd.DataFrame:
    bar_ms = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}[interval]
    raw = get_json("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": min(limit, 1500)})
    df = klines_to_df(raw)
    if df.empty:
        return df
    now_ms = int(time.time() * 1000)
    last_open = int(df.index[-1].tz_convert("UTC").timestamp() * 1000)
    if last_open + bar_ms > now_ms:
        df = df.iloc[:-1]
    return df


def fetch_universe(mode: str = "tradfi", top: int = 25, min_qv: float = 5_000_000) -> list[str]:
    info = get_json("/fapi/v1/exchangeInfo")
    tickers = {t["symbol"]: float(t.get("quoteVolume") or 0) for t in get_json("/fapi/v1/ticker/24hr")}
    allowed_types = (
        ("TRADIFI_PERPETUAL",)
        if mode == "tradfi"
        else ("PERPETUAL",)
        if mode == "crypto"
        else ("TRADIFI_PERPETUAL", "PERPETUAL")
    )
    syms: list[str] = []
    for s in info["symbols"]:
        if s.get("quoteAsset") != "USDT" or s.get("status") != "TRADING":
            continue
        if s.get("contractType") not in allowed_types:
            continue
        if s.get("underlyingType") == "INDEX":
            continue
        sym = s["symbol"]
        if tickers.get(sym, 0.0) < min_qv and sym not in KEEP:
            continue
        syms.append(sym)
    syms.sort(key=lambda x: tickers.get(x, 0.0), reverse=True)
    if top > 0:
        syms = syms[:top]
    for k in KEEP:
        if mode in ("tradfi", "all") and k not in syms:
            syms.append(k)
    return syms


def _align_closed_htf(
    df5_index: pd.DatetimeIndex,
    htf_df: pd.DataFrame,
    freq: str,
    tag: str,
    ma_windows: tuple[int, ...],
) -> pd.DataFrame:
    """將已收盤大週期 K 線（以收盤時間點對齊，杜絕未來函數）映射回 5m 時間軸。"""
    if htf_df.empty:
        cols = [f"c_{tag}"] + [f"m{n}_{tag}" for n in ma_windows]
        return pd.DataFrame(np.nan, index=df5_index, columns=cols)
    close = htf_df["close"].to_numpy(float)
    feat = pd.DataFrame(index=htf_df.index)
    feat[f"c_{tag}"] = close
    for n in ma_windows:
        feat[f"m{n}_{tag}"] = sma(close, n)
    feat.index = feat.index + pd.Timedelta(freq)
    return feat.reindex(df5_index, method="ffill")


def add_indicators(
    df: pd.DataFrame,
    *,
    df15: pd.DataFrame | None = None,
    df1h: pd.DataFrame | None = None,
    df4h: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """計算 5m 均線帶指標與零未來函數 15m / 1h / 4h 多週期指標。"""
    out = df.copy()
    close = out["close"].to_numpy(float)
    for n in (7, 14, 25, 30, 60, 99, 120, 200):
        out[f"ma{n}"] = sma(close, n)
    l_stack = np.vstack([out[f"ma{n}"].to_numpy(float) for n in (60, 99, 120, 200)])
    out["ribbon_hi"] = np.max(l_stack, axis=0)
    out["ribbon_lo"] = np.min(l_stack, axis=0)
    out["ribbon_spr"] = (out["ribbon_hi"] - out["ribbon_lo"]) / np.where(close > 0, close, np.nan) * 100.0
    out["vma20"] = sma(out["volume"].to_numpy(float), 20)

    prev_c = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_c).abs(),
            (out["low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.rolling(14).mean()

    def _resamp(rule: str) -> pd.DataFrame:
        return out[["close"]].resample(rule, label="left", closed="left").last().dropna()

    htf_specs = (
        ("15min", "15m", df15 if df15 is not None else _resamp("15min"), (25, 60)),
        ("1h", "1h", df1h if df1h is not None else _resamp("1h"), (25, 60)),
        ("4h", "4h", df4h if df4h is not None else _resamp("4h"), (25,)),
    )
    for freq, tag, htf_src, wins in htf_specs:
        aligned = _align_closed_htf(out.index, htf_src, freq, tag, wins)
        for col in aligned.columns:
            out[col] = aligned[col].to_numpy(float)
    return out


def is_market_open_tradfi(ts: pd.Timestamp) -> bool:
    """排除美股週末休市時段（美東週五 17:00 ET ～ 週日 18:00 ET，自動對齊夏冬令）。"""
    t_ny = ts.tz_convert(NY) if ts.tzinfo is not None else ts.tz_localize(TPE).tz_convert(NY)
    dow = t_ny.day_of_week  # Mon=0 .. Sun=6
    h = t_ny.hour
    if dow == 5:
        return False
    if dow == 4 and h >= 17:
        return False
    if dow == 6 and h < 18:
        return False
    return True


def detect_early_warning(df: pd.DataFrame, i: int) -> dict[str, Any] | None:
    """階段一預警（類似 12/28 07:30）：長均線糾結後曾向上假突破，本根收陰一次貫穿全部 8 條均線。"""
    if i < WARMUP or i >= len(df):
        return None
    work = add_indicators(df) if "ribbon_lo" not in df.columns else df
    o = work["open"].to_numpy(float)
    h = work["high"].to_numpy(float)
    l = work["low"].to_numpy(float)
    c = work["close"].to_numpy(float)
    r_hi = work["ribbon_hi"].to_numpy(float)
    r_lo = work["ribbon_lo"].to_numpy(float)
    r_spr = work["ribbon_spr"].to_numpy(float)
    all_lo = np.min(np.vstack([work[f"ma{n}"].to_numpy(float) for n in (7, 14, 25, 30, 60, 99, 120, 200)]), axis=0)
    if np.isnan([r_spr[i], all_lo[i], r_lo[i - 1]]).any():
        return None
    if not (c[i] < o[i] and c[i] < all_lo[i] and c[i - 1] >= r_lo[i - 1]):
        return None
    rng = h[i] - l[i]
    if rng <= 0 or (h[i] - c[i]) / rng < 0.65:
        return None
    if r_spr[i] > 1.0:
        return None
    win = slice(max(200, i - 36), i)
    if np.nanmin(r_spr[win]) > 1.0 or not np.any(c[win] > r_hi[win]):
        return None
    peak_i = win.start + int(np.argmax(h[win]))
    fake_pct = float((h[peak_i] / r_hi[peak_i] - 1.0) * 100.0)
    if fake_pct < 0.70:
        return None
    return {
        "bar_idx": i,
        "timestamp": work.index[i].isoformat(),
        "close": float(c[i]),
        "peak_high": float(h[peak_i]),
        "fakeout_pct": fake_pct,
        "ribbon_lo": float(r_lo[i]),
        "ribbon_hi": float(r_hi[i]),
        "ribbon_spread_pct": float(r_spr[i]),
    }


def detect_signals(
    df: pd.DataFrame,
    symbol: str,
    cfg: StrategyConfig,
    *,
    eval_start: pd.Timestamp | None = None,
    eval_end: pd.Timestamp | None = None,
    funnel: dict[str, int] | None = None,
) -> list[Signal]:
    """零未來函數訊號偵測：長均線糾結 → 向上假突破 → 破帶壓盤短均下穿 → 二段破底起跌。"""
    if len(df) < WARMUP + 2:
        return []
    work = add_indicators(df) if "ribbon_spr" not in df.columns else df
    o = work["open"].to_numpy(float)
    h = work["high"].to_numpy(float)
    l = work["low"].to_numpy(float)
    c = work["close"].to_numpy(float)
    atr14 = work["atr14"].to_numpy(float)
    m7 = work["ma7"].to_numpy(float)
    m14 = work["ma14"].to_numpy(float)
    m25 = work["ma25"].to_numpy(float)
    m30 = work["ma30"].to_numpy(float)
    m60 = work["ma60"].to_numpy(float)
    m200 = work["ma200"].to_numpy(float)
    r_hi = work["ribbon_hi"].to_numpy(float)
    r_lo = work["ribbon_lo"].to_numpy(float)
    r_spr = work["ribbon_spr"].to_numpy(float)
    m25_15 = work["m25_15m"].to_numpy(float)
    m60_15 = work["m60_15m"].to_numpy(float)
    c_1h = work["c_1h"].to_numpy(float)
    m60_1h = work["m60_1h"].to_numpy(float)
    c_4h = work["c_4h"].to_numpy(float)
    m25_4h = work["m25_4h"].to_numpy(float)
    idx = work.index

    def bump(key: str, n: int = 1) -> None:
        if funnel is not None:
            funnel[key] = funnel.get(key, 0) + n

    start_i = max(WARMUP, cfg.fakeout_lookback + 2)
    if eval_start is not None:
        start_i = max(start_i, int(idx.searchsorted(eval_start, side="left")))
    end_i = len(work) if eval_end is None else min(len(work), int(idx.searchsorted(eval_end, side="left")))
    if start_i >= end_i:
        return []

    valid = ~np.isnan(r_spr[start_i:end_i]) & ~np.isnan(atr14[start_i:end_i])
    bump("ready", int(valid.sum()))

    # 向量化初篩：強陰線收破短均線與長均線帶 + 短均線空頭排列下穿長均線帶 + 長均線帶緊密糾結
    rng = h - l
    bear_bar = (c < o) & (c < m7) & (c < m25) & (c < r_lo) & (rng > 0) & ((h - c) >= cfg.min_close_from_top * rng)
    if cfg.require_full_short_stack:
        short_stack = (m7 < m14) & (m14 < m25) & (m25 < m30) & (m30 < r_lo)
    else:
        short_stack = (m7 < m14) & (m14 < m25) & (m25 < r_lo)
    ribbon_tight = r_spr <= cfg.max_cur_ribbon_spread_pct

    stack_mask = bear_bar & short_stack & ribbon_tight
    cand = np.where(stack_mask[start_i:end_i])[0] + start_i
    bump("short_stack_under_ribbon", len(cand))

    signals: list[Signal] = []
    for i in cand:
        ts = idx[i]
        if np.isnan(atr14[i]) or c[i] <= 0:
            continue
        atr_pct = float(atr14[i] / c[i] * 100.0)
        if atr_pct < cfg.min_atr_pct:
            bump("skip_atr")
            continue

        # 1. 計算破帶壓盤天數（前一根起連續收盤 < ribbon_lo），並確認本根收破整理區最低收盤價
        below_cnt = 0
        k = i - 1
        limit_k = max(WARMUP, i - cfg.max_below_bars - 2)
        while k >= limit_k and c[k] < r_lo[k]:
            below_cnt += 1
            k -= 1
        if below_cnt < cfg.min_below_bars or below_cnt > cfg.max_below_bars:
            continue
        shelf = slice(i - below_cnt, i)
        if c[i] >= float(np.min(c[shelf])):
            continue
        bump("shelf_breakdown")

        # 2. 破帶前窗口內必須存在「長均線帶緊密糾結 + 向上假突破（收盤站上且高點衝出 >= min_fakeout_pct）」
        pre_start = max(200, i - cfg.fakeout_lookback)
        pre_end = i - below_cnt
        if pre_end <= pre_start + 2:
            continue
        pre = slice(pre_start, pre_end + 1)
        pre_min_spr = float(np.nanmin(r_spr[pre]))
        if pre_min_spr > cfg.max_pre_ribbon_spread_pct:
            continue
        if not np.any(c[pre] > r_hi[pre]):
            continue
        peak_rel = int(np.argmax(h[pre]))
        peak_idx = pre_start + peak_rel
        peak_high = float(h[peak_idx])
        fakeout_pct = float((peak_high / r_hi[peak_idx] - 1.0) * 100.0)
        if fakeout_pct < cfg.min_fakeout_pct:
            continue
        bump("fakeout_confirmed")

        # 3. 交易時段濾網（排除美股週末休市）
        if cfg.exclude_weekend_closed and not is_market_open_tradfi(ts):
            bump("skip_weekend")
            continue

        # 4. 多週期共振檢查（15m / 1h / 4h，零未來函數）
        mtf_15m_ok = bool(not np.isnan([m25_15[i], m60_15[i]]).any() and m25_15[i] < m60_15[i])
        mtf_1h_ok = bool(not np.isnan([c_1h[i], m60_1h[i]]).any() and c_1h[i] < m60_1h[i])
        mtf_4h_ok = bool(not np.isnan([c_4h[i], m25_4h[i]]).any() and c_4h[i] < m25_4h[i])

        if cfg.require_15m_bear and not mtf_15m_ok:
            bump("skip_mtf_15m")
            continue
        if cfg.require_1h_below_ma60 and not mtf_1h_ok:
            bump("skip_mtf_1h")
            continue
        if cfg.require_4h_below_ma25 and not mtf_4h_ok:
            bump("skip_mtf_4h")
            continue
        bump("mtf_pass")

        # 5. 進場與停損風險檢核
        entry = float(c[i])
        if cfg.stop_mode == "ribbon":
            stop_base = float(r_hi[i])
        else:
            stop_base = max(float(np.max(h[shelf])), float(r_hi[i]))
        stop = stop_base * (1.0 + STOP_BUFFER)
        risk = stop - entry
        risk_pct = risk / entry * 100.0
        if risk <= 0 or risk_pct < cfg.min_risk_pct or risk_pct > cfg.max_risk_pct:
            bump("skip_risk")
            continue

        tp_mult = cfg.partial_r if cfg.partial_r is not None else (cfg.rr or 2.0)
        tp1 = entry - tp_mult * risk
        bump("taken")
        signals.append(
            Signal(
                symbol=symbol,
                bar_idx=int(i),
                timestamp=ts.isoformat(),
                entry=entry,
                stop=stop,
                tp1=tp1,
                peak_idx=int(peak_idx),
                peak_high=peak_high,
                fakeout_pct=fakeout_pct,
                below_bars=int(below_cnt),
                pre_ribbon_spread_pct=pre_min_spr,
                cur_ribbon_spread_pct=float(r_spr[i]),
                ribbon_lo=float(r_lo[i]),
                ribbon_hi=float(r_hi[i]),
                risk_pct=risk_pct,
                atr_pct=atr_pct,
                mtf_15m_ok=mtf_15m_ok,
                mtf_1h_ok=mtf_1h_ok,
                mtf_4h_ok=mtf_4h_ok,
                c_1h=None if np.isnan(c_1h[i]) else float(c_1h[i]),
                ma60_1h=None if np.isnan(m60_1h[i]) else float(m60_1h[i]),
                c_4h=None if np.isnan(c_4h[i]) else float(c_4h[i]),
                ma25_4h=None if np.isnan(m25_4h[i]) else float(m25_4h[i]),
                ma7=float(m7[i]),
                ma25=float(m25[i]),
                ma60=float(m60[i]),
                ma200=float(m200[i]),
            )
        )
    return signals


def _fwd_short(close: np.ndarray, i: int, bars: int) -> float | None:
    j = i + bars
    if j >= len(close) or close[i] == 0:
        return None
    return float((close[i] - close[j]) / close[i] * 100.0)


def simulate(df: pd.DataFrame, signals: list[Signal], cfg: StrategyConfig) -> list[Trade]:
    """保守模擬：同根先判停損、扣 0.08% 來回手續費、單標的持倉中不重疊進場。"""
    if df.empty or not signals:
        return []
    work = add_indicators(df) if (cfg.trail_ma and f"ma{cfg.trail_ma}" not in df.columns) else df
    o = work["open"].to_numpy(float)
    h = work["high"].to_numpy(float)
    l = work["low"].to_numpy(float)
    c = work["close"].to_numpy(float)
    tma = work[f"ma{cfg.trail_ma}"].to_numpy(float) if cfg.trail_ma else None

    trades: list[Trade] = []
    busy_until = -1

    for sig in sorted(signals, key=lambda s: s.bar_idx):
        if sig.bar_idx <= busy_until or sig.bar_idx >= len(work) - 1:
            continue
        i = sig.bar_idx
        entry = sig.entry
        risk = sig.stop - entry
        if risk <= 0:
            continue
        end = min(i + cfg.max_hold, len(work) - 1)
        mae = 0.0
        mfe = 0.0

        if cfg.partial_r is None:
            target = entry - (cfg.rr or 2.0) * risk if cfg.rr else 0.0
            ex_i = end
            ex_p = float(c[end])
            reason = "time_stop" if end == i + cfg.max_hold else "eod"
            for j in range(i + 1, end + 1):
                mae = max(mae, (h[j] - entry) / entry * 100.0)
                mfe = max(mfe, (entry - l[j]) / entry * 100.0)
                if h[j] >= sig.stop:
                    ex_i = j
                    ex_p = float(o[j]) if o[j] > sig.stop else sig.stop
                    reason = "stop_loss"
                    break
                if cfg.rr and l[j] <= target:
                    ex_i = j
                    ex_p = float(o[j]) if o[j] < target else target
                    reason = "take_profit"
                    break
                if tma is not None and j > i + 1 and c[j] > tma[j]:
                    ex_i = j
                    ex_p = float(c[j])
                    reason = f"trail_ma{cfg.trail_ma}"
                    break
            pnl_gross = (entry - ex_p) / entry * 100.0
            tp1_hit = reason == "take_profit"
            tp1_idx = ex_i if tp1_hit else None
        else:
            tp1 = sig.tp1
            tp2 = entry - cfg.rr * risk if cfg.rr else 0.0
            cur_stop = sig.stop
            tp1_hit = False
            tp1_idx = None
            pnl1 = 0.0
            ex_i = end
            ex_p = float(c[end])
            reason = "time_stop" if end == i + cfg.max_hold else "eod"

            for j in range(i + 1, end + 1):
                mae = max(mae, (h[j] - entry) / entry * 100.0)
                mfe = max(mfe, (entry - l[j]) / entry * 100.0)
                if h[j] >= cur_stop:
                    ex_i = j
                    ex_p = float(o[j]) if o[j] > cur_stop else cur_stop
                    reason = "tp1+be" if tp1_hit else "stop_loss"
                    break
                if not tp1_hit and l[j] <= tp1:
                    tp1_hit = True
                    tp1_idx = j
                    p1 = float(o[j]) if o[j] < tp1 else tp1
                    pnl1 = (entry - p1) / entry * 100.0
                    cur_stop = entry * (1.0 - FEE_PCT / 100.0)
                    if cfg.rr and l[j] <= tp2:
                        ex_i = j
                        ex_p = float(o[j]) if o[j] < tp2 else tp2
                        reason = "tp1+tp2"
                        break
                    continue
                if tp1_hit:
                    if cfg.rr and l[j] <= tp2:
                        ex_i = j
                        ex_p = float(o[j]) if o[j] < tp2 else tp2
                        reason = "tp1+tp2"
                        break
                    if tma is not None and c[j] > tma[j]:
                        ex_i = j
                        ex_p = float(c[j])
                        reason = f"tp1+ma{cfg.trail_ma}"
                        break
            if tp1_hit:
                if reason == "time_stop":
                    reason = "tp1+time"
                elif reason == "eod":
                    reason = "tp1+eod"
                pnl2 = (entry - ex_p) / entry * 100.0
                pnl_gross = 0.5 * pnl1 + 0.5 * pnl2
            else:
                pnl_gross = (entry - ex_p) / entry * 100.0

        pnl_net = pnl_gross - FEE_PCT
        r_mult = pnl_net / sig.risk_pct
        busy_until = ex_i
        trades.append(
            Trade(
                signal=sig,
                exit_idx=ex_i,
                exit_time=work.index[ex_i].isoformat(),
                exit_price=float(ex_p),
                exit_reason=reason,
                tp1_hit=tp1_hit,
                tp1_idx=tp1_idx,
                pnl_gross_pct=float(pnl_gross),
                pnl_net_pct=float(pnl_net),
                r_mult=float(r_mult),
                mae_pct=float(mae),
                mfe_pct=float(mfe),
                fwd_1h=_fwd_short(c, i, 12),
                fwd_2h=_fwd_short(c, i, 24),
                fwd_4h=_fwd_short(c, i, 48),
            )
        )
    return trades


def summarize(trades: list[Trade]) -> dict[str, Any]:
    if not trades:
        return {
            "n": 0,
            "wins": 0,
            "win_rate": 0.0,
            "avg_net": 0.0,
            "median_net": 0.0,
            "sum_net": 0.0,
            "avg_r": 0.0,
            "sum_r": 0.0,
            "max_dd_r": 0.0,
            "pf": 0.0,
            "best": 0.0,
            "worst": 0.0,
            "reasons": {},
            "fwd_1h": None,
            "fwd_2h": None,
            "fwd_4h": None,
            "symbols": 0,
        }
    ordered = sorted(trades, key=lambda t: t.signal.timestamp)
    nets = np.array([t.pnl_net_pct for t in ordered], dtype=float)
    rs = np.array([t.r_mult for t in ordered], dtype=float)
    wins = int((nets > 0).sum())
    gp = float(nets[nets > 0].sum())
    gl = float(-nets[nets < 0].sum())
    eq_r = np.cumsum(rs)
    peak_r = np.maximum.accumulate(np.r_[0.0, eq_r])[1:]
    max_dd_r = float(np.max(peak_r - eq_r))
    reasons: dict[str, int] = {}
    for t in ordered:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

    def _avg(attr: str) -> float | None:
        vals = [getattr(t, attr) for t in ordered if getattr(t, attr) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "n": len(ordered),
        "wins": wins,
        "win_rate": wins / len(ordered) * 100.0,
        "avg_net": float(nets.mean()),
        "median_net": float(np.median(nets)),
        "sum_net": float(nets.sum()),
        "avg_r": float(rs.mean()),
        "sum_r": float(rs.sum()),
        "max_dd_r": max_dd_r,
        "pf": gp / gl if gl > 1e-9 else (99.9 if gp > 0 else 0.0),
        "best": float(nets.max()),
        "worst": float(nets.min()),
        "reasons": reasons,
        "fwd_1h": _avg("fwd_1h"),
        "fwd_2h": _avg("fwd_2h"),
        "fwd_4h": _avg("fwd_4h"),
        "symbols": len({t.signal.symbol for t in ordered}),
    }


def _fmt_px(x: float | None) -> str:
    if x is None:
        return "—"
    if x >= 100:
        return f"{x:.2f}"
    if x >= 1:
        return f"{x:.3f}"
    return f"{x:.5f}"


def _fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{x:+.2f}%"


def _mtf_badge(sig: Signal) -> str:
    b15 = "15m空✓" if sig.mtf_15m_ok else "15m×"
    b1h = "1H<MA60✓" if sig.mtf_1h_ok else "1H×"
    b4h = "4H<MA25✓" if sig.mtf_4h_ok else "4H×"
    return f"{b15} | {b1h} | {b4h}"


def render_chart(df: pd.DataFrame, trade: Trade, path: Path) -> None:
    sig = trade.signal
    left = max(0, sig.peak_idx - 24)
    right = min(len(df) - 1, trade.exit_idx + 12)
    view = df.iloc[left : right + 1]

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(10.6, 5.9), dpi=115, sharex=True, gridspec_kw={"height_ratios": [3.3, 1.0]}
    )
    fig.patch.set_facecolor("#0f1412")
    for a in (ax, axv):
        a.set_facecolor("#0f1412")
        a.tick_params(colors="#8aa193", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#2a3832")

    xs = np.arange(len(view))
    if "ribbon_lo" in view.columns and "ribbon_hi" in view.columns:
        ax.fill_between(
            xs,
            view["ribbon_lo"].to_numpy(float),
            view["ribbon_hi"].to_numpy(float),
            color="#64748b",
            alpha=0.16,
            label="MA60-200帶",
        )

    vol_colors: list[str] = []
    for k, (_, row) in enumerate(view.iterrows()):
        up = row["close"] >= row["open"]
        col = "#3dba7a" if up else "#e35d5d"
        ax.vlines(k, row["low"], row["high"], color=col, linewidth=0.8)
        body_lo = min(row["open"], row["close"])
        body_h = max(abs(row["close"] - row["open"]), (row["high"] - row["low"]) * 0.02)
        ax.add_patch(plt.Rectangle((k - 0.34, body_lo), 0.68, body_h, facecolor=col, edgecolor=col, linewidth=0))
        vol_colors.append("#3dba7a88" if up else "#e35d5d88")

    axv.bar(xs, view["volume"].to_numpy(float), width=0.76, color=vol_colors, linewidth=0)
    for n, color in MA_COLORS.items():
        col = f"ma{n}"
        if col in view.columns:
            lw = 1.3 if n in (60, 99, 120, 200) else 0.9
            ax.plot(xs, view[col].to_numpy(float), color=color, linewidth=lw, label=f"MA{n}", alpha=0.9)

    peak_x = sig.peak_idx - left
    entry_x = sig.bar_idx - left
    exit_x = trade.exit_idx - left

    ax.axvline(entry_x, color="#f59e0b", linewidth=0.9, linestyle="--", alpha=0.85)
    ax.hlines(sig.stop, max(0, entry_x - sig.below_bars), exit_x, colors="#ef4444", linestyles=":", linewidth=1.0, label="SL")
    ax.hlines(sig.tp1, entry_x, exit_x, colors="#38bdf8", linestyles="--", linewidth=0.9, label="TP1(2R)")
    ax.scatter([peak_x], [sig.peak_high], color="#fb7185", marker="v", s=38, zorder=6)
    ax.scatter([entry_x], [sig.entry], color="#f59e0b", s=42, zorder=6)
    if trade.tp1_idx is not None:
        tp1_x = trade.tp1_idx - left
        if 0 <= tp1_x < len(view):
            ax.scatter([tp1_x], [sig.tp1], color="#38bdf8", s=36, zorder=6)
    ax.scatter([exit_x], [trade.exit_price], color="#34d399" if trade.pnl_net_pct > 0 else "#f87171", s=44, zorder=6)

    ax.set_title(
        f"{sig.symbol} 5m糾結假突破破帶空  {sig.timestamp[0:16].replace('T', ' ')}  "
        f"{trade.pnl_net_pct:+.2f}% ({trade.r_mult:+.2f}R)  [{trade.exit_reason}]  {_mtf_badge(sig)}",
        color="#e8f0ea",
        fontsize=10.0,
    )
    ax.legend(loc="upper left", fontsize=7.3, frameon=False, labelcolor="#c9d7cf", ncol=5)
    step = max(1, len(view) // 7)
    ticks = list(range(0, len(view), step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([view.index[k].strftime("%m-%d %H:%M") for k in ticks])
    ax.grid(color="#24302b", linewidth=0.5)
    axv.grid(color="#24302b", linewidth=0.4)
    fig.tight_layout(pad=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_html(
    path: Path,
    *,
    trades: list[Trade],
    stats: dict[str, Any],
    funnel: dict[str, int],
    cfg: StrategyConfig,
    meta: dict[str, Any],
    chart_rels: dict[int, str],
    comparisons: list[dict[str, Any]],
) -> None:
    comp_rows = []
    for row in comparisons:
        cls = "up" if row["sum_r"] > 0 else "dn"
        oos = row.get("oos") or {}
        oos_txt = (
            f"{oos.get('n', 0)} 筆 / {oos.get('win_rate', 0):.1f}% / {oos.get('sum_r', 0):+.1f}R / PF {oos.get('pf', 0):.2f}"
            if oos
            else "—"
        )
        comp_rows.append(
            "<tr>"
            f"<td><b>{escape(row['preset'])}</b><br><span class='muted'>{escape(row['label'])}</span></td>"
            f"<td>{row['n']}</td>"
            f"<td>{row['win_rate']:.1f}%</td>"
            f"<td class='{cls}'>{row['avg_net']:+.2f}%</td>"
            f"<td class='{cls}'>{row['sum_net']:+.1f}%</td>"
            f"<td class='{cls}'>{row['sum_r']:+.1f}R</td>"
            f"<td>{row['max_dd_r']:.1f}R</td>"
            f"<td>{row['pf']:.2f}</td>"
            f"<td>{escape(oos_txt)}</td>"
            "</tr>"
        )

    rows = []
    for i, t in enumerate(trades, 1):
        cls = "up" if t.pnl_net_pct > 0 else "dn"
        s = t.signal
        rows.append(
            "<tr>"
            f"<td>{i}</td>"
            f"<td>{escape(s.symbol)}</td>"
            f"<td>{escape(s.timestamp[0:16].replace('T', ' '))}</td>"
            f"<td>{_fmt_px(s.entry)}</td>"
            f"<td>{_fmt_px(s.stop)} ({s.risk_pct:.2f}%)</td>"
            f"<td>+{s.fakeout_pct:.2f}% / 帶寬{s.cur_ribbon_spread_pct:.2f}%</td>"
            f"<td>{escape(_mtf_badge(s))}</td>"
            f"<td>{escape(t.exit_reason)}</td>"
            f"<td class='{cls}'>{t.pnl_net_pct:+.2f}%</td>"
            f"<td class='{cls}'>{t.r_mult:+.2f}R</td>"
            "</tr>"
        )

    cards = []
    for i, t in enumerate(trades):
        rel = chart_rels.get(i)
        if not rel:
            continue
        cls = "up" if t.pnl_net_pct > 0 else "dn"
        s = t.signal
        cards.append(
            "<article class='card'>"
            f"<h3>{escape(s.symbol)} · {escape(s.timestamp[0:16].replace('T', ' '))} "
            f"<span class='{cls}'>{t.pnl_net_pct:+.2f}% ({t.r_mult:+.2f}R)</span></h3>"
            f"<p>進場 {_fmt_px(s.entry)}　假突破高 {_fmt_px(s.peak_high)}（超出帶上緣 +{s.fakeout_pct:.2f}%）　"
            f"破帶壓盤 {s.below_bars} 根　停損 {_fmt_px(s.stop)}（{s.risk_pct:.2f}%）　TP1(2R) {_fmt_px(s.tp1)}　出場 {_fmt_px(t.exit_price)} [{escape(t.exit_reason)}]<br>"
            f"長均線帶 [{_fmt_px(s.ribbon_lo)}, {_fmt_px(s.ribbon_hi)}]（帶寬 {s.cur_ribbon_spread_pct:.2f}%，前最小 {s.pre_ribbon_spread_pct:.2f}%）　"
            f"多週期：{escape(_mtf_badge(s))}（1H收 {_fmt_px(s.c_1h)} vs MA60 {_fmt_px(s.ma60_1h)}｜4H收 {_fmt_px(s.c_4h)} vs MA25 {_fmt_px(s.ma25_4h)}）　ATR {s.atr_pct:.2f}%</p>"
            f"<img src='{escape(rel)}' alt='{escape(s.symbol)}' />"
            "</article>"
        )

    reasons = "、".join(f"{k} {v}" for k, v in stats.get("reasons", {}).items()) or "—"
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>幣安 5m 均線糾結假突破破帶做空回測（SOXL 型）</title>
<style>
:root {{ --bg:#0f1412; --ink:#e8f0ea; --muted:#8aa193; --line:#2a3832; --up:#3dba7a; --dn:#e35d5d; --accent:#f0c14a; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:"WenQuanYi Micro Hei","Noto Sans CJK TC",sans-serif; background:var(--bg); color:var(--ink); }}
.wrap {{ max-width:1080px; margin:0 auto; padding:20px 14px 52px; }}
h1 {{ font-size:1.45rem; margin:0 0 8px; }}
h2 {{ font-size:1.15rem; margin:24px 0 10px; }}
p, li {{ color:var(--muted); line-height:1.6; }}
.muted {{ color:var(--muted); font-size:.78rem; }}
.stats {{ display:grid; grid-template-columns:repeat(2,1fr); gap:8px; margin:14px 0; }}
.stat {{ border:1px solid var(--line); padding:10px; border-radius:6px; }}
.stat b {{ display:block; color:var(--ink); font-size:1.15rem; margin-top:4px; }}
table {{ width:100%; border-collapse:collapse; font-size:.80rem; margin-bottom:14px; }}
th, td {{ border-bottom:1px solid var(--line); padding:7px 5px; text-align:left; vertical-align:top; }}
.up {{ color:var(--up); }} .dn {{ color:var(--dn); }}
.card {{ border:1px solid var(--line); padding:12px; margin:12px 0; border-radius:6px; }}
.card h3 {{ margin:0 0 6px; font-size:1.02rem; }}
.card p {{ margin:0 0 8px; font-size:.83rem; }}
img {{ width:100%; height:auto; background:#0b100e; border-radius:4px; }}
@media (min-width:720px) {{ .stats {{ grid-template-columns:repeat(4,1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
<h1>幣安 5m 均線糾結假突破 → 破帶轉空加速回測（SOXL 12/28 型）</h1>
<p>區間 {escape(meta['start'])} → {escape(meta['end'])}（台北）。宇宙 {meta['symbols']} 檔（{escape(meta['scope'])}）。目前檢視版本：<b>{escape(cfg.name)}</b> — {escape(cfg.label)}。</p>
<p>零未來函數驗證：15m / 1H / 4H 指標僅讀取已收盤大週期 K 棒；美股週末休市採 <code>America/New_York</code>（週五 17:00 ET ～ 週日 18:00 ET）自動對齊夏冬令。停損置於長均線帶上緣（MA60–200）上方 0.1%，已扣來回 0.08% 手續費，同根先判停損。</p>
<div class="stats">
  <div class="stat">筆數<b>{stats['n']}</b></div>
  <div class="stat">勝率<b>{stats['win_rate']:.1f}%</b></div>
  <div class="stat">扣費平均<b>{stats['avg_net']:+.2f}%</b></div>
  <div class="stat">扣費加總<b>{stats['sum_net']:+.1f}%</b></div>
  <div class="stat">總 R 倍數<b>{stats['sum_r']:+.1f}R</b></div>
  <div class="stat">每筆平均 R<b>{stats['avg_r']:+.2f}R</b></div>
  <div class="stat">最大回撤 R<b>{stats['max_dd_r']:.1f}R</b></div>
  <div class="stat">獲利因子 PF<b>{stats['pf']:.2f}</b></div>
</div>
<p>出場分布：{escape(reasons)}。最佳 {stats['best']:+.2f}%　最差 {stats['worst']:+.2f}%。進場後均報酬：1h {_fmt_pct(stats['fwd_1h'])}、2h {_fmt_pct(stats['fwd_2h'])}、4h {_fmt_pct(stats['fwd_4h'])}。</p>
<p>漏斗：可判斷 {funnel.get('ready', 0)} → 短均下穿長帶強陰 {funnel.get('short_stack_under_ribbon', 0)} → 壓盤破底 {funnel.get('shelf_breakdown', 0)} → 前段糾結假突破確認 {funnel.get('fakeout_confirmed', 0)} → 多週期通過 {funnel.get('mtf_pass', 0)} → 進場 {funnel.get('taken', 0)}。</p>
{("<h2>版本對照（含後半 35% 樣本外 OOS 驗證，切分點 " + escape(meta['split_oos']) + "）</h2><table><thead><tr><th>版本</th><th>筆數</th><th>勝率</th><th>平均淨%</th><th>總淨%</th><th>總R</th><th>最大回撤</th><th>PF</th><th>樣本外 OOS</th></tr></thead><tbody>" + "".join(comp_rows) + "</tbody></table>") if comp_rows else ""}
<h2>全部成交明細（{escape(cfg.name)}）</h2>
<table>
<thead><tr><th>#</th><th>標的</th><th>進場時間</th><th>進場價</th><th>停損(風險)</th><th>假突破/帶寬</th><th>多週期</th><th>出場</th><th>淨損益</th><th>R</th></tr></thead>
<tbody>
{"".join(rows) or "<tr><td colspan='10'>此區間無訊號</td></tr>"}
</tbody>
</table>
<h2>K 線圖（優先顯示 SOXLUSDT 與較大波動筆數）</h2>
{"".join(cards) or "<p>無圖表。</p>"}
</div>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def run_backtest(
    *,
    symbols: list[str],
    days: int,
    preset: str,
    compare: bool,
    html_path: Path | None,
    cache_dir: Path | None,
    scope_label: str,
) -> dict[str, Any]:
    end = datetime.now(TPE)
    start = end - timedelta(days=days)
    eval_start = pd.Timestamp(start)
    split_ts = pd.Timestamp(start + timedelta(days=int(days * 0.65)))

    print(
        f"scope={scope_label} ({len(symbols)} symbols)  window={start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} TPE",
        flush=True,
    )

    frames: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}

    def _load(sym: str) -> tuple[str, pd.DataFrame | None, str | None]:
        try:
            df = fetch_klines_days(sym, days=days, end_dt=end, cache_dir=cache_dir)
            if len(df) < WARMUP + 10:
                return sym, None, "too_short"
            return sym, add_indicators(df), None
        except Exception as exc:  # noqa: BLE001
            return sym, None, str(exc)[:140]

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(_load, s) for s in symbols]
        done = 0
        for fut in as_completed(futs):
            sym, df, err = fut.result()
            done += 1
            if df is None:
                errors[sym] = err or "empty"
            else:
                frames[sym] = df
            if done % 10 == 0 or done == len(symbols):
                print(f"  fetched {done}/{len(symbols)} ok={len(frames)} err={len(errors)}", flush=True)

    def _eval_cfg(c: StrategyConfig) -> tuple[list[Trade], list[pd.DataFrame], dict[str, int], dict[str, Any]]:
        funnel: dict[str, int] = {}
        all_trades: list[Trade] = []
        all_frames: list[pd.DataFrame] = []
        for sym, df in frames.items():
            sigs = detect_signals(df, sym, c, eval_start=eval_start, funnel=funnel)
            sim = simulate(df, sigs, c)
            for t in sim:
                all_trades.append(t)
                all_frames.append(df)
        order = sorted(range(len(all_trades)), key=lambda idx: all_trades[idx].signal.timestamp)
        all_trades = [all_trades[idx] for idx in order]
        all_frames = [all_frames[idx] for idx in order]
        return all_trades, all_frames, funnel, summarize(all_trades)

    comparisons: list[dict[str, Any]] = []
    chosen_cfg = PRESETS[preset]
    chosen_trades: list[Trade] = []
    chosen_frames: list[pd.DataFrame] = []
    chosen_funnel: dict[str, int] = {}
    chosen_stats: dict[str, Any] = {}

    preset_list = list(PRESETS.keys()) if compare else [preset]
    for pname in preset_list:
        c = PRESETS[pname]
        tr, fr, fn, st = _eval_cfg(c)
        oos_trades = [t for t in tr if pd.Timestamp(t.signal.timestamp) >= split_ts]
        oos_st = summarize(oos_trades)
        comparisons.append(
            {
                "preset": pname,
                "label": c.label,
                **st,
                "oos": oos_st,
            }
        )
        print(
            f"[{pname:10s}] n={st['n']:3d}  WR={st['win_rate']:5.1f}%  avg={st['avg_net']:+5.2f}%  "
            f"sum={st['sum_net']:+6.1f}%  sumR={st['sum_r']:+5.1f}R  DD={st['max_dd_r']:4.1f}R  PF={st['pf']:4.2f}  "
            f"| OOS({split_ts:%m-%d}~): n={oos_st['n']:2d} WR={oos_st['win_rate']:5.1f}% sumR={oos_st['sum_r']:+5.1f}R PF={oos_st['pf']:4.2f}",
            flush=True,
        )
        if pname == preset:
            chosen_trades, chosen_frames, chosen_funnel, chosen_stats = tr, fr, fn, st

    if html_path is not None:
        out_dir = html_path.parent
        img_dir = out_dir / "img"
        if img_dir.exists():
            for old in img_dir.glob("*.png"):
                old.unlink()
        chart_rels: dict[int, str] = {}
        rank = sorted(
            range(len(chosen_trades)),
            key=lambda i: (
                0 if chosen_trades[i].signal.symbol == "SOXLUSDT" else 1,
                -abs(chosen_trades[i].pnl_net_pct),
            ),
        )
        for rank_no, i in enumerate(rank[:MAX_CHARTS], 1):
            t = chosen_trades[i]
            stamp = t.signal.timestamp[0:16].replace("-", "").replace("T", "_").replace(":", "")
            name = f"t{rank_no:02d}_{t.signal.symbol}_{stamp}.png"
            render_chart(chosen_frames[i], t, img_dir / name)
            chart_rels[i] = f"img/{name}"
        meta = {
            "start": start.strftime("%Y-%m-%d %H:%M"),
            "end": end.strftime("%Y-%m-%d %H:%M"),
            "symbols": len(frames),
            "scope": scope_label,
            "days": days,
            "split_oos": split_ts.strftime("%Y-%m-%d %H:%M"),
        }
        write_html(
            html_path,
            trades=chosen_trades,
            stats=chosen_stats,
            funnel=chosen_funnel,
            cfg=chosen_cfg,
            meta=meta,
            chart_rels=chart_rels,
            comparisons=comparisons,
        )
        payload = {
            "meta": meta,
            "preset": preset,
            "comparisons": comparisons,
            "funnel": chosen_funnel,
            "stats": chosen_stats,
            "errors": errors,
            "trades": [
                {
                    **{k: v for k, v in asdict(t).items() if k != "signal"},
                    "signal": asdict(t.signal),
                }
                for t in chosen_trades
            ],
        }
        (out_dir / "hits.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report written: {html_path}", flush=True)

    return {
        "stats": chosen_stats,
        "comparisons": comparisons,
        "trades": chosen_trades,
        "funnel": chosen_funnel,
    }


def _telegram_send(text: str, photo: Path | None = None) -> bool:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN).strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or TELEGRAM_CHAT_ID).strip()
    if not token or not chat_id:
        return False
    sess = _session()
    try:
        if photo and photo.exists():
            with open(photo, "rb") as f:
                r = sess.post(
                    f"https://api.telegram.org/bot{token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": text[:1024], "parse_mode": "HTML"},
                    files={"photo": f},
                    timeout=25,
                )
            if r.ok:
                return True
        r = sess.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:3900], "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=20,
        )
        return bool(r.ok)
    except requests.RequestException:
        return False


def _load_seen() -> set[str]:
    if not SEEN_PATH.exists():
        return set()
    try:
        return set(json.loads(SEEN_PATH.read_text(encoding="utf-8")))
    except Exception:
        return set()


def _save_seen(seen: set[str]) -> None:
    SEEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEEN_PATH.write_text(json.dumps(sorted(seen)[-2000:], ensure_ascii=False), encoding="utf-8")


def run_watch(symbols: list[str], preset: str, once: bool, test_tg: bool) -> None:
    if test_tg:
        ok = _telegram_send("幣安 5m 均線糾結假突破破帶做空監控測試成功")
        print("telegram test:", "ok" if ok else "failed (check TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
        return

    cfg = PRESETS[preset]
    seen = _load_seen()
    print(f"watching {len(symbols)} symbols on 5m close  preset={cfg.name} ({cfg.label})", flush=True)

    while True:
        now = datetime.now(TPE)
        hits = 0
        warns = 0
        for sym in symbols:
            try:
                df5 = fetch_latest_klines(sym, "5m", limit=300)
                if len(df5) < WARMUP + 2:
                    continue
                df15 = fetch_latest_klines(sym, "15m", limit=150)
                df1h = fetch_latest_klines(sym, "1h", limit=80)
                df4h = fetch_latest_klines(sym, "4h", limit=40)
                df = add_indicators(df5, df15=df15, df1h=df1h, df4h=df4h)
                last_i = len(df) - 1
                last_ts = df.index[last_i].isoformat()

                # 1. 正式破帶轉空加速訊號
                sigs = detect_signals(df, sym, cfg, eval_start=df.index[last_i])
                if sigs:
                    sig = sigs[-1]
                    key = f"ENTRY|{cfg.name}|{sym}|{sig.timestamp}"
                    if key not in seen:
                        seen.add(key)
                        hits += 1
                        msg = (
                            f"<b>[5m糾結假突破破帶空] {sym} ({cfg.name})</b>\n"
                            f"時間：{sig.timestamp[0:16].replace('T', ' ')} TPE\n"
                            f"共振：{_mtf_badge(sig)}（1H {_fmt_px(sig.c_1h)}/{_fmt_px(sig.ma60_1h)}｜4H {_fmt_px(sig.c_4h)}/{_fmt_px(sig.ma25_4h)}）\n"
                            f"進場：<code>{_fmt_px(sig.entry)}</code>　停損：<code>{_fmt_px(sig.stop)}</code> ({sig.risk_pct:.2f}%)\n"
                            f"TP1(2R 平半保本)：<code>{_fmt_px(sig.tp1)}</code>　餘倉追蹤：5m MA25 (<code>{_fmt_px(sig.ma25)}</code>)\n"
                            f"假突破高：{_fmt_px(sig.peak_high)} (+{sig.fakeout_pct:.2f}%)　長帶寬：{sig.cur_ribbon_spread_pct:.2f}%　壓盤：{sig.below_bars} 根"
                        )
                        print(msg.replace("<b>", "").replace("</b>", "").replace("<code>", "").replace("</code>", ""), flush=True)
                        _telegram_send(msg)

                # 2. 階段一預警（長黑一次貫穿全部均線帶）
                warn = detect_early_warning(df, last_i)
                if warn:
                    wkey = f"WARN|{sym}|{last_ts}"
                    if wkey not in seen:
                        seen.add(wkey)
                        warns += 1
                        wmsg = (
                            f"<b>[假突破貫穿破帶預警] {sym} 5m 長黑收破全均線帶</b>\n"
                            f"時間：{last_ts[0:16].replace('T', ' ')} TPE　收盤：<code>{_fmt_px(warn['close'])}</code>\n"
                            f"假突破高：{_fmt_px(warn['peak_high'])} (+{warn['fakeout_pct']:.2f}%)　長均帶寬：{warn['ribbon_spread_pct']:.2f}%\n"
                            f"留意後續壓在長均線帶 ({_fmt_px(warn['ribbon_lo'])}) 下方、短均下穿後破底觸發進場"
                        )
                        print(wmsg.replace("<b>", "").replace("</b>", "").replace("<code>", "").replace("</code>", ""), flush=True)
                        _telegram_send(wmsg)
            except Exception as exc:  # noqa: BLE001
                print(f"  warn {sym}: {exc}", flush=True)

        _save_seen(seen)
        print(f"[{now:%H:%M:%S}] scan done: entries={hits} early_warns={warns}", flush=True)
        if once:
            break
        now_s = time.time()
        sleep_s = (300 - (int(now_s) % 300)) + 4
        time.sleep(sleep_s)


def main() -> None:
    ap = argparse.ArgumentParser(description="幣安 5m 均線糾結假突破破帶做空（SOXL 型）回測與監看")
    sub = ap.add_subparsers(dest="cmd")

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--symbol", action="append", default=[], help="指定標的（可重複，如 --symbol SOXLUSDT）")
        p.add_argument("--universe", choices=["tradfi", "crypto", "all"], default="tradfi")
        p.add_argument("--top", type=int, default=25, help="依 24h 成交額取前 N 檔（0=不限）")
        p.add_argument("--preset", choices=list(PRESETS.keys()), default="mtf_1h4h")

    _add_common(ap)
    ap.add_argument("--days", type=int, default=60, help="回測天數")
    ap.add_argument("--compare", action="store_true", help="同時對照全部版本（含樣本外 OOS）")
    ap.add_argument("--pages", action="store_true", help="輸出 HTML 與圖表到 docs/binance-5m-soxl-fakeout-short/")
    ap.add_argument("--html", type=Path, default=None, help="自訂 HTML 輸出路徑")
    ap.add_argument("--cache-dir", type=Path, default=None, help="選配本地 K 線快取目錄")

    pw = sub.add_parser("watch", help="即時 5m 收盤監看與 Telegram 推播")
    _add_common(pw)
    pw.add_argument("--once", action="store_true", help="僅掃描剛收盤這根 5m K 線")
    pw.add_argument("--test", action="store_true", help="測試 Telegram 推播")

    args = ap.parse_args()
    if args.symbol:
        syms = [s.upper() for s in args.symbol]
        scope_label = ",".join(syms)
    else:
        syms = fetch_universe(mode=args.universe, top=args.top)
        scope_label = f"{args.universe} top {len(syms)}"

    if args.cmd == "watch":
        run_watch(syms, preset=args.preset, once=args.once, test_tg=args.test)
        return

    html_path = PAGES if args.pages else args.html
    run_backtest(
        symbols=syms,
        days=args.days,
        preset=args.preset,
        compare=args.compare,
        html_path=html_path,
        cache_dir=args.cache_dir,
        scope_label=scope_label,
    )


if __name__ == "__main__":
    main()
