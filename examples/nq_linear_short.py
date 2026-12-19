#!/usr/bin/env python3
"""NQ 一分 K 線性空 — 對齊 pinescript/nq_linear_short_1m.pine。

多頭排列創四小時高 → 回測 MA10 不過高 → 收盤跌破 MA20（但不一根灌穿 MA30），
且峰距 MA200 ≥ 100 點，做空。停損在四小時高；摸到 MA120 後停損移到成本；
停利碰到 MA200，或靠近 MA200 出現長下影。

用法:
  python3 examples/nq_linear_short.py
  python3 examples/nq_linear_short.py --period 7d --html output/nq_linear_short.html
  python3 examples/nq_linear_short.py --period 7d --pages
"""

from __future__ import annotations

import argparse
import base64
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
PAGES_DIR = REPO_ROOT / "docs" / "nq-linear-short"
POINT_VALUE = 20.0
COMMISSION_RT = 5.0  # $2.5 / side

MA_COLORS = {
    5: "#f0b429",
    10: "#ff7a00",
    20: "#e63946",
    30: "#00b4d8",
    60: "#9b5de5",
    120: "#2a9d8f",
    200: "#264653",
}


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


def _flatten_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    rename = {c: str(c).title() for c in df.columns}
    out = df.rename(columns=rename)
    need = {"Open", "High", "Low", "Close"}
    missing = need - set(out.columns)
    if missing:
        lower = {str(c).lower(): c for c in df.columns}
        for name in list(missing):
            src = lower.get(name.lower())
            if src is not None:
                out[name] = df[src]
                missing.discard(name)
    if missing:
        raise ValueError(f"DataFrame 缺少欄位: {missing}")
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    return out[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def load_yfinance(symbol: str = "NQ=F", interval: str = "1m", period: str = "7d") -> pd.DataFrame:
    df = yf.download(symbol, interval=interval, period=period, progress=False, auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    return _flatten_ohlc(df).dropna()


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
            chunks.append(_flatten_ohlc(part))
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
        df = load_yahoo_intraday(symbol, interval, start, end, chunk_days=7)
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


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    work = df[["Open", "High", "Low", "Close"]].copy()
    work["Volume"] = df["Volume"] if "Volume" in df.columns else 0.0
    out = work.resample(rule, label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def resample_1h(df: pd.DataFrame) -> pd.DataFrame:
    """把 1m 合成 1h（bar 起點對齊整點，不含未收盤小時）。"""
    return resample_ohlc(df, "1h")


def resample_5m(df: pd.DataFrame) -> pd.DataFrame:
    """把 1m 合成 5m。"""
    return resample_ohlc(df, "5min")


def map_closed_htf(
    df: pd.DataFrame,
    df_htf: pd.DataFrame,
    column: str,
    bar_delta: pd.Timedelta,
) -> np.ndarray:
    """每個低週期 bar 對到已經收盤的最近一根高週期，不看未來。"""
    out = np.full(len(df), np.nan, dtype=float)
    if df.empty or df_htf is None or df_htf.empty or column not in df_htf.columns:
        return out
    ends = df_htf.index + bar_delta
    vals = df_htf[column].to_numpy(float)
    j = 0
    n_h = len(ends)
    for i, ts in enumerate(df.index):
        while j + 1 < n_h and ends[j + 1] <= ts:
            j += 1
        if j < n_h and ends[j] <= ts:
            out[i] = vals[j]
    return out


def map_closed_1h(df: pd.DataFrame, df_1h: pd.DataFrame, column: str = "Close") -> np.ndarray:
    return map_closed_htf(df, df_1h, column, pd.Timedelta(hours=1))


def add_mas(df_htf: pd.DataFrame, periods: Sequence[int] = (5, 10, 20, 60, 200)) -> pd.DataFrame:
    out = df_htf.copy()
    close = out["Close"].astype(float)
    for n in periods:
        out[f"ma{n}"] = close.rolling(n, min_periods=n).mean()
    return out


def add_1h_mas(df_1h: pd.DataFrame, periods: Sequence[int] = (5, 10, 20, 60, 200)) -> pd.DataFrame:
    return add_mas(df_1h, periods)


# ---------------------------------------------------------------------------
# Strategy (bar-by-bar, matches Pine process_orders_on_close)
# ---------------------------------------------------------------------------


@dataclass
class Signal:
    entry_idx: int
    entry_price: float
    stop_price: float
    peak_idx: int
    peak_high: float
    peak_ma200: float
    retest_idx: int
    bounce_hi: float
    ma5: float
    ma10: float
    ma20: float
    ma30: float
    ma60: float
    ma120: float
    ma200: float
    h1_close: float = float("nan")
    h1_ma20: float = float("nan")

    @property
    def peak_dist(self) -> float:
        return self.peak_high - self.peak_ma200

    @property
    def risk(self) -> float:
        return self.stop_price - self.entry_price


@dataclass
class TradeResult:
    signal: Signal
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    stop_price: float
    pnl_points: float
    exit_reason: str


@dataclass
class LinearShortParams:
    ma5: int = 5
    ma10: int = 10
    ma20: int = 20
    ma30: int = 30
    ma60: int = 60
    ma120: int = 120
    ma200: int = 200
    lookback4h: int = 240
    stop_buf: float = 0.0
    min_peak_dist: float = 100.0
    near_ma200: float = 15.0
    hold_ma30_on_break: bool = True  # 破 MA20 當根收盤仍在 MA30 上，避免長黑直接追底
    be_at_ma120: bool = True  # 低點摸到 MA120 後，下一根起停損移到進場價
    require_above_ma200: bool = True  # 進場收盤須在 MA200 之上；原始規則設 False
    min_rr: float = 0.0  # 進場到 MA200 的空間 / 停損距離，0 表示不濾
    max_risk: float = 0.0  # 停損距離上限，0 表示不濾
    avoid_premarket: bool = False  # 跳過 05:00–09:30 ET
    min_lower_wick: float = 3.0
    wick_body_ratio: float = 3.0
    wick_range_ratio: float = 0.55
    # 把 NQ 點數門檻換成價格百分比後再用。0 表示仍用上面的點數。
    price_pct: bool = False
    min_peak_dist_pct: float = 0.0
    near_ma200_pct: float = 0.0
    min_lower_wick_pct: float = 0.0
    stop_buf_pct: float = 0.0
    wick_floor_pct: float = 0.0


def long_lower_wick(
    open_: float,
    high: float,
    low: float,
    close: float,
    *,
    min_lower_wick: float = 3.0,
    wick_body_ratio: float = 3.0,
    wick_range_ratio: float = 0.55,
    floor: float = 0.25,
) -> bool:
    body = max(abs(close - open_), floor)
    body_bot = min(open_, close)
    lower = body_bot - low
    bar_range = max(high - low, floor)
    return lower >= min_lower_wick and (
        lower >= wick_body_ratio * body or lower / bar_range >= wick_range_ratio
    )


def summarize_trades(trades: Sequence[TradeResult]) -> dict:
    pnls = [float(t.pnl_points) for t in trades]
    n = len(pnls)
    wins = sum(1 for p in pnls if p > 0)
    by_reason: Dict[str, List[float]] = {}
    for t in trades:
        by_reason.setdefault(t.exit_reason, []).append(float(t.pnl_points))
    return {
        "count": n,
        "wins": wins,
        "win_rate": 100.0 * wins / n if n else 0.0,
        "total_points": float(sum(pnls)),
        "pnl": float(sum(pnls)),
        "n": n,
        "by_reason": {
            r: {"n": len(v), "wins": sum(1 for p in v if p > 0), "pnl": float(sum(v))}
            for r, v in sorted(by_reason.items())
        },
    }


def run_linear_short(
    df: pd.DataFrame,
    params: LinearShortParams | None = None,
    funnel: Optional[Dict[str, int]] = None,
) -> List[TradeResult]:
    """逐 K 狀態機，對齊 Pine：process_orders_on_close、進場當根不檢查出場。"""
    p = params or LinearShortParams()
    o = df["Open"].to_numpy(float)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    n = len(c)
    if n == 0:
        return []

    ma5 = sma(c, p.ma5)
    ma10 = sma(c, p.ma10)
    ma20 = sma(c, p.ma20)
    ma30 = sma(c, p.ma30)
    ma60 = sma(c, p.ma60)
    ma120 = sma(c, p.ma120)
    ma200 = sma(c, p.ma200)
    high4h = pd.Series(h).rolling(p.lookback4h, min_periods=p.lookback4h).max().to_numpy(float)
    df_1h = add_1h_mas(resample_1h(df))
    h1_close = map_closed_1h(df, df_1h, "Close")
    h1_ma20 = map_closed_1h(df, df_1h, "ma20")

    fun = funnel if funnel is not None else {}

    def bump(key: str) -> None:
        fun[key] = fun.get(key, 0) + 1

    def bull_stack(i: int) -> bool:
        vals = (ma5[i], ma10[i], ma20[i], ma30[i], ma60[i], ma120[i], ma200[i])
        if any(np.isnan(v) for v in vals):
            return False
        return vals[0] > vals[1] > vals[2] > vals[3] > vals[4] > vals[5] > vals[6]

    def made_4h_high(i: int) -> bool:
        if i < 1 or np.isnan(high4h[i]):
            return False
        return bool(h[i] == high4h[i] and h[i] > h[i - 1])

    def reset_setup() -> tuple:
        return 0, float("nan"), float("nan"), float("nan"), -1, -1

    st = 0
    peak_high = float("nan")
    peak_ma200 = float("nan")
    bounce_hi = float("nan")
    peak_idx = -1
    retest_idx = -1
    position = 0
    just_closed = False
    hit_ma120 = False
    open_sig: Optional[Signal] = None
    trades: List[TradeResult] = []
    warmup = max(p.ma200, p.lookback4h)

    for i in range(warmup, n):
        if just_closed:
            st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
            just_closed = False
            hit_ma120 = False
            continue

        if position == 0:
            if st == 0:
                if made_4h_high(i) and bull_stack(i):
                    st = 1
                    peak_high = float(h[i])
                    peak_ma200 = float(ma200[i])
                    bounce_hi = float("nan")
                    peak_idx = i
                    retest_idx = -1
                    bump("made_high")
            elif st == 1:
                if made_4h_high(i) and bull_stack(i) and h[i] > peak_high:
                    peak_high = float(h[i])
                    peak_ma200 = float(ma200[i])
                    peak_idx = i
                    bump("higher_high")
                if l[i] <= ma10[i]:
                    st = 2
                    bounce_hi = float(h[i])
                    retest_idx = i
                    bump("retest")
                if c[i] < ma60[i] and not bull_stack(i):
                    bump("cancel_stack")
                    st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
            elif st == 2:
                bounce_hi = float(max(bounce_hi if not np.isnan(bounce_hi) else h[i], h[i]))
                if h[i] > peak_high:
                    bump("cancel_new_high")
                    st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
                else:
                    broke = (
                        i >= 1
                        and not np.isnan(ma20[i])
                        and not np.isnan(ma20[i - 1])
                        and c[i - 1] >= ma20[i - 1]
                        and c[i] < ma20[i]
                    )
                    if broke:
                        bump("break_ma20")
                        if p.price_pct:
                            need = float(peak_ma200) * p.min_peak_dist_pct
                            peak_dist_ok = (
                                not np.isnan(peak_high)
                                and not np.isnan(peak_ma200)
                                and peak_ma200 > 0
                                and (peak_high - peak_ma200) >= need
                            )
                            stop = float(peak_high * (1.0 + p.stop_buf_pct))
                        else:
                            peak_dist_ok = (
                                not np.isnan(peak_high)
                                and not np.isnan(peak_ma200)
                                and (peak_high - peak_ma200) >= p.min_peak_dist
                            )
                            stop = float(peak_high + p.stop_buf)
                        if peak_dist_ok:
                            sig = Signal(
                                entry_idx=i,
                                entry_price=float(c[i]),
                                stop_price=stop,
                                peak_idx=peak_idx,
                                peak_high=float(peak_high),
                                peak_ma200=float(peak_ma200),
                                retest_idx=retest_idx,
                                bounce_hi=float(bounce_hi),
                                ma5=float(ma5[i]),
                                ma10=float(ma10[i]),
                                ma20=float(ma20[i]),
                                ma30=float(ma30[i]),
                                ma60=float(ma60[i]),
                                ma120=float(ma120[i]),
                                ma200=float(ma200[i]),
                                h1_close=float(h1_close[i]),
                                h1_ma20=float(h1_ma20[i]),
                            )
                            reward = float(c[i] - ma200[i])
                            rr = reward / sig.risk if sig.risk > 0 else 0.0
                            mins = df.index[i].hour * 60 + df.index[i].minute
                            premarket = 5 * 60 <= mins < 9 * 60 + 30
                            if sig.risk <= 0:
                                bump("skip_bad_risk")
                                st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
                            elif p.require_above_ma200 and reward <= 0:
                                bump("skip_below_ma200")
                                st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
                            elif p.hold_ma30_on_break and c[i] < ma30[i]:
                                bump("skip_pierce_ma30")
                                st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
                            elif p.max_risk > 0 and sig.risk > p.max_risk:
                                bump("skip_risk")
                                st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
                            elif p.min_rr > 0 and rr < p.min_rr:
                                bump("skip_rr")
                                st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
                            elif p.avoid_premarket and premarket:
                                bump("skip_premarket")
                                st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
                            else:
                                position = -1
                                open_sig = sig
                                hit_ma120 = False
                                st = 3
                                bump("taken")
                        else:
                            bump("skip_dist")
                            st, peak_high, peak_ma200, bounce_hi, peak_idx, retest_idx = reset_setup()
            continue

        # 持倉中：進場當根不檢查（對齊 Pine position_size 仍為 0）
        assert open_sig is not None
        stop = (
            min(open_sig.stop_price, open_sig.entry_price)
            if (p.be_at_ma120 and hit_ma120)
            else open_sig.stop_price
        )
        reason = ""
        exit_price = float(c[i])
        if h[i] >= stop:
            reason = (
                "be"
                if (p.be_at_ma120 and hit_ma120 and stop <= open_sig.entry_price + 1e-9)
                else "stop"
            )
            exit_price = float(stop)
        elif l[i] <= ma200[i]:
            reason = "ma200"
            exit_price = float(c[i])
        else:
            if p.price_pct:
                near_band = (
                    ma200[i] > 0
                    and l[i] >= ma200[i]
                    and (l[i] - ma200[i]) <= ma200[i] * p.near_ma200_pct
                )
                wick_floor = max(float(c[i]) * p.wick_floor_pct, 1e-8)
                min_wick = float(c[i]) * p.min_lower_wick_pct
            else:
                near_band = l[i] >= ma200[i] and (l[i] - ma200[i]) <= p.near_ma200
                wick_floor = 0.25
                min_wick = p.min_lower_wick
            if near_band and long_lower_wick(
                o[i], h[i], l[i], c[i],
                min_lower_wick=min_wick,
                wick_body_ratio=p.wick_body_ratio,
                wick_range_ratio=p.wick_range_ratio,
                floor=wick_floor,
            ):
                reason = "wick"
                exit_price = float(c[i])

        if not np.isnan(ma120[i]) and l[i] <= ma120[i]:
            hit_ma120 = True

        if not reason:
            continue

        bump(f"exit_{reason}")
        trades.append(
            TradeResult(
                signal=open_sig,
                entry_idx=open_sig.entry_idx,
                exit_idx=i,
                entry_price=open_sig.entry_price,
                exit_price=exit_price,
                stop_price=open_sig.stop_price,
                pnl_points=float(open_sig.entry_price - exit_price),
                exit_reason=reason,
            )
        )
        position = 0
        open_sig = None
        just_closed = True

    if position < 0 and open_sig is not None:
        bump("exit_eod")
        trades.append(
            TradeResult(
                signal=open_sig,
                entry_idx=open_sig.entry_idx,
                exit_idx=n - 1,
                entry_price=open_sig.entry_price,
                exit_price=float(c[-1]),
                stop_price=open_sig.stop_price,
                pnl_points=float(open_sig.entry_price - c[-1]),
                exit_reason="eod",
            )
        )
    return trades


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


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


def _img_data_uri(path: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _trade_window(df: pd.DataFrame, trade: TradeResult) -> tuple[int, int]:
    sig = trade.signal
    start = max(0, min(sig.peak_idx, sig.retest_idx if sig.retest_idx >= 0 else sig.peak_idx) - 40)
    end = min(len(df) - 1, trade.exit_idx + 16)
    return start, end


def _setup_mpl() -> None:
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
            plt.rcParams["font.sans-serif"] = [
                font_manager.FontProperties(fname=fp).get_name(),
                "DejaVu Sans",
            ]
            plt.rcParams["axes.unicode_minus"] = False
            break


def _style_axes(axes) -> None:
    for a in axes:
        a.set_facecolor("#101814")
        a.tick_params(colors="#8aa193", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#2a3a33")


def _paint_candles(ax, axv, window: pd.DataFrame, min_slots: int = 36) -> None:
    """固定實體寬度；K 數太少時左右留白，避免被拉成大方塊。"""
    from matplotlib.patches import Rectangle

    n = len(window)
    xs = range(n)
    o, h, l, c = window["Open"], window["High"], window["Low"], window["Close"]
    vol = window["Volume"] if "Volume" in window.columns else None
    colors_v = []
    for k in range(n):
        up = float(c.iloc[k]) >= float(o.iloc[k])
        col = "#3dba7a" if up else "#e35d5d"
        ax.vlines(xs[k], float(l.iloc[k]), float(h.iloc[k]), color=col, lw=0.7)
        y0, y1 = min(float(o.iloc[k]), float(c.iloc[k])), max(float(o.iloc[k]), float(c.iloc[k]))
        if y1 == y0:
            y1 = y0 + max(float(h.iloc[k]) - float(l.iloc[k]), 1e-12) * 0.02
        ax.add_patch(Rectangle((xs[k] - 0.32, y0), 0.64, y1 - y0, facecolor=col, edgecolor=col, lw=0.25))
        colors_v.append("#3dba7a99" if up else "#e35d5d99")
    if axv is not None and vol is not None and n:
        axv.bar(list(xs), vol.astype(float), width=0.7, color=colors_v, linewidth=0)
    span = max(n, min_slots)
    extra = span - n
    left_pad = extra * 0.35
    ax.set_xlim(-0.7 - left_pad, n - 0.3 + extra - left_pad)
    if axv is not None:
        axv.set_xlim(-0.7 - left_pad, n - 0.3 + extra - left_pad)


def _htf_index(window: pd.DataFrame, ts) -> int:
    if window.empty:
        return -1
    i = int(window.index.searchsorted(ts, side="right") - 1)
    if i < 0 or i >= len(window):
        return -1
    return i


def normalize_1h_index(df_1h: pd.DataFrame) -> pd.DataFrame:
    """小時 K 對齊整點，同一小時只留一根完整棒。"""
    if df_1h.empty:
        return df_1h
    out = df_1h.copy()
    out.index = out.index.floor("h")
    return out[~out.index.duplicated(keep="last")].sort_index()


def hour_window(df_1h: pd.DataFrame, entry_ts, exit_ts, *, before: int = 36, after: int = 6) -> pd.DataFrame:
    """只取完整整點小時棒：進場小時往前 before 根，出場小時往後 after 根。不切半根。"""
    if df_1h.empty:
        return df_1h
    work = normalize_1h_index(df_1h)
    left = entry_ts.floor("h") - pd.Timedelta(hours=before)
    right = exit_ts.floor("h") + pd.Timedelta(hours=after)
    w = work.loc[(work.index >= left) & (work.index <= right)]
    if w.empty:
        return w
    # 進出場那兩根整點一定要在（資料裡有的話）
    need = {entry_ts.floor("h"), exit_ts.floor("h")}
    have = set(w.index)
    missing = [ts for ts in need if ts in work.index and ts not in have]
    if missing:
        extra = work.loc[missing]
        w = pd.concat([w, extra]).sort_index()
        w = w[~w.index.duplicated(keep="last")]
    return w


def hour_bar_index(window: pd.DataFrame, ts) -> int:
    """時間落在哪一根完整小時棒（start <= ts < start+1h）。"""
    if window.empty:
        return -1
    hour = ts.floor("h")
    if hour in window.index:
        return int(window.index.get_loc(hour))
    i = int(window.index.searchsorted(hour, side="right") - 1)
    if i < 0 or i >= len(window):
        return -1
    start = window.index[i]
    if start <= ts < start + pd.Timedelta(hours=1):
        return i
    return -1


def _fit_price_ylim(ax, window: pd.DataFrame, extra: Sequence[float] = ()) -> tuple[float, float]:
    lo = float(window["Low"].min())
    hi = float(window["High"].max())
    mid = max(abs(hi), abs(lo), 1.0)
    # NQ 維持 90／3 點；價格在千點以下時，按 27000 的 3 倍比例縮，避免 TQQQ 圖被拉平。
    scale = 1.0 if mid >= 1000 else mid / 27000.0 * 3.0
    slack = 90.0 * scale
    for v in extra:
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isnan(fv):
            continue
        if lo - slack <= fv <= hi + slack:
            lo = min(lo, fv)
            hi = max(hi, fv)
    pad = max(3.0 * scale, (hi - lo) * 0.10)
    ax.set_ylim(lo - pad, hi + pad)
    return lo - pad, hi + pad


def _plot_h1_segments(ax, xs, values, label: str = "1H") -> None:
    """只畫水平段，不畫垂直跳，才不會切花 K 線。"""
    labeled = False
    x0 = None
    level = None

    def flush(x1: float) -> None:
        nonlocal labeled
        if level is None or x0 is None or x1 <= x0:
            return
        ax.hlines(
            level,
            x0,
            x1,
            colors="#94a3b8",
            lw=1.15,
            alpha=0.88,
            zorder=3,
            label=label if not labeled else None,
        )
        labeled = True

    for x, y in zip(xs, values):
        if y is None or (isinstance(y, float) and np.isnan(y)):
            flush(float(x))
            x0 = None
            level = None
            continue
        y = float(y)
        if level is None:
            level = y
            x0 = float(x)
        elif abs(y - level) > 1e-9:
            flush(float(x))
            level = y
            x0 = float(x)
    if xs:
        flush(float(list(xs)[-1]) + 1.0)


def _hourly_ohlc(df: pd.DataFrame, df_1h: pd.DataFrame | None = None) -> pd.DataFrame:
    src = df_1h if df_1h is not None and not df_1h.empty else resample_1h(df)
    if src.empty:
        return src
    return add_mas(normalize_1h_index(src))


def _save_price_volume_fig(fig, path: Path) -> Path:
    fig.tight_layout(pad=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _pnl_label(trade: TradeResult, *, as_pct: bool) -> str:
    if as_pct:
        ret = 0.0 if trade.entry_price == 0 else trade.pnl_points / trade.entry_price * 100.0
        return f"{ret:+.2f}%"
    sign = "+" if trade.pnl_points >= 0 else ""
    return f"{sign}{trade.pnl_points:.1f}pt"


def draw_trade_png(
    df: pd.DataFrame,
    trade: TradeResult,
    path: Path,
    trade_no: int,
    df_1h: pd.DataFrame | None = None,
    pnl_as_pct: bool = False,
    chart_label: str = "一分K",
) -> Path:
    """一分 K：進場附近 + 已收盤 1H 水平段。"""
    _setup_mpl()
    import matplotlib.pyplot as plt

    sig = trade.signal
    start, end = _trade_window(df, trade)
    window = df.iloc[start : end + 1]
    close_full = df["Close"].astype(float)
    hourly = _hourly_ohlc(df, df_1h)
    h1_on_1m = map_closed_1h(df, hourly, "Close") if not hourly.empty else np.full(len(df), np.nan)

    fig, (ax, axv) = plt.subplots(
        2,
        1,
        figsize=(10.4, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1]},
        facecolor="#0c1210",
    )
    _style_axes((ax, axv))

    _paint_candles(ax, axv, window, min_slots=48)
    xs = range(len(window))
    for n, col in MA_COLORS.items():
        ma = close_full.rolling(n, min_periods=n).mean().iloc[start : end + 1]
        ax.plot(list(xs), ma, color=col, lw=1.45 if n in (10, 20, 200) else 1.0, label=f"MA{n}")

    h1_win = h1_on_1m[start : end + 1]
    if not np.all(np.isnan(h1_win)):
        _plot_h1_segments(ax, list(xs), h1_win, label="1H")

    ax.axhline(trade.stop_price, color="#7f1d1d", ls=":", lw=1.1, alpha=0.9)
    ax.axhline(sig.peak_ma200, color="#264653", ls="--", lw=0.8, alpha=0.45)
    _fit_price_ylim(
        ax,
        window,
        extra=(trade.stop_price, trade.entry_price, trade.exit_price, sig.peak_high, sig.h1_close),
    )

    px, rx, ex, xx = sig.peak_idx - start, sig.retest_idx - start, trade.entry_idx - start, trade.exit_idx - start
    if 0 <= px < len(window):
        ax.scatter([px], [sig.peak_high], s=40, color="#fb923c", marker="D", zorder=5)
        ax.annotate("4H高", (px, sig.peak_high), textcoords="offset points", xytext=(0, 8),
                    ha="center", color="#fdba74", fontsize=8)
    if 0 <= rx < len(window):
        ax.scatter([rx], [float(window["Low"].iloc[rx])], s=36, color="#38bdf8", zorder=5)
        ax.annotate("回測", (rx, float(window["Low"].iloc[rx])), textcoords="offset points", xytext=(0, -12),
                    ha="center", color="#7dd3fc", fontsize=8)
    if 0 <= ex < len(window):
        ax.axvline(ex, color="#ef4444", ls="--", lw=0.9)
        ax.scatter([ex], [trade.entry_price], s=46, color="#ef4444", marker="v", zorder=6)
    if 0 <= xx < len(window):
        ax.axvline(xx, color="#f0c14b", ls=":", lw=0.9)
        ax.scatter(
            [xx],
            [trade.exit_price],
            s=40,
            color="#00c805" if trade.pnl_points > 0 else "#ff5252",
            marker="x",
            zorder=6,
        )

    et = df.index[trade.entry_idx]
    xt = df.index[trade.exit_idx]
    if pnl_as_pct and sig.peak_ma200:
        dist_txt = f"{sig.peak_dist / sig.peak_ma200 * 100:.2f}%"
    else:
        dist_txt = f"{sig.peak_dist:.0f}"
    ax.set_title(
        f"{chart_label}  #{trade_no}  {et.strftime('%m-%d %H:%M')} → {xt.strftime('%H:%M')}  "
        f"{trade.exit_reason}  {_pnl_label(trade, as_pct=pnl_as_pct)}  峰距{dist_txt}",
        color="#e8f0ea",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=8)
    step = max(1, len(window) // 6)
    ticks = list(range(0, len(window), step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([window.index[i].strftime("%m-%d %H:%M") for i in ticks], color="#8aa193")
    return _save_price_volume_fig(fig, path)


def draw_hourly_png(
    df: pd.DataFrame,
    trade: TradeResult,
    path: Path,
    trade_no: int,
    df_1h: pd.DataFrame | None = None,
    pnl_as_pct: bool = False,
) -> Path | None:
    """獨立一小時 K：整點對齊、完整小時棒，不跟一分圖疊在同一張。"""
    hourly = _hourly_ohlc(df, df_1h)
    if hourly.empty:
        return None
    et = df.index[trade.entry_idx]
    xt = df.index[trade.exit_idx]
    hw = hour_window(hourly, et, xt, before=36, after=6)
    if hw.empty:
        return None

    _setup_mpl()
    import matplotlib.pyplot as plt

    fig, (axh, axhv) = plt.subplots(
        2,
        1,
        figsize=(10.4, 5.4),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1]},
        facecolor="#0c1210",
    )
    _style_axes((axh, axhv))
    _paint_candles(axh, axhv, hw, min_slots=max(36, len(hw)))
    xh = range(len(hw))
    _fit_price_ylim(axh, hw, extra=(trade.stop_price, trade.entry_price, trade.exit_price))
    for n, col in ((5, "#f0b429"), (10, "#ff7a00"), (20, "#e63946"), (60, "#9b5de5")):
        colname = f"ma{n}"
        if colname not in hw.columns or not hw[colname].notna().any():
            continue
        axh.plot(list(xh), hw[colname], color=col, lw=1.3 if n == 20 else 1.0, label=f"1H MA{n}")
    ei = hour_bar_index(hw, et)
    xi = hour_bar_index(hw, xt)
    if 0 <= ei < len(hw):
        axh.axvline(ei, color="#ef4444", ls="--", lw=0.9)
        axh.scatter([ei], [trade.entry_price], s=42, color="#ef4444", marker="v", zorder=6)
    if 0 <= xi < len(hw):
        axh.axvline(xi, color="#f0c14b", ls=":", lw=0.9)
        axh.scatter(
            [xi],
            [trade.exit_price],
            s=36,
            color="#00c805" if trade.pnl_points > 0 else "#ff5252",
            marker="x",
            zorder=6,
        )
    axh.axhline(trade.stop_price, color="#7f1d1d", ls=":", lw=1.0, alpha=0.8)
    axh.set_title(
        f"一小時K  #{trade_no}  {et.strftime('%m-%d %H:%M')} → {xt.strftime('%m-%d %H:%M')}  "
        f"{trade.exit_reason}  {_pnl_label(trade, as_pct=pnl_as_pct)}",
        color="#e8f0ea",
        fontsize=11,
    )
    axh.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=5)
    hstep = max(1, len(hw) // 6)
    hticks = list(range(0, len(hw), hstep))
    axhv.set_xticks(hticks)
    axhv.set_xticklabels([hw.index[i].strftime("%m-%d %H:00") for i in hticks], color="#8aa193")
    return _save_price_volume_fig(fig, path)


def _trade_img_name(df: pd.DataFrame, trade: TradeResult, trade_no: int, suffix: str = "") -> str:
    et = df.index[trade.entry_idx]
    extra = f"_{suffix}" if suffix else ""
    return f"t{trade_no:02d}_{et.strftime('%m%d_%H%M')}{extra}.png"


def _fmt_h1(val: float) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{float(val):.2f}"


def write_html_report(
    path: str | Path,
    df: pd.DataFrame,
    trades: List[TradeResult],
    symbol: str,
    period: str,
    funnel: Optional[Dict[str, int]] = None,
    embed_images: bool = False,
    df_1h: pd.DataFrame | None = None,
    pnl_as_pct: bool = False,
    tz_label: str = "ET",
    rules_line: str | None = None,
    note: str | None = None,
    chart_label: str = "一分K",
) -> Path:
    stats = summarize_trades(trades)
    if pnl_as_pct:
        pnls = [
            0.0 if t.entry_price == 0 else t.pnl_points / t.entry_price * 100.0
            for t in trades
        ]
    else:
        pnls = [t.pnl_points for t in trades]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img_dir = out.parent / "img"

    reason_sum: Dict[str, float] = {}
    reason_n: Dict[str, int] = {}
    for t, pnl in zip(trades, pnls):
        reason_n[t.exit_reason] = reason_n.get(t.exit_reason, 0) + 1
        reason_sum[t.exit_reason] = reason_sum.get(t.exit_reason, 0.0) + pnl
    unit = "%" if pnl_as_pct else ""
    reason_bits = [
        f"{r} {reason_n[r]}筆 {reason_sum[r]:+.2f}{unit}" if pnl_as_pct else f"{r} {reason_n[r]}筆 {reason_sum[r]:+.1f}"
        for r in sorted(reason_n)
    ]
    reason_line = " · ".join(reason_bits) if reason_bits else "無成交"

    if img_dir.exists():
        for old in img_dir.glob("t*.png"):
            old.unlink()

    cards: List[str] = []
    for i, t in enumerate(trades, 1):
        et = df.index[t.entry_idx]
        xt = df.index[t.exit_idx]
        cls = "pnl-win" if t.pnl_points > 0 else ("pnl-flat" if t.pnl_points == 0 else "pnl-loss")
        risk = t.stop_price - t.entry_price
        reason_cls = {
            "ma200": "tag-tp",
            "wick": "tag-tp",
            "be": "tag-time",
            "stop": "tag-sl",
        }.get(t.exit_reason, "tag-time")
        name_1m = _trade_img_name(df, t, i, "1m")
        png_1m = draw_trade_png(
            df, t, img_dir / name_1m, i, df_1h=df_1h, pnl_as_pct=pnl_as_pct, chart_label=chart_label,
        )
        src_1m = _img_data_uri(png_1m) if embed_images else f"img/{escape(name_1m)}"
        charts = (
            "<div class='chart-block'>"
            f"<p class='chart-label'>{escape(chart_label)}</p>"
            f"<img src='{src_1m}' alt='#{i} {escape(chart_label)}' "
            "style='width:100%;display:block;border-radius:10px'/>"
            "</div>"
        )
        name_1h = _trade_img_name(df, t, i, "1h")
        png_1h = draw_hourly_png(df, t, img_dir / name_1h, i, df_1h=df_1h, pnl_as_pct=pnl_as_pct)
        if png_1h is not None:
            src_1h = _img_data_uri(png_1h) if embed_images else f"img/{escape(name_1h)}"
            charts += (
                "<div class='chart-block'>"
                "<p class='chart-label'>一小時K（整點對齊，完整小時棒）</p>"
                f"<img src='{src_1h}' alt='#{i} 一小時K' "
                "style='width:100%;display:block;border-radius:10px'/>"
                "</div>"
            )
        pt = t.signal.peak_idx
        rt = t.signal.retest_idx
        peak_t = df.index[pt].strftime("%m-%d %H:%M") if 0 <= pt < len(df) else "?"
        retest_t = df.index[rt].strftime("%m-%d %H:%M") if 0 <= rt < len(df) else "?"
        if pnl_as_pct and t.entry_price:
            pnl_txt = f"{t.pnl_points / t.entry_price * 100:+.2f}%"
            risk_txt = f"{risk / t.entry_price * 100:.2f}%"
            dist_txt = (
                f"{t.signal.peak_dist / t.signal.peak_ma200 * 100:.2f}%"
                if t.signal.peak_ma200
                else "—"
            )
        else:
            pnl_txt = f"{t.pnl_points:+.1f} pts"
            risk_txt = f"{risk:.1f} pts"
            dist_txt = f"{t.signal.peak_dist:.0f}"
        cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div class='card-title'><span class='trade-no'>#{i} · 空</span>"
            f"<span class='trade-time'>{escape(et.strftime('%Y-%m-%d %H:%M'))} → {escape(xt.strftime('%m-%d %H:%M'))}</span></div>"
            f"<div class='card-pnl {cls}'>{pnl_txt}</div>"
            "</header>"
            "<div class='tags'>"
            f"<span class='tag {reason_cls}'>{escape(t.exit_reason)}</span>"
            f"<span class='tag tag-info'>1m</span>"
            f"<span class='tag tag-info'>1h</span>"
            f"<span class='tag tag-info'>峰距 {dist_txt}</span>"
            "</div>"
            "<pre class='trade-detail'>"
            f"entry {t.entry_price:.2f}\n"
            f"stop  {t.stop_price:.2f}  （風險 {risk_txt}）\n"
            f"exit  {t.exit_price:.2f}  {t.exit_reason}\n"
            f"4H高 {t.signal.peak_high:.2f} @ {peak_t}  MA200當時 {t.signal.peak_ma200:.2f}\n"
            f"回測MA10 @ {retest_t}\n"
            f"進場 MA5 {t.signal.ma5:.1f} / MA10 {t.signal.ma10:.1f} / MA20 {t.signal.ma20:.1f}\n"
            f"MA60 {t.signal.ma60:.1f} / MA200 {t.signal.ma200:.1f}\n"
            f"1H {_fmt_h1(t.signal.h1_close)}  /  1H MA20 {_fmt_h1(t.signal.h1_ma20)}"
            "</pre>"
            f"<div class='mini-chart'>{charts}</div>"
            "</article>"
        )

    funnel_line = ""
    if funnel:
        funnel_line = (
            f"<p class='muted'>漏斗：創4H高 {funnel.get('made_high', 0)} → "
            f"回測MA10 {funnel.get('retest', 0)} → "
            f"破MA20 {funnel.get('break_ma20', 0)} → "
            f"進場 {funnel.get('taken', 0)}"
            f"（距不夠 {funnel.get('skip_dist', 0)} · "
            f"長黑穿MA30 {funnel.get('skip_pierce_ma30', 0)} · "
            f"破排列取消 {funnel.get('cancel_stack', 0)} · "
            f"再創高取消 {funnel.get('cancel_new_high', 0)}）</p>"
        )

    start = df.index[0].strftime("%Y-%m-%d %H:%M") if len(df) else ""
    end = df.index[-1].strftime("%Y-%m-%d %H:%M") if len(df) else ""
    total = float(sum(pnls))
    total_cls = "pnl-win" if total >= 0 else "pnl-loss"
    total_txt = f"{total:+.2f}%" if pnl_as_pct else f"{total:+.1f}"
    total_name = "總報酬" if pnl_as_pct else "總點數"
    if pnl_as_pct:
        money = "報酬是每筆 (進場−出場)/進場 的單利加總，未扣手續費"
    else:
        dollars = stats["total_points"] * POINT_VALUE - stats["count"] * COMMISSION_RT
        money = f"1 口約 {dollars:+.0f} USD（含來回佣 5）"
    if note is None:
        note_html = (
            "<p class='muted'>每筆交易兩張圖：上面一分K，下面一小時K"
            "（Yahoo 原生、整點對齊、不切半根）。一分圖灰線是已收盤小時收盤。</p>"
        )
    else:
        note_html = f"<p class='muted'>{escape(note)}</p>"
    if rules_line is None:
        rules_html = (
            "多頭排列創四小時高 → 回測MA10不過高 → 破MA20做空（不追一根灌穿MA30的長黑）。"
            "峰距MA200至少 100 點。停損四小時高，摸到MA120移保本；停利 MA200 / 靠近長下影。"
        )
    else:
        rules_html = escape(rules_line)
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<title>{escape(symbol)} 線性空</title>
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
.tag-info{{background:rgba(88,166,255,0.12);color:#79c0ff;border-color:rgba(88,166,255,0.28)}}
.trade-detail{{margin:0 0 10px;padding:10px 12px;background:#0d1117;border-radius:10px;border:1px solid #21262d;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;line-height:1.55;color:#c9d1d9;white-space:pre-wrap}}
.chart-label{{margin:12px 0 6px;font-size:13px;font-weight:700;color:#e6edf3}}
.chart-block{{margin:0 -6px 10px}}
.mini-chart{{margin:0 -6px -4px;border-radius:10px;overflow:hidden}}
.empty{{text-align:center;color:#8b949e;padding:40px 16px;background:#161b22;border-radius:14px;border:1px solid #30363d}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>{escape(symbol)} 線性空</h1>
{note_html}
<p class="muted">{escape(period)} · {escape(start)} → {escape(end)} {escape(tz_label)} · bars={len(df)}</p>
<p class="muted">{rules_html}</p>
<div class="cards">
<div class="card">筆數<b>{stats['count']}</b></div>
<div class="card">勝率<b>{stats['win_rate']:.1f}%</b></div>
<div class="card">{total_name}<b class="{total_cls}">{total_txt}</b></div>
<div class="card">勝/負<b>{stats['wins']}/{stats['count']-stats['wins']}</b></div>
</div>
<p class="muted">{escape(reason_line)} · {escape(money)}</p>
{funnel_line}
<div class="equity">{_equity_svg(pnls)}</div>
</section>
{''.join(cards) or "<div class='empty'>這一週沒有符合條件的線性空</div>"}
</div>
</body></html>
"""
    out.write_text(html, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_backtest(args) -> int:
    if args.csv:
        raw = pd.read_csv(args.csv, parse_dates=True, index_col=0)
        df = to_et(_flatten_ohlc(raw).dropna())
    else:
        df = to_et(load_bars(args.symbol, "1m", args.period))
    if df.empty:
        print("no data", file=sys.stderr)
        return 1

    params = LinearShortParams(
        lookback4h=args.lookback,
        stop_buf=args.stop_buf,
        min_peak_dist=args.min_peak_dist,
        near_ma200=args.near_ma200,
        hold_ma30_on_break=not args.allow_pierce_ma30,
        be_at_ma120=not args.no_be_ma120,
        min_rr=args.min_rr,
        max_risk=args.max_risk,
        avoid_premarket=args.avoid_premarket,
    )
    funnel: Dict[str, int] = {}
    trades = run_linear_short(df, params, funnel=funnel)
    stats = summarize_trades(trades)
    print(f"{args.symbol} {args.period} bars={len(df)} {df.index[0]} -> {df.index[-1]}")
    print(f"trades={stats['count']} WR={stats['win_rate']:.1f}% pnl={stats['total_points']:+.1f}")
    print(
        "funnel "
        f"high={funnel.get('made_high', 0)} retest={funnel.get('retest', 0)} "
        f"break={funnel.get('break_ma20', 0)} taken={funnel.get('taken', 0)} "
        f"skip_dist={funnel.get('skip_dist', 0)} "
        f"skip_ma30={funnel.get('skip_pierce_ma30', 0)} "
        f"skip_rr={funnel.get('skip_rr', 0)} "
        f"cancel_stack={funnel.get('cancel_stack', 0)} "
        f"cancel_hh={funnel.get('cancel_new_high', 0)}"
    )
    for r, info in stats.get("by_reason", {}).items():
        print(f"  {r}: n={info['n']} wins={info['wins']} pnl={info['pnl']:+.1f}")
    for i, t in enumerate(trades, 1):
        print(
            f"[{i}] {df.index[t.entry_idx].strftime('%m-%d %H:%M')} "
            f"-> {df.index[t.exit_idx].strftime('%m-%d %H:%M')} "
            f"{t.exit_reason} {t.pnl_points:+.1f}  "
            f"entry={t.entry_price:.2f} stop={t.stop_price:.2f} "
            f"peakDist={t.signal.peak_dist:.1f}"
        )

    html_path = args.html
    if args.pages:
        html_path = html_path or str(PAGES_DIR / "index.html")
    if html_path:
        df_1h = pd.DataFrame()
        if not args.csv:
            try:
                df_1h = to_et(load_yfinance(args.symbol, "1h", "30d"))
                print(f"[data] native 1h bars={len(df_1h)}", file=sys.stderr)
            except Exception as exc:
                print(f"[data] native 1h failed ({exc}), resample 1m", file=sys.stderr)
        out = Path(html_path)
        write_html_report(
            out, df, trades, args.symbol, args.period,
            funnel=funnel, embed_images=False, df_1h=df_1h,
        )
        view = out.parent / "view.html"
        write_html_report(
            view, df, trades, args.symbol, args.period,
            funnel=funnel, embed_images=True, df_1h=df_1h,
        )
        print(f"html={out}")
        print(f"view={view}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="NQ 一分 K 線性空（對齊 Pine）")
    p.add_argument("--symbol", default="NQ=F")
    p.add_argument("--period", default="7d")
    p.add_argument("--csv", default="")
    p.add_argument("--html", default="")
    p.add_argument("--pages", action="store_true", help="寫到 docs/nq-linear-short/")
    p.add_argument("--lookback", type=int, default=240)
    p.add_argument("--stop-buf", type=float, default=0.0)
    p.add_argument("--min-peak-dist", type=float, default=100.0)
    p.add_argument("--near-ma200", type=float, default=15.0)
    p.add_argument("--allow-pierce-ma30", action="store_true", help="允許破 MA20 當根同時跌破 MA30")
    p.add_argument("--no-be-ma120", action="store_true", help="關閉摸到 MA120 移保本")
    p.add_argument("--min-rr", type=float, default=0.0, help="進場到 MA200 至少是停損的幾倍，0 關閉")
    p.add_argument("--max-risk", type=float, default=0.0, help="停損距離上限，0 關閉")
    p.add_argument("--avoid-premarket", action="store_true", help="跳過 05:00–09:30 ET")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_backtest(args)


if __name__ == "__main__":
    raise SystemExit(main())
