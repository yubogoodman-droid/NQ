#!/usr/bin/env python3
"""台股 1h：晶心科型，突破 MA60 後回測均線附近才通知。"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import date, datetime
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:
    requests = None  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scan_tw_ma_reclaim import (  # noqa: E402
    REPO,
    TPE,
    fetch_top_turnover,
    filter_by_max_price,
    last_tw_session_yyyymmdd,
    resolve_twse_date,
    session_mask,
    yahoo_symbol,
)
from tw_1h_reclaim import (  # noqa: E402
    _fwd_pct,
    _git_branch,
    _session_close_indices,
    _setup_cjk,
    fetch_yahoo_1h,
    filter_entry_window,
    sma,
    summarize_trades as _summarize_trades,
    write_view_html,
)

PAGES = REPO / "docs" / "tw-1h-ma60-retest-7d" / "index.html"
MA_COLORS = {5: "#f0c14b", 10: "#79c0ff", 20: "#f472b6", 60: "#3ddc68"}

# 對話裡那五檔，即使沒進成交額前段也掃進去對照。
WATCH = [
    {"code": "6533", "name": "晶心科", "market": "tse"},
    {"code": "5483", "name": "中美晶", "market": "otc"},
    {"code": "5309", "name": "系統電", "market": "otc"},
    {"code": "6456", "name": "GIS-KY", "market": "tse"},
    {"code": "4968", "name": "立積", "market": "tse"},
]


@dataclass(frozen=True)
class RetestParams:
    ma_n: int = 60
    min_below: int = 12
    min_depth: float = 0.035
    max_cross_stretch: float = 0.035
    require_rising_ma: bool = False
    slope_lookback: int = 10
    min_ext: float = 0.03
    touch_above: float = 0.012
    max_under: float = 0.015
    max_close_below: float = 0.005
    max_entry_stretch: float = 0.025
    max_retest_bars: int = 30
    require_confirm: bool = True
    confirm_bars: int = 4
    min_close_pos: float = 0.60
    stop_buffer_pct: float = 0.005
    min_risk_pct: float = 0.01
    target_r: float = 2.0
    time_bars: int = 20


def loose_params(**overrides: Any) -> RetestParams:
    return RetestParams(**overrides)


@dataclass(frozen=True)
class Signal:
    entry_idx: int
    entry_price: float
    ma60: float
    peak_idx: int
    peak_high: float
    ext_pct: float
    retest_low: float
    run_start: int
    bars_below: int = 0
    depth_pct: float = 0.0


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


@dataclass
class TwHit:
    row: dict
    trade: TradeResult
    df: pd.DataFrame


def trade_r(trade: TradeResult) -> float:
    risk = float(trade.entry_price) - float(trade.stop_price)
    if risk <= 0:
        return 0.0
    return float(trade.pnl_points) / risk


def _max_drawdown(values: Sequence[float]) -> float:
    """依序累加後，高點到低點的最大落差。回傳正值。"""
    cum = 0.0
    peak = 0.0
    dd = 0.0
    for v in values:
        cum += float(v)
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    return float(dd)


def summarize_trades(trades: Sequence[TradeResult]) -> dict:
    stats = _summarize_trades(trades)
    pcts = [float(t.pnl_pct) for t in trades]
    rs = [trade_r(t) for t in trades]
    if pcts:
        arr = np.asarray(pcts, dtype=float)
        rarr = np.asarray(rs, dtype=float)
        stats["median_pct"] = float(np.median(arr))
        stats["best_pct"] = float(np.max(arr))
        stats["worst_pct"] = float(np.min(arr))
        stats["best_i"] = int(np.argmax(arr))
        stats["worst_i"] = int(np.argmin(arr))
        stats["total_r"] = float(rarr.sum())
        stats["avg_r"] = float(rarr.mean())
        stats["worst_r"] = float(rarr.min())
        stats["best_r"] = float(rarr.max())
    else:
        stats["median_pct"] = 0.0
        stats["best_pct"] = 0.0
        stats["worst_pct"] = 0.0
        stats["best_i"] = -1
        stats["worst_i"] = -1
        stats["total_r"] = 0.0
        stats["avg_r"] = 0.0
        stats["worst_r"] = 0.0
        stats["best_r"] = 0.0
    # 出場順序未知時先用傳入順序；write_tw_html 會改成依出場時間。
    stats["max_dd_pct"] = _max_drawdown(pcts)
    stats["max_dd_r"] = _max_drawdown(rs)
    return stats


def curve_stats(hits: Sequence[TwHit]) -> dict:
    """依出場時間累加。各筆等權、允許同時持有，不是單一資金複利。"""
    ordered = sorted(hits, key=lambda h: (h.df.index[h.trade.exit_idx], h.df.index[h.trade.entry_idx], h.row["code"]))
    pcts = [float(h.trade.pnl_pct) for h in ordered]
    rs = [trade_r(h.trade) for h in ordered]
    return {
        "max_dd_pct": _max_drawdown(pcts),
        "max_dd_r": _max_drawdown(rs),
        "total_r": float(sum(rs)),
        "avg_r": float(sum(rs) / len(rs)) if rs else 0.0,
    }


def filter_entry_dates(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> List[Signal]:
    """只留進場日落在 [start_date, end_date]（含，台北日曆日）的訊號。"""
    if start_date is None and end_date is None:
        return list(signals)
    out: List[Signal] = []
    for sig in signals:
        ts = df.index[sig.entry_idx]
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.tz_convert(TPE)
        d = ts.date()
        if start_date is not None and d < start_date:
            continue
        if end_date is not None and d > end_date:
            continue
        out.append(sig)
    return out


def _parse_ymd(text: str) -> Optional[date]:
    raw = (text or "").strip()
    if not raw:
        return None
    raw = raw.replace("/", "-")
    if len(raw) == 8 and raw.isdigit():
        raw = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    return datetime.strptime(raw, "%Y-%m-%d").date()


def _below_stats(close: np.ndarray, low: np.ndarray, ma: np.ndarray, last_below: int) -> tuple[int, float, float]:
    """從站上前一根往回數：在 MA60 下面幾根、最低、過程最高均線。"""
    bars = 0
    trough = float(low[last_below])
    max_ma = float(ma[last_below]) if not np.isnan(ma[last_below]) else 0.0
    k = last_below
    while k >= 0:
        if np.isnan(ma[k]):
            break
        if close[k] >= ma[k]:
            break
        bars += 1
        trough = min(trough, float(low[k]))
        max_ma = max(max_ma, float(ma[k]))
        k -= 1
    depth = (max_ma - trough) / max_ma if max_ma > 0 else 0.0
    return bars, trough, depth


def detect_signals(
    df: pd.DataFrame,
    params: Optional[RetestParams] = None,
    funnel: Optional[Dict[str, int]] = None,
) -> List[Signal]:
    p = params or loose_params()
    fun = funnel if funnel is not None else {}

    def bump(key: str) -> None:
        fun[key] = fun.get(key, 0) + 1

    close = df["Close"].to_numpy(float)
    open_ = df["Open"].to_numpy(float) if "Open" in df.columns else close
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    ma = sma(close, p.ma_n)
    n = len(close)
    signals: List[Signal] = []
    i = max(p.ma_n, 1)

    while i < n:
        if np.isnan(ma[i]) or np.isnan(ma[i - 1]):
            i += 1
            continue
        if not (close[i - 1] <= ma[i - 1] and close[i] > ma[i]):
            i += 1
            continue
        bump("cross")

        bars_below, _trough, depth = _below_stats(close, low, ma, i - 1)
        if bars_below < p.min_below:
            bump("too_short")
            i += 1
            continue
        if depth < p.min_depth:
            bump("shallow")
            i += 1
            continue
        if float(close[i]) > float(ma[i]) * (1.0 + p.max_cross_stretch):
            bump("cross_extended")
            i += 1
            continue
        bump("cross_ok")

        run_start = i
        peak_high = float(high[i])
        peak_idx = i
        peak_ma = float(ma[i])
        extended = False
        touched = False
        first_touch_idx = -1
        retest_low = float("inf")
        j = i
        ended = n

        while j < n:
            if np.isnan(ma[j]):
                j += 1
                continue
            if close[j] < ma[j] * (1.0 - p.max_close_below):
                bump("breakdown")
                ended = j + 1
                break

            if float(high[j]) >= peak_high:
                peak_high = float(high[j])
                peak_idx = j
                peak_ma = float(ma[j])
                touched = False
                first_touch_idx = -1
                retest_low = float("inf")

            ext_pct = (peak_high / peak_ma - 1.0) if peak_ma > 0 else 0.0
            if ext_pct >= p.min_ext:
                if not extended:
                    bump("extended")
                    extended = True

            if extended:
                if j - peak_idx > p.max_retest_bars:
                    bump("retest_timeout")
                    ended = j + 1
                    break
                live_ext = (peak_high / float(ma[j]) - 1.0) if float(ma[j]) > 0 else 0.0
                if j > peak_idx:
                    rising = True
                    if p.require_rising_ma:
                        sl = j - p.slope_lookback
                        if sl >= 0 and not np.isnan(ma[sl]):
                            rising = float(ma[j]) >= float(ma[sl]) - 1e-12
                    if p.require_rising_ma and not rising:
                        bump("falling_ma")
                    elif live_ext < p.min_ext:
                        bump("ext_faded")
                    else:
                        touch_now = (float(low[j]) <= float(ma[j]) * (1.0 + p.touch_above)) and (
                            float(low[j]) >= float(ma[j]) * (1.0 - p.max_under)
                        )
                        held = float(close[j]) >= float(ma[j]) * (1.0 - p.max_close_below)
                        near = float(close[j]) <= float(ma[j]) * (1.0 + p.max_entry_stretch)
                        if touch_now and held:
                            if not touched:
                                touched = True
                                first_touch_idx = j
                                bump("touched")
                            retest_low = min(retest_low, float(low[j]))
                        elif touched and held:
                            retest_low = min(retest_low, float(low[j]))

                        if touched and j - first_touch_idx <= p.confirm_bars and held and near:
                            confirmed = True
                            if p.require_confirm:
                                rng = max(float(high[j]) - float(low[j]), 1e-9)
                                cpos = (float(close[j]) - float(low[j])) / rng
                                confirmed = (float(close[j]) >= float(open_[j])) or (cpos >= p.min_close_pos)
                                if confirmed and j > first_touch_idx and float(close[j]) < float(close[j - 1]):
                                    confirmed = False
                            if not confirmed:
                                bump("wait_confirm")
                            else:
                                signals.append(
                                    Signal(
                                        entry_idx=j,
                                        entry_price=float(close[j]),
                                        ma60=float(ma[j]),
                                        peak_idx=peak_idx,
                                        peak_high=peak_high,
                                        ext_pct=live_ext,
                                        retest_low=float(retest_low),
                                        run_start=run_start,
                                        bars_below=bars_below,
                                        depth_pct=depth,
                                    )
                                )
                                bump("entry")
                                ended = j + 1
                                break
            j += 1
        else:
            ended = n

        i = max(ended, run_start + 1)

    return signals


def _stop_price(sig: Signal, params: RetestParams) -> float:
    """停在回踩低／MA60 下方一點；風險太窄就拉到 min_risk_pct。"""
    entry = sig.entry_price
    stop = min(float(sig.retest_low), float(sig.ma60)) * (1.0 - params.stop_buffer_pct)
    min_stop = entry * (1.0 - params.min_risk_pct)
    if stop > min_stop:
        stop = min_stop
    if stop >= entry:
        stop = entry * (1.0 - params.min_risk_pct)
    return float(stop)


def simulate(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    params: Optional[RetestParams] = None,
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
        stop = _stop_price(sig, p)
        risk = entry - stop
        if risk <= 0:
            stop = entry * (1.0 - p.min_risk_pct)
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


def _trade_window(df: pd.DataFrame, trade: TradeResult, pad_left: int = 24, pad_right: int = 10) -> tuple[int, int]:
    sig = trade.signal
    start = max(0, min(sig.run_start, sig.peak_idx, trade.entry_idx) - pad_left)
    end = min(len(df) - 1, max(trade.exit_idx, trade.entry_idx, sig.peak_idx) + pad_right)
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
        series = close_full.rolling(n, min_periods=n).mean().iloc[start : end + 1]
        lw = 2.0 if n == 60 else 1.2
        ax.plot(list(xs), series, color=col, lw=lw, label=f"MA{n}")

    ax.axhline(trade.stop_price, color="#e35d5d", ls=":", lw=1.0, alpha=0.85)
    ax.axhline(trade.target_price, color="#3dba7a", ls=":", lw=1.0, alpha=0.8)
    ax.axhline(sig.ma60, color="#3ddc68", ls="--", lw=0.7, alpha=0.55)

    px = sig.peak_idx - start
    ex = trade.entry_idx - start
    xx = trade.exit_idx - start
    if 0 <= px < len(window):
        ax.scatter([px], [sig.peak_high], s=34, color="#f0c14b", zorder=5)
        ax.annotate(
            "突破高",
            (px, sig.peak_high),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            color="#f0c14b",
            fontsize=8,
        )
    if 0 <= ex < len(window):
        ax.axvline(ex, color="#3dba7a", ls="--", lw=0.9)
        ax.scatter([ex], [trade.entry_price], s=42, color="#00e676", marker="^", zorder=6)
        ax.annotate(
            "回踩MA60",
            (ex, trade.entry_price),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            color="#86efac",
            fontsize=8,
        )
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
    extra = f"{title_extra}  " if title_extra else ""
    ax.set_title(
        f"#{trade_no}  {extra}{et.strftime('%m-%d %H:%M')} → {xt.strftime('%m-%d %H:%M')}  "
        f"{trade.exit_reason}  {trade.pnl_pct*100:+.2f}%",
        color="#e8f0ea",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=4)
    step = max(1, len(window) // 6)
    ticks = list(range(0, len(window), step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([window.index[i].strftime("%m-%d %H:%M") for i in ticks], color="#8aa193")
    fig.tight_layout(pad=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _fmt_fwd(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value*100:+.2f}%"


def _img_src(png_path: Path, embed: bool) -> str:
    if embed:
        return f"data:image/png;base64,{base64.b64encode(png_path.read_bytes()).decode('ascii')}"
    return f"img/{png_path.name}"


def _rules_html(params: RetestParams) -> str:
    p = params
    return (
        "<ol class='rules'>"
        "<li><b>週期</b>：台股 Yahoo 1 小時 K（<code>interval=60m</code>、<code>includePrePost=false</code>）。"
        "只留台北時間 <b>09:00–13:30</b> 正規盤 K，盤前集合競價／試搓捨棄。週末與休市日（無 K）略過。</li>"
        "<li><b>標的範圍</b>：TWSE+TPEx 普通股成交額前 200，股價 ≥ 1000 刪掉且不往後補名次。"
        "櫃買報價失敗時只掃上市。</li>"
        f"<li><b>均線</b>：收盤價 SMA{p.ma_n}（MA60）。不要求 MA60 當下上彎（<code>require_rising_ma={p.require_rising_ma}</code>）。</li>"
        "<li><b>起算（真正站上）</b>：前一根收盤 ≤ MA60，本根收盤 &gt; MA60。</li>"
        f"<li><b>站上前必須在均線下</b>：從站上前一根往回，連續收盤 &lt; MA60 至少 <b>{p.min_below} 根</b>，"
        f"且相對過程最高 MA60 的最低點深度 ≥ <b>{p.min_depth*100:.1f}%</b>。</li>"
        f"<li><b>站上那根不能已噴</b>：收盤不得高於 MA60 的 <b>{p.max_cross_stretch*100:.1f}%</b>。</li>"
        f"<li><b>延伸</b>：站上後波段最高價相對當時 MA60 至少拉開 <b>{p.min_ext*100:.1f}%</b>。"
        "中途若收盤跌破 MA60 超過 0.5% 則這波作廢。</li>"
        f"<li><b>回踩止跌進場</b>：延伸達成後、距突破高不超過 <b>{p.max_retest_bars} 根</b>，先碰到 MA60 附近"
        f"（低點在 MA60 的 −{p.max_under*100:.1f}%～+{p.touch_above*100:.1f}%、收盤 ≥ MA60−{p.max_close_below*100:.1f}%），"
        f"觸碰後 <b>{p.confirm_bars} 根內</b>第一根止跌確認（<b>收紅 K</b> 或下影線收在 K 棒前 {100-p.min_close_pos*100:.0f}%；"
        f"若非觸碰當根，收盤還要 ≥ 前一根收盤），且收盤 ≤ MA60+{p.max_entry_stretch*100:.1f}% 才進場。不直接接長黑刀。</li>"
        "<li><b>進場價</b>：止跌確認那根的 <b>收盤價</b>。</li>"
        f"<li><b>停損</b>：min(回踩期間最低, MA60)×(1−{p.stop_buffer_pct*100:.1f}%)；"
        f"若風險 &lt; {p.min_risk_pct*100:.1f}%，改為進場價×(1−{p.min_risk_pct*100:.1f}%)。"
        "下一根起，低點碰到停損價就出場。</li>"
        f"<li><b>停利</b>：進場價 + {p.target_r:.0f}×風險（{p.target_r:.0f}R）。下一根起，高點碰到目標價就出場。</li>"
        f"<li><b>時間出場</b>：進場後第 {p.time_bars} 根收盤；資料不夠長則記為未平，用最後一根收盤計帳面。</li>"
        "<li><b>成本</b>：以下報酬<b>未扣</b>手續費、證交稅、滑價。</li>"
        "</ol>"
    )


def write_tw_html(
    path: Path,
    hits: List[TwHit],
    universe: List[dict],
    period: str,
    date: str,
    funnel: Optional[Dict[str, int]] = None,
    embed: bool = False,
    params: Optional[RetestParams] = None,
    window_label: str = "",
) -> Path:
    stats = summarize_trades([h.trade for h in hits])
    stats.update(curve_stats(hits))
    p = params or loose_params()
    cards: List[str] = []
    best_label = "—"
    worst_label = "—"
    if hits and stats["best_i"] >= 0:
        bh = hits[stats["best_i"]]
        best_label = (
            f"{bh.row['code']} {bh.row['name']} "
            f"{bh.df.index[bh.trade.entry_idx].strftime('%m-%d %H:%M')} "
            f"{bh.trade.pnl_pct*100:+.2f}%"
        )
        wh = hits[stats["worst_i"]]
        worst_label = (
            f"{wh.row['code']} {wh.row['name']} "
            f"{wh.df.index[wh.trade.entry_idx].strftime('%m-%d %H:%M')} "
            f"{wh.trade.pnl_pct*100:+.2f}%"
        )
    for i, hit in enumerate(hits, 1):
        t = hit.trade
        df = hit.df
        et = df.index[t.entry_idx]
        xt = df.index[t.exit_idx]
        cls = "pnl-win" if t.pnl_points > 0 else ("pnl-flat" if t.pnl_points == 0 else "pnl-loss")
        risk = t.entry_price - t.stop_price
        img_name = f"t{i:02d}_{hit.row['code']}_{et.strftime('%m%d_%H%M')}.png"
        label = f"{hit.row['code']} {hit.row['name']}"
        png_path = draw_trade_png(df, t, path.parent / "img" / img_name, i, title_extra=label)
        src = _img_src(png_path, embed)
        s = t.signal
        cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div class='card-title'><span class='trade-no'>#{i} · {escape(label)}</span>"
            f"<span class='trade-time'>{escape(et.strftime('%Y-%m-%d %H:%M'))} → {escape(xt.strftime('%m-%d %H:%M'))}</span></div>"
            f"<div class='card-pnl {cls}'>{t.pnl_pct*100:+.2f}%</div>"
            "</header>"
            f"<div class='tags'><span class='tag tag-info'>{escape(hit.row['symbol'])}</span>"
            f"<span class='tag'>{escape(t.exit_reason)}</span>"
            f"<span class='tag'>延伸 {s.ext_pct*100:.1f}%</span>"
            f"<span class='tag'>下面 {s.bars_below} 根</span>"
            f"<span class='tag'>距MA60 {(t.entry_price / s.ma60 - 1)*100:+.2f}%</span></div>"
            "<pre class='trade-detail'>"
            f"entry {t.entry_price:.2f}  stop {t.stop_price:.2f} (−{risk:.2f})\n"
            f"target {t.target_price:.2f}  exit {t.exit_price:.2f} {t.exit_reason}  {t.pnl_points:+.2f}  {trade_r(t):+.2f}R\n"
            f"突破高 {s.peak_high:.2f} @ {df.index[s.peak_idx].strftime('%m-%d %H:%M')}  "
            f"MA60 {s.ma60:.2f}  破底深度 {s.depth_pct*100:.1f}%\n"
            f"fwd +1d {_fmt_fwd(t.fwd_1d)}  +3d {_fmt_fwd(t.fwd_3d)}  +5d {_fmt_fwd(t.fwd_5d)}"
            "</pre>"
            f"<div class='mini-chart'><img src='{src}' alt='{escape(label)}' "
            "style='width:100%;display:block;border-radius:10px'/></div>"
            "</article>"
        )

    table_rows: List[str] = []
    for i, hit in enumerate(hits, 1):
        t = hit.trade
        df = hit.df
        et = df.index[t.entry_idx]
        xt = df.index[t.exit_idx]
        cls = "pnl-win" if t.pnl_points > 0 else ("pnl-flat" if t.pnl_points == 0 else "pnl-loss")
        table_rows.append(
            "<tr>"
            f"<td>{i}</td>"
            f"<td>{escape(hit.row['code'])} {escape(hit.row['name'])}</td>"
            f"<td>做多</td>"
            f"<td>{escape(et.strftime('%m-%d %H:%M'))}</td>"
            f"<td>{t.entry_price:.2f}</td>"
            f"<td>{escape(xt.strftime('%m-%d %H:%M'))}</td>"
            f"<td>{t.exit_price:.2f}</td>"
            f"<td>{escape(t.exit_reason)}</td>"
            f"<td class='{cls}'>{t.pnl_pct*100:+.2f}%</td>"
            f"<td class='{cls}'>{trade_r(t):+.2f}R</td>"
            "</tr>"
        )
    table_html = ""
    if table_rows:
        table_html = (
            "<h2>逐筆交易</h2>"
            "<table class='trades'><thead><tr>"
            "<th>#</th><th>標的</th><th>方向</th><th>進場</th><th>進場價</th>"
            "<th>出場</th><th>出場價</th><th>原因</th><th>損益</th><th>R</th>"
            "</tr></thead><tbody>"
            + "".join(table_rows)
            + "</tbody></table>"
        )

    cutoff = universe[-1]["amount"] / 1e8 if universe else 0
    fun = funnel or {}
    fwd1 = _fmt_fwd(stats.get("fwd_1d"))
    fwd3 = _fmt_fwd(stats.get("fwd_3d"))
    fwd5 = _fmt_fwd(stats.get("fwd_5d"))
    reasons = stats.get("reasons") or {}
    window_note = f"<br/>進場窗 {escape(window_label)}" if window_label else ""
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>台股 1h 突破回踩 MA60</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,sans-serif}}
.page{{max-width:920px;margin:0 auto;padding:14px 12px 32px}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
h1{{font-size:18px;margin:0 0 6px}} h2{{font-size:15px;margin:16px 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.55}}
.rules{{margin:0;padding-left:1.3em;color:#c9d1d9;font-size:13px;line-height:1.65}}
.rules li{{margin:6px 0}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:18px;margin-top:4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px;margin-bottom:14px}}
.card-header{{display:flex;justify-content:space-between;gap:10px}}
.trade-no{{font-weight:700}} .trade-time{{font-size:12px;color:#8b949e}}
.card-pnl{{font-weight:700}} .pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.tags{{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}}
.tag{{font-size:11px;padding:3px 8px;border-radius:999px;border:1px solid #30363d;color:#79c0ff}}
.trade-detail{{background:#0d1117;padding:10px;border-radius:10px;font-size:12px;white-space:pre-wrap}}
.empty{{text-align:center;color:#8b949e;padding:40px 12px;border:1px solid #30363d;border-radius:14px}}
.bestworst{{font-size:13px;color:#c9d1d9;line-height:1.6}}
table.trades{{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}}
table.trades th,table.trades td{{border-bottom:1px solid #21262d;padding:6px 4px;text-align:right}}
table.trades th:first-child,table.trades td:first-child,table.trades th:nth-child(2),table.trades td:nth-child(2){{text-align:left}}
table.trades th{{color:#8b949e;font-weight:600}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>台股 1h 突破後回踩 MA60 · {escape(period)}</h1>
<p class="muted">基準日 {escape(date)} · 掃描 {len(universe)} 檔 · 成交額末名約 {cutoff:.1f} 億{window_note}
<br/>報酬未扣手續費、證交稅、滑價。加總％是各筆相加，不是組合複利。K 線圖綠三角＝進場、叉＝出場、綠粗線＝MA60。</p>
<h2>觸發規則（照程式）</h2>
{_rules_html(p)}
<p class="muted">漏斗：站上 {fun.get('cross', 0)} → 成波 {fun.get('cross_ok', 0)} → 有延伸 {fun.get('extended', 0)} → 全區間進場 {fun.get('entry', 0)} → 本窗 {stats['count']}
· 太短 {fun.get('too_short', 0)} · 不夠深 {fun.get('shallow', 0)} · 站上已噴 {fun.get('cross_extended', 0)}
· 轉空 {fun.get('breakdown', 0)} · 回踩逾時 {fun.get('retest_timeout', 0)} · 延伸被追上 {fun.get('ext_faded', 0)}
<br/>出場：2R {reasons.get('target', 0)} · 停損 {reasons.get('stop', 0)} · 時間 {reasons.get('time', 0)} · 未平 {reasons.get('open', 0)}
· 收盤後 +1d {fwd1} · +3d {fwd3} · +5d {fwd5}</p>
<div class="cards">
<div class="card">訊號數<b>{stats['count']}</b></div>
<div class="card">勝率<b>{stats['win_rate']:.1f}%</b></div>
<div class="card">已平勝率<b>{stats['closed_win_rate']:.1f}%</b></div>
<div class="card">平均<b class="{'pnl-win' if stats['avg_pct']>=0 else 'pnl-loss'}">{stats['avg_pct']*100:+.2f}%</b></div>
<div class="card">中位數<b class="{'pnl-win' if stats['median_pct']>=0 else 'pnl-loss'}">{stats['median_pct']*100:+.2f}%</b></div>
<div class="card">總報酬<b class="{'pnl-win' if stats['total_pct']>=0 else 'pnl-loss'}">{stats['total_pct']*100:+.2f}%</b></div>
<div class="card">總R<b class="{'pnl-win' if stats['total_r']>=0 else 'pnl-loss'}">{stats['total_r']:+.2f}R</b></div>
<div class="card">平均R<b class="{'pnl-win' if stats['avg_r']>=0 else 'pnl-loss'}">{stats['avg_r']:+.2f}R</b></div>
<div class="card">最大單筆虧<b class="pnl-loss">{stats['worst_pct']*100:+.2f}%</b></div>
<div class="card">最大回撤<b class="pnl-loss">{stats['max_dd_pct']*100:.2f}%</b></div>
<div class="card">標的<b>{len({h.row['code'] for h in hits})}</b></div>
</div>
<p class="bestworst">最好一筆：{escape(best_label)}<br/>最差一筆：{escape(worst_label)}
<br/>總報酬是各筆報酬相加。最大回撤是依出場時間累加後，高點到低點的最大落差（百分點），各筆等權、允許同時持有，不是單一資金複利。</p>
{table_html}
</section>
{''.join(cards) or "<div class='empty'>這段期間沒有突破回踩 MA60 訊號</div>"}
</div></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def scan_symbol(
    row: dict,
    range_: str,
    params: RetestParams,
    days: int,
    funnel: Optional[Dict[str, int]] = None,
    max_price: Optional[float] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> tuple[List[TwHit], dict]:
    meta = {**row, "bars": 0, "error": "", "n_sig": 0, "n_trade": 0}
    try:
        df = fetch_yahoo_1h(row["symbol"], range_)
    except Exception as exc:  # noqa: BLE001
        meta["error"] = str(exc)[:80]
        return [], meta
    if len(df):
        df = df.loc[session_mask(df.index)].copy()
    meta["bars"] = int(len(df))
    if len(df) < params.ma_n + 10:
        meta["error"] = "too_few_bars"
        return [], meta
    local_fun: Dict[str, int] = {}
    sigs = detect_signals(df, params, funnel=local_fun)
    if funnel is not None:
        for k, v in local_fun.items():
            funnel[k] = funnel.get(k, 0) + v
    if start_date is not None or end_date is not None:
        sigs = filter_entry_dates(df, sigs, start_date, end_date)
    else:
        sigs = filter_entry_window(df, sigs, days)
    if max_price is not None:
        n_hi = sum(1 for s in sigs if s.entry_price >= max_price)
        if n_hi and funnel is not None:
            funnel["price_cap"] = funnel.get("price_cap", 0) + n_hi
        sigs = [s for s in sigs if s.entry_price < max_price]
    trades = simulate(df, sigs, params)
    meta["n_sig"] = len(sigs)
    meta["n_trade"] = len(trades)
    return [TwHit(row, t, df) for t in trades], meta


def dump_hits_json(path: Path, hits: List[TwHit], stats: dict, funnel: dict, extra: dict) -> Path:
    rows = []
    for hit in hits:
        t = hit.trade
        df = hit.df
        s = t.signal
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
                "r": trade_r(t),
                "side": "long",
                "reason": t.exit_reason,
                "ext_pct": s.ext_pct,
                "ma60": s.ma60,
                "peak_high": s.peak_high,
                "peak_time": str(df.index[s.peak_idx]),
                "retest_low": s.retest_low,
                "bars_below": s.bars_below,
                "depth_pct": s.depth_pct,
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


def _merge_watch(universe: List[dict]) -> List[dict]:
    have = {r["code"] for r in universe}
    extra: List[dict] = []
    for w in WATCH:
        if w["code"] in have:
            continue
        extra.append(
            {
                "rank": 0,
                "code": w["code"],
                "name": w["name"],
                "market": w["market"],
                "amount": 0,
                "close": None,
                "symbol": yahoo_symbol(w["code"], w["market"]),
                "watch": True,
            }
        )
    return extra + universe


def resolve_pool(limit: int, pool: int) -> int:
    """成交額前 limit，不往後補。pool>0 才額外擴大候選。"""
    if limit <= 0:
        return 0
    if pool and pool > 0:
        return int(pool)
    return int(limit)


CONFIG_ENV = REPO / "tg_config.env"
if not CONFIG_ENV.exists():
    CONFIG_ENV = Path(__file__).resolve().parent / "tg_config.env"
STATE_PATH = REPO / "output" / "tw_1h_ma60_alert_state.json"


def load_dotenv() -> None:
    if not CONFIG_ENV.exists():
        return
    for line in CONFIG_ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(name, default)
    return v if v not in (None, "") else default


def tg_send(token: str, chat_id: str, text: str, dry_run: bool = False) -> bool:
    if dry_run:
        print("[dry-run]\n" + text)
        return True
    if requests is None:
        print("pip install requests", file=sys.stderr)
        return False
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True},
        timeout=30,
    )
    if not r.ok:
        print(f"[tg] HTTP {r.status_code}: {r.text[:300]}", file=sys.stderr)
        return False
    data = r.json()
    if not data.get("ok"):
        print(f"[tg] API error: {data}", file=sys.stderr)
        return False
    return True


def _load_state() -> dict:
    if not STATE_PATH.exists():
        return {"alerted": []}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"alerted": []}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _alert_key(row: dict, df: pd.DataFrame, sig: Signal) -> str:
    ts = df.index[sig.entry_idx]
    return f"{row['code']}|{ts.isoformat()}|{sig.entry_price:.2f}"


def fmt_alert(row: dict, df: pd.DataFrame, sig: Signal) -> str:
    ts = df.index[sig.entry_idx]
    last = float(df["Close"].iloc[-1])
    dist = (sig.entry_price / sig.ma60 - 1.0) * 100
    return (
        f"🟢 <b>突破 MA60 回測</b> {row['code']} {row['name']}\n"
        f"時間: <code>{ts.strftime('%Y-%m-%d %H:%M')}</code>\n"
        f"現價/進場: <code>{last:.2f}</code> / <code>{sig.entry_price:.2f}</code>\n"
        f"MA60: <code>{sig.ma60:.2f}</code> 距均線 {dist:+.2f}%\n"
        f"突破高: <code>{sig.peak_high:.2f}</code> @ {df.index[sig.peak_idx].strftime('%m-%d %H:%M')}\n"
        f"下面 {sig.bars_below} 根 · 深度 {sig.depth_pct*100:.1f}% · 延伸 {sig.ext_pct*100:.1f}%\n"
        f"#晶心科型 #MA60回測 #{row['code']}"
    )


def cmd_alert(args) -> int:
    load_dotenv()
    token = _env("TELEGRAM_BOT_TOKEN")
    chat_id = _env("TELEGRAM_CHAT_ID")
    if not args.dry_run and (not token or not chat_id):
        print("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (see tg_config.env.example)", file=sys.stderr)
        return 2
    if args.test:
        ok = tg_send(
            token or "",
            chat_id or "",
            f"✅ 台股 1h MA60 回測通知測試\n{datetime.now(TPE).strftime('%Y-%m-%d %H:%M:%S')} 台北",
            dry_run=args.dry_run,
        )
        return 0 if ok else 1

    interval = args.interval if args.interval is not None else int(_env("POLL_SECONDS", "60") or 60)
    lookback_hours = args.lookback_hours if args.lookback_hours is not None else float(_env("LOOKBACK_HOURS", "12") or 12)
    print(
        f"TW 1h MA60 回測 TG | interval={interval}s | dry_run={args.dry_run} | "
        f"lookback={lookback_hours}h | limit={args.limit}"
    )
    while True:
        try:
            _alert_once(token or "", chat_id or "", args, lookback_hours)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {exc}", file=sys.stderr)
            traceback.print_exc()
        if args.once:
            break
        time.sleep(max(15, interval))
    return 0


def _alert_once(token: str, chat_id: str, args, lookback_hours: float) -> None:
    params = loose_params()
    date = resolve_twse_date(args.date or last_tw_session_yyyymmdd())
    pool = resolve_pool(args.limit, args.pool)
    raw = fetch_top_turnover(date, pool)
    price_cap = None if args.max_price is None or args.max_price <= 0 else float(args.max_price)
    helper_cap = None if price_cap is None else price_cap - 1e-9
    keep_n = 0 if pool == args.limit and args.limit > 0 else args.limit
    universe, _dropped = filter_by_max_price(raw, helper_cap, keep_n)
    if args.watch:
        universe = _merge_watch(universe)
    state = _load_state()
    alerted: Set[str] = set(state.get("alerted") or [])
    first_run = not STATE_PATH.exists() or (not alerted and not state.get("initialized"))
    now = datetime.now(TPE)
    cutoff = now.timestamp() - lookback_hours * 3600
    new_hits: List[tuple[str, dict, pd.DataFrame, Signal]] = []

    for row in universe:
        try:
            df = fetch_yahoo_1h(row["symbol"], args.range_)
        except Exception as exc:  # noqa: BLE001
            print(f"  {row['symbol']} {exc}", file=sys.stderr)
            continue
        if len(df) < params.ma_n + 10:
            continue
        for sig in detect_signals(df, params):
            if price_cap is not None and sig.entry_price >= price_cap:
                continue
            ts = df.index[sig.entry_idx]
            ts_utc = ts.tz_convert("UTC") if getattr(ts, "tzinfo", None) else ts
            if ts_utc.timestamp() < cutoff:
                continue
            k = _alert_key(row, df, sig)
            if k in alerted:
                continue
            new_hits.append((k, row, df, sig))
        time.sleep(max(0.05, args.sleep))

    if first_run and not args.seed_alert:
        for k, *_ in new_hits:
            alerted.add(k)
        state["alerted"] = sorted(alerted)[-400:]
        state["initialized"] = True
        state["last_scan"] = now.isoformat()
        _save_state(state)
        print(f"[{now.strftime('%H:%M:%S')}] init: marked {len(new_hits)} recent, skip send")
        return

    sent = 0
    for k, row, df, sig in new_hits:
        ok = tg_send(token, chat_id, fmt_alert(row, df, sig), dry_run=args.dry_run)
        if ok:
            alerted.add(k)
            sent += 1
            ts = df.index[sig.entry_idx]
            print(f"[alert] {row['code']} {row['name']} {ts.strftime('%m-%d %H:%M')} @{sig.entry_price:.2f}")

    state["alerted"] = sorted(alerted)[-400:]
    state["initialized"] = True
    state["last_scan"] = now.isoformat()
    _save_state(state)
    print(f"[{now.strftime('%H:%M:%S')}] scan ok new={len(new_hits)} sent={sent}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="台股 1h 晶心科型 MA60 突破回測")
    p.add_argument("--date", default="", help="YYYYMMDD，預設上一個交易日")
    p.add_argument("--limit", type=int, default=200, help="成交額前 N；0 = 不限成交額")
    p.add_argument("--pool", type=int, default=0, help="先取成交額前 N 再過濾；0 = 等於 --limit，不往後補")
    p.add_argument("--max-price", type=float, default=1000, help="股價 1000 以上刪掉；0 不過濾")
    p.add_argument("--days", type=int, default=7, help="只統計進場落在最近 N 日的訊號")
    p.add_argument("--from-date", default="", help="YYYY-MM-DD，進場日起（含）；設了就不用 --days")
    p.add_argument("--to-date", default="", help="YYYY-MM-DD，進場日迄（含）")
    p.add_argument("--embed", action="store_true", help="HTML 把圖內嵌成 data URI，單檔可開")
    p.add_argument("--range", dest="range_", default="2mo", help="Yahoo 1h 下載區間")
    p.add_argument("--sleep", type=float, default=0.18)
    p.add_argument("--watch", action="store_true", help="額外納入晶心科／中美晶／系統電／GIS-KY／立積")
    p.add_argument("--pages", action="store_true")
    p.add_argument("--html", default="")
    p.add_argument("--json", dest="json_path", default="")
    p.add_argument("--alert", action="store_true", help="Telegram 輪詢：突破後回測 MA60 才通知")
    p.add_argument("--once", action="store_true", help="只掃一次")
    p.add_argument("--dry-run", action="store_true", help="只印通知不送")
    p.add_argument("--test", action="store_true", help="送一則測試到 Telegram")
    p.add_argument("--seed-alert", action="store_true", help="第一次就送近期訊號")
    p.add_argument("--interval", type=int, default=None)
    p.add_argument("--lookback-hours", type=float, default=None)
    args = p.parse_args(argv)
    if args.alert or args.test:
        return cmd_alert(args)

    params = loose_params()
    date = resolve_twse_date(args.date or last_tw_session_yyyymmdd())
    start_date = _parse_ymd(args.from_date)
    end_date = _parse_ymd(args.to_date)
    pool = resolve_pool(args.limit, args.pool)
    print(
        f"universe date={date} limit={args.limit} pool={pool} days={args.days} "
        f"from={start_date} to={end_date} range={args.range_} max_price={args.max_price}"
    )
    raw = fetch_top_turnover(date, pool)
    price_cap = None if args.max_price is None or args.max_price <= 0 else float(args.max_price)
    helper_cap = None if price_cap is None else price_cap - 1e-9
    # 成交額前 N 之後刪股價門檻；不足 N 也不用更後面的名次補。
    keep_n = 0 if pool == args.limit and args.limit > 0 else args.limit
    universe, dropped = filter_by_max_price(raw, helper_cap, keep_n)
    args.max_price = price_cap
    if dropped:
        print(
            "drop price>="
            + str(args.max_price)
            + f" n={len(dropped)}: "
            + ", ".join(f"{r['code']} {r['close']}" for r in dropped[:12])
            + (" …" if len(dropped) > 12 else "")
        )
    if args.watch:
        universe = _merge_watch(universe)
    if not universe:
        print("no universe", file=sys.stderr)
        return 1
    print(
        f"keep {len(universe)}  {universe[0]['code']} {universe[0]['name']} "
        f"{(universe[0]['amount'] or 0)/1e8:.1f}億 / {universe[0]['close']} · "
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
            args.days,
            funnel=funnel,
            max_price=price_cap,
            start_date=start_date,
            end_date=end_date,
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
    stats = summarize_trades([h.trade for h in hits])
    stats.update(curve_stats(hits))
    print(
        f"done scanned={scanned} errors={errors} trades={stats['count']} "
        f"WR={stats['win_rate']:.1f}% pnl%={stats['total_pct']*100:+.2f} "
        f"R={stats['total_r']:+.2f} dd={stats['max_dd_pct']*100:.2f}% funnel={funnel}"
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
        "days": args.days,
        "from_date": str(start_date) if start_date else "",
        "to_date": str(end_date) if end_date else "",
        "range": args.range_,
        "limit": args.limit,
        "max_price": args.max_price,
        "generated": datetime.now(TPE).isoformat(timespec="seconds"),
        "branch": _git_branch(),
    }
    html_path = Path(args.html).resolve() if args.html else None
    if html_path is None and args.pages:
        html_path = PAGES
    if html_path:
        if start_date or end_date:
            period_label = f"{start_date or '…'}～{end_date or '…'} · Yahoo {args.range_} 1h · 成交額前{args.limit}"
            window_label = f"{start_date or '…'}～{end_date or '…'}（含，台北交易日）"
        else:
            period_label = f"{args.days}d · Yahoo {args.range_} 1h · 成交額前{args.limit}"
            window_label = f"最近 {args.days} 日"
        if args.max_price is not None:
            period_label += f" · 刪股價≥{args.max_price:g}後{len(universe)}檔"
        out = write_tw_html(
            html_path,
            hits,
            universe,
            period_label,
            date,
            funnel=funnel,
            embed=args.embed,
            params=params,
            window_label=window_label,
        )
        if not args.embed:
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
