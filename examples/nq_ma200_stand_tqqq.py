#!/usr/bin/env python3
"""同一套破底站上 MA200，改在 BingX TQQQ 永續上回測。只讀公開 K 線，不下單。

NQ 點數門檻先除以 27000 換成百分比，主要結果再乘 3（TQQQ 約 3 倍 Nasdaq-100）。
均線週期、K 棒數、美東 9:30–10:00 不進，維持原樣。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nq_ma200_stand import (
    ET,
    NQ_POINT_BASE,
    detect_signals,
    simulate,
    to_et,
    write_html_report,
)

SYMBOL = "NCSKTQQQ2USD-USDT"
API = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
TPE = ZoneInfo("Asia/Taipei")
# 主要結果：百分比再乘 3，讓停損停利對應大約同樣的指數波幅。
LEVERAGE = 3.0
# 2026-11-19 起的一個月：原規則是 −4.88%。這三項在該月和 9/3–11/18 都有改善。
# NQ 腳本的預設值沒改。
OPT_ABOVE_STREAK = 8
OPT_STOP_BELOW = 30.0  # ×3 後是價格的 0.333%
OPT_MAX_CLOSE_POS = 0.90  # 收盤落在該根振幅最高 10% 不進


def _get(interval: str, start_ms: int, end_ms: int, limit: int = 1440) -> list:
    query = urllib.parse.urlencode(
        {
            "symbol": SYMBOL,
            "interval": interval,
            "startTime": int(start_ms),
            "endTime": int(end_ms),
            "limit": int(limit),
        }
    )
    url = f"{API}?{query}"
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("code") not in (0, "0", None):
                raise RuntimeError(payload.get("msg") or payload)
            return list(payload.get("data") or [])
        except Exception as exc:  # noqa: BLE001 — retry public quotes
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"BingX {interval} {start_ms} failed: {last_err}")


def fetch_klines(interval: str, start: datetime, end: datetime) -> pd.DataFrame:
    """只打行情 GET。1 分一段最多 1 天，15 分一段最多 10 天，避免 limit=1440 截斷。"""
    step_min = 15 if interval == "15m" else 1
    chunk_bars = 960 if interval == "15m" else 1440
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    rows: list = []
    cursor = start_ms
    step_ms = chunk_bars * step_min * 60 * 1000
    while cursor < end_ms:
        nxt = min(cursor + step_ms, end_ms)
        part = _get(interval, cursor, nxt)
        rows.extend(part)
        print(f"[bingx] {interval} {cursor} → {nxt} bars={len(part)}", file=sys.stderr)
        cursor = nxt
        time.sleep(0.12)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["time"] = pd.to_datetime(frame["time"].astype(np.int64), unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"]).drop_duplicates("time")
    frame = frame.sort_values("time").set_index("time")
    out = frame.rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )
    return to_et(out[["Open", "High", "Low", "Close", "Volume"]])


def _window_trades(df: pd.DataFrame, trades: list, start: pd.Timestamp, end: pd.Timestamp) -> list:
    kept = []
    for trade in trades:
        ts = df.index[trade.entry_idx]
        if start <= ts < end:
            kept.append(trade)
    return kept


def _stats(trades: list) -> dict:
    if not trades:
        return {"n": 0}
    pnl = np.array([t.pnl_points for t in trades], dtype=float)
    entry = np.array([t.entry_price for t in trades], dtype=float)
    risk = np.array([t.entry_price - t.signal.stop_price for t in trades], dtype=float)
    rets = pnl / entry
    rs = np.where(risk > 1e-12, pnl / risk, np.nan)
    eq = np.concatenate([[0.0], np.cumsum(rets)])
    dd = np.maximum.accumulate(eq) - eq
    growth = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(growth)
    dd_compound = 1.0 - growth / peak
    return {
        "n": len(trades),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "flats": int((pnl == 0).sum()),
        "win_rate": float((pnl > 0).mean() * 100.0),
        "sum_pct": float(rets.sum() * 100.0),
        "avg_pct": float(rets.mean() * 100.0),
        "compound_pct": float((growth[-1] - 1.0) * 100.0),
        "total_r": float(np.nansum(rs)),
        "avg_r": float(np.nanmean(rs)),
        "max_loss_pct": float(rets.min() * 100.0),
        "max_dd_pct": float(dd.max() * 100.0),
        "max_dd_compound_pct": float(dd_compound.max() * 100.0),
        "rs": rs,
        "rets": rets,
    }


def _print_trades(df: pd.DataFrame, trades: list, stats: dict) -> None:
    print(
        f"n={stats['n']} win={stats['win_rate']:.2f}% sum={stats['sum_pct']:+.3f}% "
        f"compound={stats['compound_pct']:+.3f}% R={stats['total_r']:+.3f} "
        f"avgR={stats['avg_r']:+.3f} maxLoss={stats['max_loss_pct']:+.3f}% "
        f"dd={stats['max_dd_pct']:.3f}% ddC={stats['max_dd_compound_pct']:.3f}%"
    )
    for i, trade in enumerate(trades, 1):
        et = df.index[trade.entry_idx].tz_convert(TPE)
        xt = df.index[trade.exit_idx].tz_convert(TPE)
        kind = "再進" if trade.signal.entry_kind == "reentry" else "多"
        print(
            f"{i:03d} {et.strftime('%m-%d %H:%M')}→{xt.strftime('%m-%d %H:%M')} {kind} "
            f"{trade.entry_price:.4f}→{trade.exit_price:.4f} {trade.exit_reason} "
            f"{stats['rets'][i - 1] * 100:+.3f}% R={stats['rs'][i - 1]:+.2f}"
        )


def main() -> int:
    load_start = datetime(2026, 11, 10, 0, 0, tzinfo=TPE)
    report_start = pd.Timestamp("2026-11-19 00:00", tz=TPE)
    report_end = pd.Timestamp("2026-12-19 22:27", tz=TPE)
    htf_start = datetime(2026, 10, 1, 0, 0, tzinfo=TPE)
    df = fetch_klines("1m", load_start, report_end.to_pydatetime())
    df15 = fetch_klines("15m", htf_start, report_end.to_pydatetime())
    df = df[df.index < report_end]
    print(
        f"[bars] 1m {len(df)} {df.index[0]} → {df.index[-1]} | 15m {len(df15)}",
        file=sys.stderr,
    )
    rules = (
        "TQQQ永續。門檻＝NQ點數/27000×3。站上MA200連8根，距MA200≤0.333%，"
        "收盤不可落在該根振幅最高10%。停損＝MA200下方0.333%價格，停利+1.111%，"
        "浮盈+0.667%保本。五分糾結、15分MA20下彎、9:30–10:00 ET 不進，維持原規則。"
    )
    for lev, charts in ((LEVERAGE, True),):
        funnel: dict = {}
        signals = detect_signals(
            df,
            funnel=funnel,
            df_15m=df15,
            point_base=NQ_POINT_BASE,
            leverage=lev,
            above_streak=OPT_ABOVE_STREAK,
            stop_below_ma200=OPT_STOP_BELOW,
            max_close_pos=OPT_MAX_CLOSE_POS,
        )
        trades = simulate(
            df,
            signals,
            df_15m=df15,
            funnel=funnel,
            point_base=NQ_POINT_BASE,
            leverage=lev,
            stop_below_ma200=OPT_STOP_BELOW,
            max_close_pos=OPT_MAX_CLOSE_POS,
        )
        trades = _window_trades(df, trades, report_start, report_end)
        stats = _stats(trades)
        print(f"\n=== leverage {lev:g} ===")
        print("funnel", funnel)
        _print_trades(df, trades, stats)
        if charts and trades:
            note = (
                f"各筆報酬相加 {stats['sum_pct']:+.2f}%；一筆結束才進下一筆的複利 {stats['compound_pct']:+.2f}%。"
                f"總R {stats['total_r']:+.2f}。最大單筆 {stats['max_loss_pct']:+.2f}%。"
                f"報酬加總的最大回撤 {stats['max_dd_pct']:.2f}%，複利最大回撤 {stats['max_dd_compound_pct']:.2f}%。"
                "主要結果把 NQ 百分比再乘 3。"
            )
            write_html_report(
                str(Path(__file__).resolve().parent.parent / "docs" / "nq-ma200-stand" / "tqqq-2026-11" / "index.html"),
                df,
                trades,
                "TQQQ永續 NCSKTQQQ2USD-USDT",
                "2026-11-19→12-19 台北；BingX 1m；優化規則",
                funnel=funnel,
                df_15m=df15,
                rules_note=rules,
                extra_note=note,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
