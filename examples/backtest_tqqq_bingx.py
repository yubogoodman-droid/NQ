#!/usr/bin/env python3
"""TQQQ 永續 1m 破底翻：台北 2026-09-03 → 2026-12-02。只讀 BingX 公開 K 線，不下單。

NQ 點數門檻先除以 27000 變成百分比，再乘 3（TQQQ 約 3 倍 Nasdaq）後，
乘上這段 TQQQ 的中位價，換成價格距離。均線長度、K 棒數、美東時段不變。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nq_ma_reclaim import (  # noqa: E402
    REPO_ROOT,
    detect_signals,
    simulate,
    to_et,
    write_html_report,
    write_view_html,
)

TPE = ZoneInfo("Asia/Taipei")
SYMBOL = "NCSKTQQQ2USD-USDT"
API = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
NQ_REF = 27000.0
LEVERAGE = 3.0
CACHE = Path("/tmp/tqqq_bingx_1m.parquet")
OUT = REPO_ROOT / "docs" / "nq-ma-reclaim" / "tqqq-202609.html"

# NQ 點數 → 佔 27000 的百分比。主要結果再乘 3。
POINT_RULES = [
    ("跌破深度", 10.0),
    ("停損緩衝", 15.0),
    ("貼著 MA20", 16.0),
    ("MA20 五根斜率下限", -5.0),
    ("貼線斜率上限", 0.5),
    ("風險上限", 130.0),
    ("非 QA 風險上限", 85.0),
    ("MA200 貼線", 40.0),
    ("MA60 緩衝", 10.0),
    ("MA60 至少離開", 6.0),
    ("品質：MA5 五根", 15.0),
    ("品質：MA60 五根", -8.0),
    ("目標外的 MA200 提前停利", 5.0),
]


def fetch_chunk(start_ms: int, end_ms: int) -> list[dict]:
    url = (
        f"{API}?symbol={SYMBOL}&interval=1m&startTime={start_ms}"
        f"&endTime={end_ms}&limit=1440"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "nq-backtest"})
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                payload = json.loads(resp.read().decode())
            if payload.get("code") not in (0, "0", None):
                raise RuntimeError(payload.get("msg") or payload.get("code"))
            return list(payload.get("data") or [])
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chunk {start_ms} failed: {last_err}")


def load_klines() -> pd.DataFrame:
    if CACHE.exists():
        df = pd.read_parquet(CACHE)
        print(f"[cache] {CACHE} rows={len(df)}", file=sys.stderr)
        return df
    start = datetime(2026, 8, 30, 0, 0, tzinfo=TPE)
    end = datetime(2026, 12, 3, 6, 0, tzinfo=TPE)
    rows: list[dict] = []
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(minutes=1440), end)
        part = fetch_chunk(int(cur.timestamp() * 1000), int(nxt.timestamp() * 1000))
        rows.extend(part)
        print(f"[bingx] {cur.isoformat()} bars={len(part)}", file=sys.stderr)
        cur = nxt
        time.sleep(0.15)
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"].astype("int64"), unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.to_parquet(CACHE)
    return df


def sim_kwargs(scale: float) -> dict:
    return dict(
        ma200_tp_lo=40.0 * scale,
        ma200_tp_hi=55.0 * scale,
        ma200_tp_d60=18.0 * scale,
        ma200_near_over_hi=15.0 * scale,
        ma200_near_pts=5.0 * scale,
        ma60_up_near=20.0 * scale,
        ma60_up_min_gap=25.0 * scale,
        ma60_up_buffer=5.0 * scale,
    )


def run_book(df: pd.DataFrame, scale: float):
    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel, pt_scale=scale)
    trades = simulate(df, sigs, **sim_kwargs(scale))
    return sigs, trades, funnel


def trade_rows(df: pd.DataFrame, trades) -> list[dict]:
    start = datetime(2026, 9, 3, 0, 0, tzinfo=TPE)
    end = datetime(2026, 12, 3, 0, 0, tzinfo=TPE)
    rows = []
    for t in trades:
        ent = df.index[t.entry_idx]
        if not (start <= ent.tz_convert(TPE) < end):
            continue
        ext = df.index[t.exit_idx]
        risk = float(t.entry_price - t.stop_price)
        pnl = float(t.pnl_points)
        pct = 100.0 * pnl / float(t.entry_price) if t.entry_price else 0.0
        rows.append(
            {
                "entry_tpe": ent.tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
                "exit_tpe": ext.tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
                "entry_et": ent.strftime("%m-%d %H:%M"),
                "side": "多",
                "entry": round(float(t.entry_price), 4),
                "exit": round(float(t.exit_price), 4),
                "pnl": round(pnl, 4),
                "pct": round(pct, 4),
                "r": round(pnl / risk, 3) if risk else 0.0,
                "reason": t.exit_reason,
                "q": t.quality,
                "weekday": ent.tz_convert(TPE).strftime("%a"),
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    wins = sum(1 for r in rows if r["pnl"] > 0)
    flats = sum(1 for r in rows if r["pnl"] == 0)
    total_pct = sum(r["pct"] for r in rows)
    total_r = sum(r["r"] for r in rows)
    eq = peak = max_dd = 0.0
    for r in rows:
        eq += r["pct"]
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
    worst = min(rows, key=lambda r: r["pct"]) if rows else None
    return {
        "n": n,
        "wins": wins,
        "flats": flats,
        "losses": n - wins - flats,
        "win_rate": round(100.0 * wins / n, 1) if n else 0.0,
        "total_pct": round(total_pct, 3),
        "total_r": round(total_r, 3),
        "avg_pct": round(total_pct / n, 3) if n else 0.0,
        "avg_r": round(total_r / n, 3) if n else 0.0,
        "max_loss_pct": round(worst["pct"], 3) if worst else 0.0,
        "max_loss_px": round(worst["pnl"], 4) if worst else 0.0,
        "max_loss_when": worst["entry_tpe"] if worst else "",
        "max_dd_pct": round(max_dd, 3),
    }


def main() -> int:
    pages = "--pages" in sys.argv
    raw = load_klines()
    df = to_et(raw)
    window = df.loc[
        datetime(2026, 9, 3, tzinfo=TPE).astimezone(df.index.tz) : datetime(2026, 12, 3, tzinfo=TPE).astimezone(df.index.tz)
    ]
    ref = float(window["Close"].median())
    scale = (ref / NQ_REF) * LEVERAGE
    scale_plain = ref / NQ_REF
    print(
        f"[scale] median={ref:.4f} x3_scale={scale:.8f} plain_scale={scale_plain:.8f}",
        file=sys.stderr,
    )
    sigs, trades, funnel = run_book(df, scale)
    rows = trade_rows(df, trades)
    for i, row in enumerate(rows, 1):
        row["n"] = i
    primary = summarize(rows)
    _, trades_plain, funnel_plain = run_book(df, scale_plain)
    plain_rows = trade_rows(df, trades_plain)
    plain = summarize(plain_rows)
    weekend = sum(1 for r in rows if r["weekday"] in ("Sat", "Sun"))
    payload = {
        "symbol": SYMBOL,
        "requested": "2026-09-03 → 2026-12-02 Asia/Taipei",
        "data_start_tpe": df.index[0].tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
        "data_end_tpe": df.index[-1].tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
        "bars": len(df),
        "window_bars": len(window),
        "ref_price": round(ref, 4),
        "leverage": LEVERAGE,
        "scale": scale,
        "pct_rules": [
            {"name": name, "nq_pts": pts, "pct_of_nq": round(100.0 * pts / NQ_REF, 4), "pct_on_tqqq": round(100.0 * pts / NQ_REF * LEVERAGE, 4)}
            for name, pts in POINT_RULES
        ],
        "funnel": funnel,
        "primary": primary,
        "weekend_entries": weekend,
        "no_leverage": plain,
        "no_leverage_funnel_taken": funnel_plain.get("taken"),
        "trades": rows,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if pages:
        kept = []
        start = datetime(2026, 9, 3, 0, 0, tzinfo=TPE)
        end = datetime(2026, 12, 3, 0, 0, tzinfo=TPE)
        for t in trades:
            ent = df.index[t.entry_idx].tz_convert(TPE)
            if start <= ent < end:
                kept.append(t)
        note = (
            f"BingX {SYMBOL} 1 分 K。NQ 點數 ÷ 27000 得百分比，再 ×3 後乘中位價 {ref:.2f}。"
            f"這段 {primary['n']} 筆、勝率 {primary['win_rate']:.1f}%、"
            f"合計 {primary['total_pct']:+.2f}% / {primary['total_r']:+.2f}R。"
            "只回測、不下單。圖上時間是美東。"
        )
        write_html_report(
            OUT,
            df,
            kept,
            SYMBOL,
            "TQQQ 永續 · 2026-09-03 → 12-02 台北 · 門檻 ×3",
            funnel=funnel,
            note=note,
            prefix="b",
            timeframe="TQQQ 1m",
            pnl_decimals=3,
            pnl_unit="USDT",
        )
        write_view_html(OUT, dest_name="tqqq-202609-view.html")
        print(f"html={OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
