#!/usr/bin/env python3
"""Backtest the MA60 retest on BingX TQQQ perp. Public klines only. No orders.

NQ point distances are converted with NQ ≈ 27000: distance = points / 27000 × price.
Primary run does not multiply by TQQQ's 3x leverage. Pass --leverage 3 to widen them.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nq_ma60_limit import (  # noqa: E402
    NQ_POINT_REF,
    RULES,
    detect_signals,
    simulate,
    write_html_report,
    write_view_html,
)
from nq_ma_reclaim import to_et  # noqa: E402

SYMBOL = "NCSKTQQQ2USD-USDT"
KLINE_URL = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
TPE = ZoneInfo("Asia/Taipei")
REPO = Path(__file__).resolve().parent.parent


def fetch_klines(start: datetime, end: datetime, pause: float = 0.12) -> pd.DataFrame:
    """GET 1m klines. Windows are 1440 minutes, the API limit. No trading endpoints."""
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    step = 1440 * 60 * 1000
    cur = int(start.timestamp() * 1000)
    stop = int(end.timestamp() * 1000)
    rows: list[dict] = []
    while cur < stop:
        nxt = min(cur + step, stop)
        query = urllib.parse.urlencode(
            {
                "symbol": SYMBOL,
                "interval": "1m",
                "startTime": cur,
                "endTime": nxt,
                "limit": 1440,
            }
        )
        url = f"{KLINE_URL}?{query}"
        payload = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "nq-backtest"})
                with urllib.request.urlopen(req, timeout=40) as resp:
                    payload = json.loads(resp.read().decode())
            except Exception as exc:  # noqa: BLE001
                print(f"[data] retry {attempt} {exc}", file=sys.stderr)
                time.sleep(1.5 * (attempt + 1))
                continue
            if payload.get("code") in (0, "0"):
                break
            print(f"[data] retry {attempt} code={payload.get('code')} {payload.get('msg')}", file=sys.stderr)
            payload = None
            time.sleep(1.5 * (attempt + 1))
        if not payload or payload.get("code") not in (0, "0"):
            print(f"[data] empty {cur} → {nxt} {payload}", file=sys.stderr)
        else:
            batch = payload.get("data") or []
            rows.extend(batch)
            print(f"[data] {datetime.fromtimestamp(cur/1000, timezone.utc):%Y-%m-%d %H:%M} bars={len(batch)}", file=sys.stderr)
        cur = nxt
        time.sleep(pause)
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    frame = pd.DataFrame(rows)
    frame["time"] = pd.to_datetime(frame["time"].astype(np.int64), unit="ms", utc=True)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        src = col.lower()
        frame[col] = frame[src].astype(float)
    frame = frame.set_index("time").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame[["Open", "High", "Low", "Close", "Volume"]]


def run(leverage: float = 1.0, html: Path | None = None) -> None:
    # Warm up before 2026-09-03 00:00 Taipei, and keep bars after 12-02 so open trades can exit.
    start = datetime(2026, 9, 1, 16, 0, tzinfo=timezone.utc)  # 2026-09-02 00:00 Taipei
    end = datetime(2026, 12, 3, 8, 0, tzinfo=timezone.utc)  # 2026-12-03 16:00 Taipei
    cache = Path("/tmp/tqqq_bingx_1m.csv")
    if cache.exists():
        raw = pd.read_csv(cache, index_col=0, parse_dates=True)
        if raw.index.tz is None:
            raw.index = raw.index.tz_localize("UTC")
        print(f"[data] cache {cache} bars={len(raw)}", file=sys.stderr)
    else:
        raw = fetch_klines(start, end)
        raw.to_csv(cache)
    df = to_et(raw)
    print(
        f"bars {len(df)} {df.index[0]} → {df.index[-1]} "
        f"TPE {df.index[0].tz_convert(TPE)} → {df.index[-1].tz_convert(TPE)}",
        file=sys.stderr,
    )
    funnel: dict[str, int] = {}
    signals = detect_signals(df, funnel=funnel, pct_ref=NQ_POINT_REF, leverage=leverage)
    trades = simulate(df, signals, pct_ref=NQ_POINT_REF, leverage=leverage)
    win_start = pd.Timestamp("2026-09-03 00:00", tz=TPE)
    win_end = pd.Timestamp("2026-12-03 00:00", tz=TPE)
    kept = [t for t in trades if win_start <= df.index[t.entry_idx].tz_convert(TPE) < win_end]
    pnls = np.array([t.pnl_points for t in kept], dtype=float)
    entries = np.array([t.entry_price for t in kept], dtype=float)
    risks = np.array([t.entry_price - t.stop_price for t in kept], dtype=float)
    rets = pnls / entries * 100.0
    rs = pnls / risks
    wins = int((pnls > 1e-9).sum())
    flats = int((np.abs(pnls) <= 1e-9).sum())
    losses = int((pnls < -1e-9).sum())
    eq = np.cumsum(rets) if len(rets) else np.array([0.0])
    dd = eq - np.maximum.accumulate(eq)
    print("leverage", leverage, "funnel", funnel, "signals", len(signals), "kept", len(kept))
    print(
        f"wins {wins} flats {flats} losses {losses} wr {100*wins/len(kept):.2f} "
        f"pnl {pnls.sum():.4f} ret {rets.sum():.3f}% total_r {rs.sum():.3f} "
        f"avg {pnls.mean():.4f} avg_pct {rets.mean():.4f}% avg_r {rs.mean():.3f} "
        f"max_loss {pnls.min():.4f} max_loss_pct {rets.min():.3f}% max_dd {dd.min():.3f}%"
    )
    print("---TRADES---")
    for i, t in enumerate(kept, 1):
        et = df.index[t.entry_idx].tz_convert(TPE)
        xt = df.index[t.exit_idx].tz_convert(TPE)
        risk = t.entry_price - t.stop_price
        pct = t.pnl_points / t.entry_price * 100.0
        r = t.pnl_points / risk
        print(
            f"{i}\t{et:%Y-%m-%d %H:%M}\t{xt:%Y-%m-%d %H:%M}\t多\t"
            f"{t.entry_price:.4f}\t{t.exit_price:.4f}\t{t.pnl_points:+.4f}\t{pct:+.3f}%\t{r:+.2f}R\t{t.exit_reason}"
        )
    if html is not None and leverage == 1.0:
        shown = df.tz_convert(TPE)
        rules = (
            RULES
            + " 點數門檻以 NQ 27000 換算成價格百分比後套在 TQQQ，不另乘 3。"
            + " 時間為台北。只讀 BingX 公開 K 線，沒有下單。"
        )
        write_html_report(
            html,
            shown,
            kept,
            SYMBOL,
            "2026-09-03 → 2026-12-02 台北",
            funnel=funnel,
            title="TQQQ 永續 · 破底後回踩 MA60",
            rules=rules,
        )
        print(write_view_html(html.resolve()))


if __name__ == "__main__":
    lev = 1.0
    out = REPO / "docs" / "nq-ma60-limit" / "tqqq-202609" / "index.html"
    if "--leverage" in sys.argv:
        lev = float(sys.argv[sys.argv.index("--leverage") + 1])
        out = None
    if "--no-html" in sys.argv:
        out = None
    run(leverage=lev, html=out)
