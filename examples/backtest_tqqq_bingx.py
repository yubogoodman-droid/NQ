#!/usr/bin/env python3
"""BingX TQQQ 永續：一分 K 合成五分 K，沿用破三小時低後 5/20 多排站上 MA60。

只讀公開 K 線，不下單。
停損把 NQ 20 點換成 27000 的百分比，再乘 3（TQQQ 槓桿）當成主要結果。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nq.backtest import run_backtest
from nq.report import build_report_html
from nq.strategy import NQWBottomStrategy

TPE = ZoneInfo("Asia/Taipei")
SYMBOL = "NCSKTQQQ2USD-USDT"
API = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
NQ_REF = 27000.0
STOP_NQ_POINTS = 20.0
LEVERAGE = 3.0
# 20/27000 = 0.0741% 的指數波動；TQQQ 約 3 倍，主要結果乘 3。
STOP_PCT = STOP_NQ_POINTS / NQ_REF * LEVERAGE
WIN_START = datetime(2026, 9, 3, 0, 0, tzinfo=TPE)
WIN_END = datetime(2026, 12, 3, 0, 0, tzinfo=TPE)
FETCH_START = datetime(2026, 8, 31, 0, 0, tzinfo=TPE)


def _get(start_ms: int, end_ms: int) -> list[dict]:
    query = urllib.parse.urlencode(
        {
            "symbol": SYMBOL,
            "interval": "1m",
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": 1440,
        }
    )
    url = f"{API}?{query}"
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nq-backtest"})
            with urllib.request.urlopen(req, timeout=40) as resp:
                payload = json.loads(resp.read().decode())
            if payload.get("code") not in (0, "0", None):
                raise RuntimeError(payload.get("msg") or payload)
            data = payload.get("data") or []
            if isinstance(data, dict):
                data = data.get("data") or data.get("klines") or []
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"BingX klines failed {start_ms}-{end_ms}: {last_err}")


def fetch_1m(start: datetime, end: datetime) -> pd.DataFrame:
    cache = Path("/tmp/tqqq_bingx_1m.pkl")
    if cache.exists():
        cached = pd.read_pickle(cache)
        print(f"[data] cache {cache} bars={len(cached)}", file=sys.stderr)
        return cached
    rows: list[dict] = []
    cursor = start
    step = timedelta(minutes=1440)
    while cursor < end:
        nxt = min(cursor + step, end)
        chunk = _get(int(cursor.timestamp() * 1000), int(nxt.timestamp() * 1000) - 1)
        rows.extend(chunk)
        print(f"[data] {cursor.isoformat()} bars={len(chunk)}", file=sys.stderr)
        cursor = nxt
        time.sleep(0.15)
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    frame = pd.DataFrame(rows)
    for col in ("open", "high", "low", "close", "volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["time"] = pd.to_datetime(frame["time"].astype("int64"), unit="ms", utc=True).dt.tz_convert(TPE)
    frame = frame.dropna(subset=["open", "high", "low", "close"]).set_index("time").sort_index()
    out = frame[~frame.index.duplicated(keep="last")][["open", "high", "low", "close", "volume"]]
    out.to_pickle("/tmp/tqqq_bingx_1m.pkl")
    return out


def to_5m(df_1m: pd.DataFrame) -> pd.DataFrame:
    out = (
        df_1m.resample("5min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
    )
    # 報告時間用台北鐘點，不轉成美東。
    out.index = out.index.tz_localize(None)
    return out


def main() -> None:
    raw = fetch_1m(FETCH_START, WIN_END)
    if raw.empty:
        raise SystemExit("BingX 沒有回傳 K 線")
    print(
        f"1m {raw.index[0]} -> {raw.index[-1]} bars={len(raw)}",
        file=sys.stderr,
    )
    df = to_5m(raw)
    strategy = NQWBottomStrategy(stop_below_break_pct=STOP_PCT, tick_size=0.01, point_value=1.0)
    trades = run_backtest(df, strategy)
    start_naive = pd.Timestamp(WIN_START.replace(tzinfo=None))
    end_naive = pd.Timestamp(WIN_END.replace(tzinfo=None))
    selected = [t for t in trades if start_naive <= pd.Timestamp(t.signal.timestamp) < end_naive]
    eq = peak = max_dd = 0.0
    total_r = 0.0
    print(f"5m {df.index[0]} -> {df.index[-1]} bars={len(df)} stop_pct={STOP_PCT:.6%}")
    bar_rng = (df["high"] - df["low"]) / df["close"]
    print(f"median 5m range {bar_rng.median():.4%}  p90 {bar_rng.quantile(0.9):.4%}")
    for i, t in enumerate(selected, 1):
        risk = t.signal.entry - t.signal.stop_loss
        r = t.pnl_points / risk if risk else float("nan")
        pct = t.pnl_points / t.signal.entry * 100
        total_r += r
        eq += pct
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
        print(
            f"{i:02d} {pd.Timestamp(t.signal.timestamp):%m-%d %H:%M} -> {pd.Timestamp(t.exit_time):%m-%d %H:%M} "
            f"{t.signal.entry:.4f}->{t.exit_price:.4f} {pct:+.3f}% R{r:+.2f} {t.exit_reason} "
            f"stop {t.signal.stop_loss:.4f}"
        )
    n = len(selected)
    wins = sum(1 for t in selected if t.pnl_points > 0)
    total_pct = sum(t.pnl_points / t.signal.entry * 100 for t in selected)
    worst = min((t.pnl_points / t.signal.entry * 100 for t in selected), default=0)
    print(
        f"n={n} wins={wins} wr={wins / n if n else 0:.4f} sum%={total_pct:.3f} "
        f"avg%={total_pct / n if n else 0:.3f} R={total_r:.3f} avgR={total_r / n if n else 0:.3f} "
        f"maxloss%={worst:.3f} dd%={max_dd:.3f}"
    )

    out = Path("docs/nq-w-bottom/tqqq-0903-1202.html")
    html = build_report_html(
        df,
        selected,
        title="TQQQ永續 破三小時低 5/20站上MA60 — 2026-09-03～12-02 台北",
        symbol=SYMBOL,
        img_dir=out.parent / "img",
        embed_images=True,
    )
    html = html.replace("破底-20點", f"破底下 {STOP_PCT * 100:.3f}%")
    html = html.replace(" pts", " 價格")
    html = html.replace("NQ×1", "價格差")
    import re

    subtitle = (
        f"{SYMBOL} · 一分 K 合成五分 K · 破近三小時低後一小時內 MA5&gt;MA20&gt;MA60 且站上 MA60 · "
        f"停損破底下 {STOP_PCT * 100:.3f}%（20/27000×3）· 停利 2R · 2026-09-03～12-02 台北"
    )
    html = re.sub(r"(<h1>.*?</h1>\s*<p>).*?(</p>)", rf"\1{subtitle}\2", html, count=1, flags=re.S)
    html = re.sub(
        r"總計 [^\n<]+",
        f"總計 {total_pct:+.2f}% · {total_r:+.2f}R · 最大回撤 {max_dd:.2f}%",
        html,
        count=1,
    )
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} trades={len(selected)} 5m={len(df)} stop_pct={STOP_PCT:.6f}")


if __name__ == "__main__":
    main()
