#!/usr/bin/env python3
"""用 BingX TQQQ 永續的 1 分 K，回測既有高檔 M 頭做空。不下單。

NQ 點數門檻除以 27000 變成價格百分比，再乘上 TQQQ 當下的參考價。
主結果 leverage_scale=1，不因 3 倍槓桿再乘 3。5 分 K 與 1 小時 K 由 1 分 K 重採樣。

用法:
  python3 examples/backtest_tqqq_mhead_window.py --start 2026-09-03 --end 2026-12-02
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nq_m_head as eng

TPE = ZoneInfo("Asia/Taipei")
REPO = Path(__file__).resolve().parents[1]
API = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
SYMBOL = "NCSKTQQQ2USD-USDT"
NQ_POINT_BASE = 27000.0
TICK = 0.01
CACHE = Path("/tmp/tqqq_bingx_1m.pkl")


def _tpe(ts: pd.Timestamp) -> pd.Timestamp:
    if ts.tzinfo is None:
        return ts.tz_localize("UTC").tz_convert(TPE)
    return ts.tz_convert(TPE)


def _in_window(ts: pd.Timestamp, start: pd.Timestamp, end_excl: pd.Timestamp) -> bool:
    t = _tpe(ts)
    return start <= t < end_excl


def _max_dd(values: list[float]) -> float:
    eq = 0.0
    peak = 0.0
    dd = 0.0
    for v in values:
        eq += v
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return dd


def _fetch_chunk(start: datetime, end: datetime) -> list[dict]:
    qs = urllib.parse.urlencode(
        {
            "symbol": SYMBOL,
            "interval": "1m",
            "startTime": int(start.timestamp() * 1000),
            "endTime": int(end.timestamp() * 1000),
            "limit": 1440,
        }
    )
    url = f"{API}?{qs}"
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as resp:
                payload = json.loads(resp.read().decode())
            if payload.get("code") not in (0, "0", None):
                raise RuntimeError(f"bingx code={payload.get('code')} msg={payload.get('msg')}")
            return list(payload.get("data") or [])
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"bingx fetch failed {start} → {end}: {last_err}")


def fetch_1m(start: datetime, end: datetime) -> pd.DataFrame:
    rows: list[dict] = []
    cur = start
    step = timedelta(minutes=1440)
    while cur < end:
        nxt = min(cur + step, end)
        part = _fetch_chunk(cur, nxt)
        rows.extend(part)
        print(f"[bingx] {cur.astimezone(TPE):%Y-%m-%d %H:%M} bars={len(part)}", file=sys.stderr)
        cur = nxt
        time.sleep(0.12)
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    frame = pd.DataFrame(rows)
    frame["time"] = pd.to_datetime(frame["time"].astype("int64"), unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame.set_index("time").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame[["open", "high", "low", "close", "volume"]]


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = (
        df.resample(rule, label="left", closed="left")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .dropna(subset=["open", "close"])
    )
    return out


def _stats(trades: list) -> dict:
    if not trades:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "total_return_pct": 0.0,
            "total_r": 0.0,
            "avg_return_pct": 0.0,
            "avg_r": 0.0,
            "max_loss_pct": 0.0,
            "max_loss_price": 0.0,
            "max_dd_pct": 0.0,
            "max_dd_r": 0.0,
        }
    rets = [t.pnl_points / t.signal.entry for t in trades]
    rs = [t.pnl_points / t.signal.risk for t in trades]
    wins = sum(1 for r in rets if r > 0)
    return {
        "trades": len(trades),
        "wins": wins,
        "losses": len(trades) - wins,
        "win_rate": wins / len(trades),
        "total_return_pct": sum(rets) * 100.0,
        "total_r": sum(rs),
        "avg_return_pct": sum(rets) / len(rets) * 100.0,
        "avg_r": sum(rs) / len(rs),
        "max_loss_pct": min(rets) * 100.0,
        "max_loss_price": min(t.pnl_points for t in trades),
        "max_dd_pct": _max_dd(rets) * 100.0,
        "max_dd_r": _max_dd(rs),
    }


def _trade_row(i: int, t) -> dict:
    sig = t.signal
    ret = t.pnl_points / sig.entry
    return {
        "n": i,
        "direction": "short",
        "entry_tpe": _tpe(sig.timestamp).strftime("%Y-%m-%d %H:%M"),
        "exit_tpe": _tpe(t.exit_time).strftime("%Y-%m-%d %H:%M"),
        "entry": sig.entry,
        "exit": t.exit_price,
        "stop": sig.stop_loss,
        "target": sig.target,
        "risk": sig.risk,
        "pnl_price": t.pnl_points,
        "pnl_pct": ret * 100.0,
        "r": t.pnl_points / sig.risk,
        "exit_reason": t.exit_reason,
    }


def _span(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"bars": 0, "first_tpe": None, "last_tpe": None}
    return {
        "bars": int(len(df)),
        "first_tpe": _tpe(df.index[0]).strftime("%Y-%m-%d %H:%M"),
        "last_tpe": _tpe(df.index[-1]).strftime("%Y-%m-%d %H:%M"),
    }


def load_1m(start: datetime, end: datetime, refresh: bool) -> pd.DataFrame:
    if CACHE.exists() and not refresh:
        df = pd.read_pickle(CACHE)
        print(f"[cache] {CACHE} bars={len(df)}", file=sys.stderr)
        return df
    df = fetch_1m(start, end)
    df.to_pickle(CACHE)
    return df


def run_scale(frames: dict[str, pd.DataFrame], scale: float, start_tpe, end_excl):
    extra = {"nq_point_base": NQ_POINT_BASE, "leverage_scale": scale, "tick": TICK}
    out = {}
    kept_map = {}
    for tf, frame in frames.items():
        _, trades, funnel = eng.run_tf_backtest(frame, tf, extra)
        kept = [t for t in trades if _in_window(t.signal.timestamp, start_tpe, end_excl)]
        out[tf] = {
            "funnel_full_series": funnel,
            "trades_full": len(trades),
            "stats": _stats(kept),
            "trades": [_trade_row(i, t) for i, t in enumerate(kept, 1)],
        }
        kept_map[tf] = kept
        st = out[tf]["stats"]
        print(
            f"scale={scale:g} {tf} trades={st['trades']} WR={st['win_rate']*100:.1f}% "
            f"ret={st['total_return_pct']:+.2f}% R={st['total_r']:+.2f} "
            f"maxloss={st['max_loss_pct']:+.2f}% dd={st['max_dd_pct']:+.2f}%",
            file=sys.stderr,
        )
    return out, kept_map


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="BingX TQQQ 永續 M 頭回測（不下單）")
    p.add_argument("--start", default="2026-09-03")
    p.add_argument("--end", default="2026-12-02")
    p.add_argument("--html", default="")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args(argv)
    if not args.html:
        tag = args.start.replace("-", "")
        args.html = str(REPO / "docs" / f"tqqq-mhead-{tag}" / "index.html")

    start_tpe = pd.Timestamp(args.start, tz=TPE)
    end_excl = pd.Timestamp(args.end, tz=TPE) + pd.Timedelta(days=1)
    fetch_start = (start_tpe - pd.Timedelta(days=20)).to_pydatetime()
    fetch_end = datetime.now(timezone.utc)
    raw = load_1m(fetch_start, fetch_end, args.refresh)
    if raw.empty:
        print("no bingx data", file=sys.stderr)
        return 1
    et = eng.to_et(raw)
    df5 = resample_ohlc(et, "5min")
    df1h = resample_ohlc(et, "1h")
    df = eng.overlay_m5_ma60(et, df5)
    df = eng.overlay_htf_ma60(df, df1h, col="ma60_1h")
    df5 = eng.overlay_htf_ma60(df5, df1h, col="ma60_1h")
    frames = {"1m": df, "5m": df5, "1h": df1h}

    primary, kept = run_scale(frames, 1.0, start_tpe, end_excl)
    alt, _ = run_scale(frames, 3.0, start_tpe, end_excl)

    gaps = et.index.to_series().diff().dropna()
    max_gap = gaps.max()
    report = {
        "symbol": SYMBOL,
        "source": API,
        "nq_point_base": NQ_POINT_BASE,
        "leverage_scale_primary": 1.0,
        "leverage_note": (
            "主結果不乘 3。點數門檻 / 27000 是價格百分比，直接用在 TQQQ 報價上。"
            "乘 3 只放在 sensitivity_x3，不是主結果。"
        ),
        "tick": TICK,
        "fill": "signal bar close; stop/target/trail use high/low; no fees",
        "window_tpe": f"{args.start} 00:00 → {args.end} 24:00 Asia/Taipei（進場）",
        "coverage": {tf: _span(frame) for tf, frame in frames.items()},
        "max_1m_gap": str(max_gap),
        "pct_thresholds": {
            "min_break_8pt": 8 / NQ_POINT_BASE,
            "ribbon_28pt": 28 / NQ_POINT_BASE,
            "h2_extension_30pt": 30 / NQ_POINT_BASE,
            "stop_1m_8pt": 8 / NQ_POINT_BASE,
            "stop_5m_36pt": 36 / NQ_POINT_BASE,
            "stop_1h_50pt": 50 / NQ_POINT_BASE,
            "min_risk_50pt": 50 / NQ_POINT_BASE,
            "max_risk_220pt": 220 / NQ_POINT_BASE,
            "ma200_cushion_25pt": 25 / NQ_POINT_BASE,
            "max_above_ma200_150pt": 150 / NQ_POINT_BASE,
            "untested_htf_200pt": 200 / NQ_POINT_BASE,
            "right_peak_slack_0.25pt": 0.25 / NQ_POINT_BASE,
        },
        "timeframes": primary,
        "sensitivity_x3": {tf: alt[tf]["stats"] for tf in alt},
    }

    note = (
        f"BingX {SYMBOL} 永續。進場窗 {args.start} 至 {args.end}（台北）。"
        f"1m 實際 {_span(df)['first_tpe']} → {_span(df)['last_tpe']}。"
        "5m／1h 由這份 1 分 K 重採樣。點數門檻除以 27000 後乘當下價格，不乘 3。"
        "圖上時間軸是美東，數字是報價價差。卡片上的美元沿用 NQ 每點 20 美元，不適用這檔。"
        "這是回測，沒有下單。"
    )
    out = Path(args.html)
    eng.write_html_report(
        out,
        df,
        kept["1m"],
        SYMBOL,
        f"{args.start} → {args.end} 台北 TQQQ",
        note=note,
        m5_df=df5,
        m5_trades=kept["5m"],
        h1_df=df1h,
        h1_trades=kept["1h"],
    )
    eng.write_html_report(
        out.with_name("view.html"),
        df,
        kept["1m"],
        SYMBOL,
        f"{args.start} → {args.end} 台北 TQQQ",
        embed_images=True,
        note=note + " 圖已內嵌。",
        m5_df=df5,
        m5_trades=kept["5m"],
        h1_df=df1h,
        h1_trades=kept["1h"],
    )
    summary = out.with_name("summary.json")
    summary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"html={out}")
    print(f"summary={summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
