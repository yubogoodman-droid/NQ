#!/usr/bin/env python3
"""回測既有高檔 M 頭做空，只統計進場落在指定台北時間窗的交易。不下單。

用法:
  python3 examples/backtest_nq_mhead_window.py
  python3 examples/backtest_nq_mhead_window.py --start 2026-11-03 --end 2026-12-02
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nq_m_head as eng

TPE = ZoneInfo("Asia/Taipei")
REPO = Path(__file__).resolve().parents[1]


def _tpe(ts: pd.Timestamp) -> pd.Timestamp:
    if ts.tzinfo is None:
        return ts.tz_localize("UTC").tz_convert(TPE)
    return ts.tz_convert(TPE)


def _in_window(ts: pd.Timestamp, start: pd.Timestamp, end_excl: pd.Timestamp) -> bool:
    t = _tpe(ts)
    return start <= t < end_excl


def _max_dd(pnls: list[float]) -> float:
    eq = 0.0
    peak = 0.0
    dd = 0.0
    for p in pnls:
        eq += p
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return dd


def _stats(trades: list) -> dict:
    if not trades:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "total_points": 0.0,
            "total_r": 0.0,
            "avg_points": 0.0,
            "avg_r": 0.0,
            "max_loss_points": 0.0,
            "max_dd_points": 0.0,
            "max_dd_r": 0.0,
        }
    pnls = [t.pnl_points for t in trades]
    rs = [t.pnl_points / t.signal.risk for t in trades]
    wins = sum(1 for p in pnls if p > 0)
    return {
        "trades": len(trades),
        "wins": wins,
        "losses": len(trades) - wins,
        "win_rate": wins / len(trades),
        "total_points": sum(pnls),
        "total_r": sum(rs),
        "avg_points": sum(pnls) / len(pnls),
        "avg_r": sum(rs) / len(rs),
        "max_loss_points": min(pnls),
        "max_dd_points": _max_dd(pnls),
        "max_dd_r": _max_dd(rs),
    }


def _trade_row(i: int, t) -> dict:
    sig = t.signal
    return {
        "n": i,
        "direction": "short",
        "entry_tpe": _tpe(sig.timestamp).strftime("%Y-%m-%d %H:%M"),
        "exit_tpe": _tpe(t.exit_time).strftime("%Y-%m-%d %H:%M"),
        "entry_et": sig.timestamp.tz_convert(eng.ET).strftime("%Y-%m-%d %H:%M"),
        "exit_et": t.exit_time.tz_convert(eng.ET).strftime("%Y-%m-%d %H:%M"),
        "entry": sig.entry,
        "exit": t.exit_price,
        "stop": sig.stop_loss,
        "target": sig.target,
        "risk": sig.risk,
        "pnl_points": t.pnl_points,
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


def load_range(symbol: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame:
    df = eng.load_yahoo_intraday(symbol, interval, start, end, chunk_days=7)
    return eng.to_et(df) if not df.empty else df


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="既有 M 頭策略的日曆窗回測（不下單）")
    p.add_argument("--symbol", default="NQ=F")
    p.add_argument("--start", default="2026-11-03", help="進場窗起日，台北，含當日")
    p.add_argument("--end", default="2026-12-02", help="進場窗迄日，台北，含當日")
    p.add_argument("--html", default="", help="報告 index.html；預設依起始日放到 docs/")
    args = p.parse_args(argv)
    if not args.html:
        tag = args.start.replace("-", "")
        args.html = str(REPO / "docs" / f"nq-m-head-{tag}" / "index.html")

    start_tpe = pd.Timestamp(args.start, tz=TPE)
    end_excl = pd.Timestamp(args.end, tz=TPE) + pd.Timedelta(days=1)
    now = datetime.now(timezone.utc)

    # 均線與 M 頭需要窗前暖機。Yahoo 1m 約 30 天、5m 約 60 天，更早的切片會是空的。
    def _fetch_start(days_before: int) -> datetime:
        return (start_tpe - pd.Timedelta(days=days_before)).tz_convert(timezone.utc).to_pydatetime()

    start_1m = _fetch_start(3)
    start_5m = _fetch_start(12)
    start_1h = _fetch_start(40)

    print("[load] 1m", file=sys.stderr)
    df = load_range(args.symbol, "1m", start_1m, now)
    print("[load] 5m", file=sys.stderr)
    df5 = load_range(args.symbol, "5m", start_5m, now)
    print("[load] 1h", file=sys.stderr)
    df1h = load_range(args.symbol, "1h", start_1h, now)

    if not df.empty and not df5.empty:
        df = eng.overlay_m5_ma60(df, df5)
    if not df1h.empty:
        if not df.empty:
            df = eng.overlay_htf_ma60(df, df1h, col="ma60_1h")
        if not df5.empty:
            df5 = eng.overlay_htf_ma60(df5, df1h, col="ma60_1h")

    frames = {"1m": df, "5m": df5, "1h": df1h}
    report: dict = {
        "symbol": args.symbol,
        "fill": "yahoo NQ=F auto_adjust close; stop/target/trail use bar high/low; no fees",
        "window_tpe": f"{args.start} 00:00 → {args.end} 24:00 Asia/Taipei（進場）",
        "coverage": {tf: _span(frame) for tf, frame in frames.items()},
        "timeframes": {},
    }

    html_trades = {}
    for tf, frame in frames.items():
        if frame.empty:
            report["timeframes"][tf] = {"error": "no data", "stats": _stats([]), "trades": []}
            html_trades[tf] = []
            continue
        _, trades, funnel = eng.run_tf_backtest(frame, tf)
        kept = [t for t in trades if _in_window(t.signal.timestamp, start_tpe, end_excl)]
        report["timeframes"][tf] = {
            "funnel_full_series": funnel,
            "signals_full": None,
            "trades_full": len(trades),
            "stats": _stats(kept),
            "trades": [_trade_row(i, t) for i, t in enumerate(kept, 1)],
        }
        html_trades[tf] = kept
        st = report["timeframes"][tf]["stats"]
        print(
            f"{tf} window trades={st['trades']} WR={st['win_rate']*100:.1f}% "
            f"pts={st['total_points']:+.1f} R={st['total_r']:+.2f} "
            f"maxloss={st['max_loss_points']:+.1f} dd={st['max_dd_points']:+.1f}",
            file=sys.stderr,
        )

    def _cov(label: str, frame: pd.DataFrame) -> str:
        if frame.empty:
            return f"{label} 沒有資料。"
        a = _tpe(frame.index[0]).strftime("%Y-%m-%d %H:%M")
        b = _tpe(frame.index[-1]).strftime("%Y-%m-%d %H:%M")
        return f"{label} 實際 {a} → {b}（台北）。"

    out = Path(args.html)
    note = (
        f"只統計進場落在 {args.start} 00:00 至 {args.end} 24:00（台北）的交易。"
        f"{_cov('1m', df)}{_cov('5m', df5)}{_cov('1h', df1h)}"
        "圖上時間軸是美東。NQ 期貨，不是台股，沒有套 09:00–13:30。"
        "Yahoo NQ=F、auto_adjust、未扣手續費。這是回測，沒有下單。"
    )
    period = f"{args.start} → {args.end} 台北進場窗"
    eng.write_html_report(
        out,
        df if not df.empty else df5,
        html_trades.get("1m", []),
        args.symbol,
        period,
        funnel=None,
        note=note,
        m5_df=df5 if not df5.empty else None,
        m5_trades=html_trades.get("5m", []) if not df5.empty else None,
        h1_df=df1h if not df1h.empty else None,
        h1_trades=html_trades.get("1h", []) if not df1h.empty else None,
    )
    view = out.with_name("view.html")
    eng.write_html_report(
        view,
        df if not df.empty else df5,
        html_trades.get("1m", []),
        args.symbol,
        period,
        embed_images=True,
        note=note + " 圖已內嵌。",
        m5_df=df5 if not df5.empty else None,
        m5_trades=html_trades.get("5m", []) if not df5.empty else None,
        h1_df=df1h if not df1h.empty else None,
        h1_trades=html_trades.get("1h", []) if not df1h.empty else None,
    )
    summary_path = out.with_name("summary.json")
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"html={out}")
    print(f"view={view}")
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
