#!/usr/bin/env python3
"""回測既有破底站上 MA200，不下單。

只呼叫 examples/nq_ma200_stand.py 的偵測與模擬，不改規則。
預設區間：2026-11-03 00:00 → 2026-12-03 00:00（台北，含 12/2 整天）。
Yahoo 1 分 K 約只留 30 天，抓不到的日子會在輸出註明。

用法:
  python3 examples/nq_ma200_stand_window.py
  python3 examples/nq_ma200_stand_window.py --html docs/nq-ma200-stand/2026-11/index.html
"""

from __future__ import annotations

import argparse
import sys
from datetime import timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from nq_ma200_stand import (  # noqa: E402
    detect_signals,
    load_15m_history,
    load_yahoo_intraday,
    simulate,
    summarize_trades,
    to_et,
    write_html_report,
)

TPE = ZoneInfo("Asia/Taipei")


def _parse_tpe(text: str) -> pd.Timestamp:
    ts = pd.Timestamp(text)
    if ts.tzinfo is None:
        ts = ts.tz_localize(TPE)
    else:
        ts = ts.tz_convert(TPE)
    return ts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="NQ MA200 stand window backtest (no orders)")
    p.add_argument("--start", default="2026-11-03 00:00", help="台北時間，含")
    p.add_argument("--end", default="2026-12-03 00:00", help="台北時間，不含")
    p.add_argument("--html", default="docs/nq-ma200-stand/2026-11/index.html")
    args = p.parse_args(argv)

    start_tpe = _parse_tpe(args.start)
    end_tpe = _parse_tpe(args.end)
    load_start = (start_tpe - pd.Timedelta(days=10)).tz_convert(timezone.utc).to_pydatetime()
    load_end = (end_tpe + pd.Timedelta(hours=6)).tz_convert(timezone.utc).to_pydatetime()
    if load_start.tzinfo is None:
        load_start = load_start.replace(tzinfo=timezone.utc)
    if load_end.tzinfo is None:
        load_end = load_end.replace(tzinfo=timezone.utc)

    # 2 天一段：Yahoo 整段起點超過約 30 天會整段失敗，切短才能接到視窗內最早的 1 分 K。
    df = to_et(load_yahoo_intraday("NQ=F", "1m", load_start, load_end, chunk_days=2))
    df15 = load_15m_history("NQ=F", "60d")
    if df.empty:
        print("no 1m data", file=sys.stderr)
        return 1
    df = df[df.index < end_tpe]
    if df.empty:
        print("no bars before window end", file=sys.stderr)
        return 1

    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel, df_15m=df15)
    trades = simulate(df, sigs, df_15m=df15, funnel=funnel)
    kept = [t for t in trades if start_tpe <= df.index[t.entry_idx].tz_convert(TPE) < end_tpe]
    stats = summarize_trades(kept)
    pnls = np.array([t.pnl_points for t in kept], dtype=float)
    eq = np.concatenate([[0.0], np.cumsum(pnls)]) if len(pnls) else np.array([0.0])
    dd = np.maximum.accumulate(eq) - eq
    rs = []
    for t in kept:
        risk = t.entry_price - t.signal.stop_price
        rs.append(t.pnl_points / risk if risk > 1e-9 else np.nan)
    rs = np.array(rs, dtype=float)

    print(
        f"requested {start_tpe} → {end_tpe} Taipei\n"
        f"actual 1m {df.index[0].tz_convert(TPE)} → {df.index[-1].tz_convert(TPE)}\n"
        f"trades={stats['count']} WR={stats['win_rate']:.1f}% "
        f"pts={stats['total_points']:+.1f} R={np.nansum(rs):+.2f} "
        f"avgPts={stats['avg']:+.2f} maxLoss={pnls.min() if len(pnls) else 0:+.1f} "
        f"maxDD={dd.max() if len(dd) else 0:.1f}"
    )
    for i, t in enumerate(kept, 1):
        et = df.index[t.entry_idx].tz_convert(TPE)
        xt = df.index[t.exit_idx].tz_convert(TPE)
        kind = "再進" if t.signal.entry_kind == "reentry" else "多"
        print(
            f"{i:02d} {et.strftime('%m-%d %H:%M')}→{xt.strftime('%m-%d %H:%M')} {kind} "
            f"{t.entry_price:.2f}→{t.exit_price:.2f} {t.exit_reason} {t.pnl_points:+.1f}"
        )
    if args.html:
        actual = (
            f"{df.index[0].tz_convert(TPE).strftime('%Y-%m-%d %H:%M')} → "
            f"{df.index[-1].tz_convert(TPE).strftime('%m-%d %H:%M')} 台北（Yahoo 1m 實際可得）"
        )
        path = write_html_report(args.html, df, kept, "NQ=F", actual, funnel=funnel, df_15m=df15)
        print(f"html={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
