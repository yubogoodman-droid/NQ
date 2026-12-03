#!/usr/bin/env python3
"""NQ 1m 破底翻：指定台北時間窗口回測。只讀 Yahoo、只出報告，不下單。"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nq_ma_reclaim import (  # noqa: E402
    REPO_ROOT,
    detect_signals,
    load_yahoo_intraday,
    simulate,
    to_et,
    write_html_report,
    write_view_html,
)

TPE = ZoneInfo("Asia/Taipei")
ET = ZoneInfo("America/New_York")
OUT = REPO_ROOT / "docs" / "nq-ma-reclaim" / "202611.html"


def main() -> int:
    start_tpe = datetime(2026, 11, 3, 0, 0, tzinfo=TPE)
    end_tpe = datetime(2026, 12, 3, 0, 0, tzinfo=TPE)
    # Yahoo 1m 只留約 30 天。從 11/3 01:00 UTC 起才抓得到；再早整段會被拒。
    load_start = datetime(2026, 11, 3, 1, 0, tzinfo=timezone.utc)
    load_end = end_tpe.astimezone(timezone.utc) + timedelta(hours=6)
    df = to_et(load_yahoo_intraday("NQ=F", "1m", load_start, load_end, chunk_days=3))
    if df.empty:
        print("no data", file=sys.stderr)
        return 1

    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel)
    trades = simulate(df, sigs)
    kept = []
    for t in trades:
        ts = df.index[t.entry_idx].tz_convert(TPE)
        if start_tpe <= ts < end_tpe:
            kept.append(t)

    rows = []
    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    eq_r = 0.0
    peak_r = 0.0
    max_dd_r = 0.0
    for i, t in enumerate(kept, 1):
        risk = float(t.entry_price - t.stop_price)
        r_mult = float(t.pnl_points) / risk if risk else 0.0
        eq += float(t.pnl_points)
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
        eq_r += r_mult
        peak_r = max(peak_r, eq_r)
        max_dd_r = max(max_dd_r, peak_r - eq_r)
        ent = df.index[t.entry_idx]
        ext = df.index[t.exit_idx]
        rows.append(
            {
                "n": i,
                "side": "多",
                "quality": t.quality,
                "entry_tpe": ent.tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
                "exit_tpe": ext.tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
                "entry_et": ent.strftime("%Y-%m-%d %H:%M"),
                "exit_et": ext.strftime("%Y-%m-%d %H:%M"),
                "entry": round(float(t.entry_price), 2),
                "exit": round(float(t.exit_price), 2),
                "stop": round(float(t.stop_price), 2),
                "target": round(float(t.target_price), 2),
                "risk": round(risk, 2),
                "pnl": round(float(t.pnl_points), 2),
                "r": round(r_mult, 3),
                "reason": t.exit_reason,
            }
        )

    n = len(rows)
    wins = sum(1 for r in rows if r["pnl"] > 0)
    total = sum(r["pnl"] for r in rows)
    total_r = sum(r["r"] for r in rows)
    worst = min((r["pnl"] for r in rows), default=0.0)
    summary = {
        "symbol": "NQ=F",
        "requested": "2026-11-03 00:00 → 2026-12-02 24:00 Asia/Taipei",
        "bars": len(df),
        "data_start_et": str(df.index[0]),
        "data_end_et": str(df.index[-1]),
        "data_start_tpe": df.index[0].tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
        "data_end_tpe": df.index[-1].tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
        "n": n,
        "wins": wins,
        "win_rate": round(100.0 * wins / n, 1) if n else 0.0,
        "total_points": round(total, 2),
        "total_r": round(total_r, 3),
        "avg_points": round(total / n, 2) if n else 0.0,
        "avg_r": round(total_r / n, 3) if n else 0.0,
        "max_loss": round(worst, 2),
        "max_dd_points": round(max_dd, 2),
        "max_dd_r": round(max_dd_r, 3),
        "funnel": funnel,
        "trades": rows,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    note = (
        f"只回測、不下單。進場落在台北 2026-11-03 00:00 至 2026-12-02 24:00。"
        f"Yahoo 1m 實際 {summary['data_start_tpe']} → {summary['data_end_tpe']}（台北）。"
        f"筆數 {n}，勝率 {summary['win_rate']:.1f}%，"
        f"總點數 {summary['total_points']:+.1f}，總 R {summary['total_r']:+.2f}，"
        f"平均 {summary['avg_points']:+.1f} 點 / {summary['avg_r']:+.2f}R，"
        f"最大單筆虧損 {summary['max_loss']:+.1f}，"
        f"最大回撤 {summary['max_dd_points']:.1f} 點 / {summary['max_dd_r']:.2f}R。"
        "圖上綠三角是進場、叉是出場，時間軸是美東。"
    )
    write_html_report(
        OUT,
        df,
        kept,
        "NQ=F",
        "2026-11-03 → 2026-12-02 台北",
        funnel=funnel,
        note=note,
        prefix="n",
    )
    write_view_html(OUT, dest_name="202611-view.html")
    print(f"html={OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
