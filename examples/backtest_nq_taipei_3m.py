#!/usr/bin/env python3
"""NQ 1m 破底翻：台北 2026-09-03 → 2026-12-02。只回測，不下單。

Yahoo 1m 只留約 30 天。9/3–10/20 用同一套規則跑連續 NQ 1 分歷史；
11/3 09:00–12/2 沿用已用 Yahoo 跑過的那 24 筆（那段 K 線現在已滾出 30 天窗口）。
10/21 08:00 → 11/3 09:00 台北沒有 1 分 K，這段不計入。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nq_ma_reclaim import (  # noqa: E402
    REPO_ROOT,
    _render_trade_cards,
    detect_signals,
    simulate,
    to_et,
    write_view_html,
)

TPE = ZoneInfo("Asia/Taipei")
PARQUET = Path("/tmp/NQ.parquet")
OUT = REPO_ROOT / "docs" / "nq-ma-reclaim" / "202609.html"
NOV_HTML = REPO_ROOT / "docs" / "nq-ma-reclaim" / "202611.html"

# 2026-11-03 09:00 台北起、Yahoo 當時還抓得到的那次回測。損益 0 是拉回成本。
NOV_TRADES = [
    {"n": 1, "entry_tpe": "2026-11-04 21:09", "exit_tpe": "2026-11-04 22:11", "entry": 28376.00, "exit": 28392.25, "pnl": 16.25, "r": 0.126, "reason": "ma20", "q": "A", "img": "n01_1104_0809_qa.png"},
    {"n": 2, "entry_tpe": "2026-11-05 04:20", "exit_tpe": "2026-11-05 04:55", "entry": 28633.25, "exit": 28558.25, "pnl": -75.00, "r": -1.000, "reason": "stop", "q": "A", "img": "n02_1104_1520_qa.png"},
    {"n": 3, "entry_tpe": "2026-11-05 05:02", "exit_tpe": "2026-11-05 07:06", "entry": 28600.75, "exit": 28595.75, "pnl": -5.00, "r": -0.053, "reason": "ma20", "q": "A", "img": "n03_1104_1602_qa.png"},
    {"n": 4, "entry_tpe": "2026-11-05 08:18", "exit_tpe": "2026-11-05 08:55", "entry": 28541.75, "exit": 28480.00, "pnl": -61.75, "r": -1.000, "reason": "stop", "q": "B", "img": "n04_1104_1918_qb.png"},
    {"n": 5, "entry_tpe": "2026-11-05 12:33", "exit_tpe": "2026-11-05 12:55", "entry": 28280.75, "exit": 28280.75, "pnl": 0.00, "r": 0.000, "reason": "stop", "q": "A", "img": "n05_1104_2333_qa.png"},
    {"n": 6, "entry_tpe": "2026-11-05 21:03", "exit_tpe": "2026-11-05 21:50", "entry": 28335.00, "exit": 28335.00, "pnl": 0.00, "r": 0.000, "reason": "stop", "q": "B", "img": "n06_1105_0803_qb.png"},
    {"n": 7, "entry_tpe": "2026-11-10 21:28", "exit_tpe": "2026-11-10 21:30", "entry": 27929.75, "exit": 27929.75, "pnl": 0.00, "r": 0.000, "reason": "stop", "q": "A", "img": "n07_1110_0828_qa.png"},
    {"n": 8, "entry_tpe": "2026-11-16 13:22", "exit_tpe": "2026-11-16 13:40", "entry": 27837.50, "exit": 27753.00, "pnl": -84.50, "r": -1.000, "reason": "stop", "q": "A", "img": "n08_1116_0022_qa.png"},
    {"n": 9, "entry_tpe": "2026-11-17 02:49", "exit_tpe": "2026-11-17 03:49", "entry": 27378.25, "exit": 27283.00, "pnl": -95.25, "r": -0.784, "reason": "ma20", "q": "A", "img": "n09_1116_1349_qa.png"},
    {"n": 10, "entry_tpe": "2026-11-17 07:50", "exit_tpe": "2026-11-17 08:54", "entry": 27313.25, "exit": 27283.50, "pnl": -29.75, "r": -0.253, "reason": "ma20", "q": "A", "img": "n10_1116_1850_qa.png"},
    {"n": 11, "entry_tpe": "2026-11-19 21:56", "exit_tpe": "2026-11-19 22:30", "entry": 27701.25, "exit": 27681.00, "pnl": -20.25, "r": -0.271, "reason": "preopen_flat", "q": "B", "img": "n11_1119_0856_qb.png"},
    {"n": 12, "entry_tpe": "2026-11-20 03:22", "exit_tpe": "2026-11-20 04:00", "entry": 26796.00, "exit": 26669.00, "pnl": -127.00, "r": -1.000, "reason": "stop", "q": "A", "img": "n12_1119_1422_qa.png"},
    {"n": 13, "entry_tpe": "2026-11-20 05:53", "exit_tpe": "2026-11-20 07:05", "entry": 26486.50, "exit": 26519.25, "pnl": 32.75, "r": 0.500, "reason": "stop", "q": "A", "img": "n13_1119_1653_qa.png"},
    {"n": 14, "entry_tpe": "2026-11-20 20:53", "exit_tpe": "2026-11-20 21:35", "entry": 26148.50, "exit": 26061.75, "pnl": -86.75, "r": -1.000, "reason": "stop", "q": "A", "img": "n14_1120_0753_qa.png"},
    {"n": 15, "entry_tpe": "2026-11-20 21:47", "exit_tpe": "2026-11-20 21:49", "entry": 26097.25, "exit": 26097.25, "pnl": 0.00, "r": 0.000, "reason": "stop", "q": "A", "img": "n15_1120_0847_qa.png"},
    {"n": 16, "entry_tpe": "2026-11-21 01:34", "exit_tpe": "2026-11-21 02:40", "entry": 25614.75, "exit": 25584.25, "pnl": -30.50, "r": -0.303, "reason": "ma20", "q": "A", "img": "n16_1120_1234_qa.png"},
    {"n": 17, "entry_tpe": "2026-11-21 02:22", "exit_tpe": "2026-11-21 03:05", "entry": 25599.25, "exit": 25599.25, "pnl": 0.00, "r": 0.000, "reason": "stop", "q": "A", "img": "n17_1120_1322_qa.png"},
    {"n": 18, "entry_tpe": "2026-11-24 18:14", "exit_tpe": "2026-11-24 18:40", "entry": 26549.25, "exit": 26468.25, "pnl": -81.00, "r": -1.000, "reason": "stop", "q": "A", "img": "n18_1124_0514_qa.png"},
    {"n": 19, "entry_tpe": "2026-11-24 19:30", "exit_tpe": "2026-11-24 20:10", "entry": 26339.50, "exit": 26383.38, "pnl": 43.88, "r": 0.500, "reason": "stop", "q": "A", "img": "n19_1124_0630_qa.png"},
    {"n": 20, "entry_tpe": "2026-11-25 04:15", "exit_tpe": "2026-11-25 05:15", "entry": 26213.75, "exit": 26235.75, "pnl": 22.00, "r": 0.257, "reason": "ma20", "q": "A", "img": "n20_1124_1515_qa.png"},
    {"n": 21, "entry_tpe": "2026-11-25 11:10", "exit_tpe": "2026-11-25 11:13", "entry": 25985.25, "exit": 25985.25, "pnl": 0.00, "r": 0.000, "reason": "stop", "q": "A", "img": "n21_1124_2210_qa.png"},
    {"n": 22, "entry_tpe": "2026-11-25 18:00", "exit_tpe": "2026-11-25 19:10", "entry": 25671.50, "exit": 25618.50, "pnl": -53.00, "r": -0.561, "reason": "ma20", "q": "A", "img": "n22_1125_0500_qa.png"},
    {"n": 23, "entry_tpe": "2026-12-01 12:35", "exit_tpe": "2026-12-01 12:50", "entry": 27190.75, "exit": 27170.56, "pnl": -20.19, "r": -0.252, "reason": "ma60_stop", "q": "B", "img": "n23_1130_2335_qb.png"},
    {"n": 24, "entry_tpe": "2026-12-02 11:49", "exit_tpe": "2026-12-02 12:50", "entry": 27322.75, "exit": 27344.25, "pnl": 21.50, "r": 0.343, "reason": "ma20", "q": "B", "img": "n24_1201_2249_qb.png"},
]


def load_hist() -> pd.DataFrame:
    raw = pd.read_parquet(PARQUET)
    raw = raw[raw["symbol"] == "NQ"].set_index("ts").sort_index()
    raw = raw.loc["2026-08-15":"2026-10-21"]
    raw = raw.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    raw = raw[["Open", "High", "Low", "Close", "Volume"]]
    raw = raw[~raw.index.duplicated(keep="last")]
    return to_et(raw)


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    wins = sum(1 for r in rows if r["pnl"] > 0)
    flats = sum(1 for r in rows if r["pnl"] == 0)
    total = sum(r["pnl"] for r in rows)
    total_r = sum(r["r"] for r in rows)
    eq = peak = max_dd = 0.0
    eq_r = peak_r = max_dd_r = 0.0
    for r in rows:
        eq += r["pnl"]
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
        eq_r += r["r"]
        peak_r = max(peak_r, eq_r)
        max_dd_r = max(max_dd_r, peak_r - eq_r)
    worst = min((r["pnl"] for r in rows), default=0.0)
    return {
        "n": n,
        "wins": wins,
        "flats": flats,
        "losses": n - wins - flats,
        "win_rate": round(100.0 * wins / n, 1) if n else 0.0,
        "total_points": round(total, 2),
        "total_r": round(total_r, 3),
        "avg_points": round(total / n, 2) if n else 0.0,
        "avg_r": round(total_r / n, 3) if n else 0.0,
        "max_loss": round(worst, 2),
        "max_dd_points": round(max_dd, 2),
        "max_dd_r": round(max_dd_r, 3),
    }


def main() -> int:
    if not PARQUET.exists():
        print(f"missing {PARQUET}", file=sys.stderr)
        return 1
    start_tpe = datetime(2026, 9, 3, 0, 0, tzinfo=TPE)
    end_tpe = datetime(2026, 12, 3, 0, 0, tzinfo=TPE)
    df = load_hist()
    funnel: dict = {}
    sigs = detect_signals(df, funnel=funnel)
    trades = simulate(df, sigs)
    last = len(df) - 1
    kept = []
    truncated = 0
    for t in trades:
        ts = df.index[t.entry_idx].tz_convert(TPE)
        if not (start_tpe <= ts < end_tpe):
            continue
        if t.exit_idx == last and t.exit_reason in ("hardcap", "timeout"):
            truncated += 1
            continue
        kept.append(t)

    early = []
    for i, t in enumerate(kept, 1):
        risk = float(t.entry_price - t.stop_price)
        ent = df.index[t.entry_idx]
        ext = df.index[t.exit_idx]
        early.append(
            {
                "entry_tpe": ent.tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
                "exit_tpe": ext.tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
                "entry_et": ent.strftime("%Y-%m-%d %H:%M"),
                "exit_et": ext.strftime("%Y-%m-%d %H:%M"),
                "entry": round(float(t.entry_price), 2),
                "exit": round(float(t.exit_price), 2),
                "pnl": round(float(t.pnl_points), 2),
                "r": round(float(t.pnl_points) / risk, 3) if risk else 0.0,
                "reason": t.exit_reason,
                "q": t.quality,
                "segment": "9/3–10/20",
            }
        )

    nov = []
    for row in NOV_TRADES:
        item = dict(row)
        item["segment"] = "11/3–12/2"
        nov.append(item)

    combined = early + nov
    for i, row in enumerate(combined, 1):
        row["n"] = i
    summary = stats(combined)
    early_stats = stats(early)
    nov_stats = stats(nov)
    payload = {
        "requested": "2026-09-03 00:00 → 2026-12-02 24:00 Asia/Taipei",
        "hist_start_tpe": df.index[0].tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
        "hist_end_tpe": df.index[-1].tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
        "hist_bars": len(df),
        "gap": "台北 2026-10-21 08:00 → 2026-11-03 09:00 沒有 1 分 K",
        "truncated_at_data_end": truncated,
        "funnel_early": funnel,
        "early": early_stats,
        "november": nov_stats,
        "combined": summary,
        "trades": [{k: v for k, v in r.items() if k != "img"} for r in combined],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    cards = _render_trade_cards(df, kept, OUT, prefix="q", timeframe="1m")
    nov_cards = []
    for row in nov:
        cls = "pnl-win" if row["pnl"] > 0 else ("pnl-flat" if row["pnl"] == 0 else "pnl-loss")
        nov_cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div class='card-title'><span class='trade-no'>#{row['n']} · Q{escape(row['q'])}</span>"
            f"<span class='trade-time'>{escape(row['entry_tpe'])} → {escape(row['exit_tpe'][5:])} 台北</span></div>"
            f"<div class='card-pnl {cls}'>{row['pnl']:+.1f} pts</div></header>"
            "<div class='tags'>"
            f"<span class='tag tag-info'>{escape(row['reason'])}</span>"
            "<span class='tag tag-info'>1m</span>"
            "<span class='tag tag-info'>沿用 11 月 Yahoo</span></div>"
            "<pre class='trade-detail'>"
            f"entry {row['entry']:.2f}\nexit  {row['exit']:.2f}  {row['pnl']:+.2f}  {row['r']:+.2f}R\n"
            f"{escape(row['reason'])}</pre>"
            f"<div class='mini-chart'><img src='img/{escape(row['img'])}' alt='#{row['n']}' "
            "style='width:100%;display:block;border-radius:10px'/></div></article>"
        )
    # 早段卡片的編號是段內編號。頁首表格用全期編號，圖跟在各自區段。
    s = summary
    cls = "pnl-win" if s["total_points"] >= 0 else "pnl-loss"
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<title>NQ 破底翻 2026-09 → 12</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans TC",sans-serif}}
.page{{max-width:560px;margin:0 auto;padding:14px 12px 32px}}
h1{{font-size:18px;margin:0 0 6px}}
h2{{font-size:15px;margin:18px 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.5}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:20px;margin-top:4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 14px 10px;margin-bottom:14px;overflow:hidden}}
.card-header{{display:flex;justify-content:space-between;gap:10px;margin-bottom:8px}}
.trade-no{{font-size:15px;font-weight:700}}
.trade-time{{font-size:12px;color:#8b949e}}
.card-pnl{{font-size:16px;font-weight:700;white-space:nowrap}}
.pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.tags{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}}
.tag{{font-size:11px;font-weight:600;padding:3px 8px;border-radius:999px;border:1px solid transparent;background:rgba(88,166,255,0.12);color:#79c0ff;border-color:rgba(88,166,255,0.28)}}
.trade-detail{{margin:0 0 10px;padding:10px 12px;background:#0d1117;border-radius:10px;border:1px solid #21262d;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;line-height:1.55;color:#c9d1d9;white-space:pre-wrap}}
.mini-chart{{margin:0 -6px -4px;border-radius:10px;overflow:hidden}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>NQ=F 破底翻 · 三個月</h1>
<p class="muted">要求台北 2026-09-03 → 2026-12-02。同一套 1 分規則，只回測、不下單。</p>
<p class="muted">實際覆蓋：歷史 1 分 {escape(df.index[0].tz_convert(TPE).strftime('%Y-%m-%d %H:%M'))} → {escape(df.index[-1].tz_convert(TPE).strftime('%Y-%m-%d %H:%M'))} 台北，加上已回測的 11-03 09:00 → 12-02。中間 {escape(payload['gap'])}。</p>
<div class="cards">
<div class="card">筆數<b>{s['n']}</b></div>
<div class="card">勝率<b>{s['win_rate']:.1f}%</b></div>
<div class="card">總點數<b class="{cls}">{s['total_points']:+.1f}</b></div>
<div class="card">總 R<b class="{cls}">{s['total_r']:+.2f}</b></div>
</div>
<p class="muted">勝/負/平 {s['wins']}/{s['losses']}/{s['flats']} · 平均 {s['avg_points']:+.1f} 點 / {s['avg_r']:+.2f}R · 最大單筆虧損 {s['max_loss']:+.1f} · 最大回撤 {s['max_dd_points']:.1f} 點 / {s['max_dd_r']:.2f}R</p>
<p class="muted">對照一個月（11-03 → 12-02）：24 筆、勝率 20.8%、−633.6 點 / −6.75R。這三個月多出來的是 9/3–10/20 那一段。</p>
<p class="muted">圖上綠虛線是進場、黃點線是出場。早段時間軸是美東；11 月那組圖也是美東，卡片標題改標台北。</p>
</section>
<h2>9/3–10/20 · {early_stats['n']} 筆 · {early_stats['total_points']:+.1f} 點</h2>
{cards or "<p class='muted'>這段沒有進場</p>"}
<h2>11/3–12/2 · 沿用一個月那 24 筆 · {nov_stats['total_points']:+.1f} 點</h2>
{''.join(nov_cards)}
</div></body></html>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    write_view_html(OUT, dest_name="202609-view.html")
    print(f"html={OUT}", file=sys.stderr)
    _ = NOV_HTML
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
