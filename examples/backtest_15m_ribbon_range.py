#!/usr/bin/env python3
"""固定日期回測：15 分同時站上 MA7/14/25/99/120，每一筆內嵌成單一 HTML。

只讀幣安 K 線，不下單。

    python3 examples/backtest_15m_ribbon_range.py
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.backtest_15m_ribbon import (  # noqa: E402
    INTERVAL_MS,
    KEEP,
    PAL,
    file_base,
    get_json,
    sym_label,
)
from nq.ribbon15 import (  # noqa: E402
    HORIZONS,
    MA_PERIODS,
    SIGNAL_MA_PERIODS,
    SignalRow,
    add_mas,
    detect_long_breaks,
    fail_rate,
    forward_moves,
    sma,
)

TZ = timezone(timedelta(hours=8))
START = datetime(2026, 10, 17, 0, 0, tzinfo=TZ)
END = datetime(2026, 10, 31, 0, 0, tzinfo=TZ)  # 含 10/30 全天，不含 10/31
OUT = Path("docs/binance/ma-ribbon-15m-20261017-20261030.html")
HORIZON_LABEL = {1: "15m", 2: "30m", 4: "1h", 8: "2h", 16: "4h", 32: "8h"}
HEADLINE_H = 16  # 程式沒有停損停利；摘要用持有 16 根（4 小時）收盤
JPEG_DPI = 70
JPEG_QUALITY = 58


def fetch_klines_through_now(sym: str) -> dict | None:
    """從訊號窗口前再抓 MA200 熱身，一直抓到最新已收盤 15 分。"""
    interval_ms = INTERVAL_MS["15m"]
    start_ms = int(START.timestamp() * 1000) - (max(MA_PERIODS) + 8) * interval_ms
    end_ms = int(time.time() * 1000)
    rows: list = []
    cursor = start_ms
    while cursor < end_ms:
        raw = get_json(
            "/fapi/v1/klines",
            {"symbol": sym, "interval": "15m", "startTime": cursor, "limit": 1500},
        )
        if not raw:
            break
        rows.extend(raw)
        last_open = int(raw[-1][0])
        nxt = last_open + interval_ms
        if nxt <= cursor or len(raw) < 1500:
            break
        cursor = nxt
    dedup = []
    seen = set()
    for x in rows:
        t = int(x[0])
        if t in seen or t < start_ms:
            continue
        seen.add(t)
        dedup.append(x)
    dedup.sort(key=lambda x: int(x[0]))
    if int(dedup[-1][0]) + interval_ms > end_ms if dedup else True:
        if dedup and int(dedup[-1][0]) + interval_ms > end_ms:
            dedup = dedup[:-1]
    if len(dedup) < max(MA_PERIODS) + 5:
        return None
    return {
        "t": np.array([int(x[0]) for x in dedup], np.int64),
        "o": np.array([float(x[1]) for x in dedup]),
        "h": np.array([float(x[2]) for x in dedup]),
        "l": np.array([float(x[3]) for x in dedup]),
        "c": np.array([float(x[4]) for x in dedup]),
        "v": np.array([float(x[5]) for x in dedup]),
    }


def scan_symbol(sym: str) -> tuple[str, dict | None, list[SignalRow], int | None, int | None]:
    raw = fetch_klines_through_now(sym)
    if raw is None:
        return sym, None, [], None, None
    d = add_mas(raw)
    start_ms = int(START.timestamp() * 1000)
    end_ms = int(END.timestamp() * 1000)
    rows = []
    for br in detect_long_breaks(d, periods=SIGNAL_MA_PERIODS):
        ts = int(d["t"][br.idx])
        if ts < start_ms or ts >= end_ms:
            continue
        entry, moves = forward_moves(d, br)
        if np.isnan(entry):
            continue
        rows.append(SignalRow(symbol=sym, break_=br, time_ms=ts, entry=entry, moves=moves))
    return sym, d, rows, int(d["t"][0]), int(d["t"][-1])


def horizon_stats(rows: list[SignalRow], h: int) -> dict:
    vals = [
        (r, r.moves[h].ret_pct)
        for r in rows
        if r.moves.get(h) and r.moves[h].ret_pct is not None
    ]
    if not vals:
        return {"n": 0, "wr": 0.0, "avg": 0.0, "med": 0.0, "best": None, "worst": None}
    arr = np.array([v for _, v in vals], dtype=float)
    best = max(vals, key=lambda x: x[1])
    worst = min(vals, key=lambda x: x[1])
    return {
        "n": int(len(arr)),
        "wr": float((arr > 0).mean() * 100.0),
        "avg": float(arr.mean()),
        "med": float(np.median(arr)),
        "best": best,
        "worst": worst,
    }


def chart_png(row: SignalRow, d: dict) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    i = row.break_.idx
    exit_i = i + HEADLINE_H  # forward_moves: j = (i+1) + 16 - 1
    entry_i = i + 1
    a0 = max(0, i - 36)
    a1 = min(len(d["c"]), max(i + 24, exit_i + 3))
    sl = slice(a0, a1)
    xs = np.arange(a1 - a0)
    o, h, l, c = d["o"][sl], d["h"][sl], d["l"][sl], d["c"][sl]
    fig, ax = plt.subplots(figsize=(8.8, 4.2), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    ax.tick_params(colors="#8aa193", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    for k in range(len(c)):
        up = c[k] >= o[k]
        col = "#3dba7a" if up else "#e35d5d"
        ax.vlines(xs[k], l[k], h[k], color=col, lw=0.7, zorder=3)
        y0, y1 = min(o[k], c[k]), max(o[k], c[k])
        if y1 == y0:
            y1 = y0 + max(h[k] - l[k], 1e-12) * 0.02
        ax.add_patch(Rectangle((xs[k] - 0.32, y0), 0.64, y1 - y0, facecolor=col, edgecolor=col, lw=0.2, zorder=3))
    for n, col in PAL.items():
        ax.plot(xs, sma(d["c"], n)[sl], color=col, lw=1.0, label=f"MA{n}", zorder=4)
    sx = i - a0
    ax.axvline(sx, color="#c9a227", ls="--", lw=0.8, alpha=0.55, zorder=1, label="signal")
    ex = entry_i - a0
    if 0 <= ex < len(xs):
        ax.scatter([ex], [d["o"][entry_i]], marker="^", s=46, color="#7CFFB2", zorder=6, label="entry")
    ret = row.moves.get(HEADLINE_H)
    ret_pct = ret.ret_pct if ret else None
    if ret_pct is not None and 0 <= exit_i - a0 < len(xs):
        ax.scatter([exit_i - a0], [d["c"][exit_i]], marker="v", s=46, color="#ffb4a2", zorder=6, label="exit 4h")
    when = datetime.fromtimestamp(row.time_ms / 1000, TZ).strftime("%m-%d %H:%M")
    ret_s = "n/a" if ret_pct is None else f"{ret_pct:+.2f}%"
    ax.set_title(
        f"{file_base(row.symbol)} {when} entry {row.entry:g} 4h {ret_s}",
        color="#e8f0ea",
        fontsize=10,
    )
    ax.legend(loc="upper left", fontsize=6, frameon=False, labelcolor="#c8d5cc", ncol=8)
    fig.tight_layout(pad=0.35)
    buf = io.BytesIO()
    fig.savefig(buf, format="jpg", dpi=JPEG_DPI, pil_kwargs={"quality": JPEG_QUALITY}, facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def fmt_trade(pair) -> str:
    if pair is None:
        return "—"
    row, ret = pair
    when = datetime.fromtimestamp(row.time_ms / 1000, TZ).strftime("%m-%d %H:%M")
    return f"{html.escape(sym_label(row.symbol))} {when} 進場 {row.entry:g}　{ret:+.2f}%"


def _dt(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%m-%d %H:%M")


def trade_view(row: SignalRow, d: dict) -> dict | None:
    """一筆已結算的 4 小時交易。出場價是進場後第 16 根收盤。"""
    ret = row.moves.get(HEADLINE_H)
    if ret is None or ret.ret_pct is None:
        return None
    i = row.break_.idx
    entry_i = i + 1
    exit_i = i + HEADLINE_H
    if exit_i >= len(d["c"]):
        return None
    entry_px = float(d["o"][entry_i])
    exit_px = float(d["c"][exit_i])
    pnl = (exit_px / entry_px - 1.0) * 100.0
    return {
        "row": row,
        "entry_ms": int(d["t"][entry_i]),
        "exit_ms": int(d["t"][exit_i]) + 15 * 60_000,
        "entry": entry_px,
        "exit": exit_px,
        "pnl": pnl,
    }


def drawdown(trades: list[dict]) -> tuple[float, float]:
    """依出場時間把每筆等權報酬加總。回傳 (累計百分點, 最大回撤百分點)。"""
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for t in sorted(trades, key=lambda x: (x["exit_ms"], x["entry_ms"], x["row"].symbol)):
        equity += t["pnl"]
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return equity, worst


def slice_stats(trades: list[dict], start: datetime, end: datetime) -> dict:
    """依訊號時間切一段。end 不含。"""
    a = int(start.timestamp() * 1000)
    b = int(end.timestamp() * 1000)
    sub = [t for t in trades if a <= t["row"].time_ms < b]
    if not sub:
        return {"n": 0, "wr": 0.0, "avg": 0.0, "med": 0.0, "sum": 0.0, "dd": 0.0, "worst": 0.0}
    pn = np.array([t["pnl"] for t in sub], dtype=float)
    total, dd = drawdown(sub)
    return {
        "n": len(sub),
        "wr": float((pn > 0).mean() * 100.0),
        "avg": float(pn.mean()),
        "med": float(np.median(pn)),
        "sum": total,
        "dd": dd,
        "worst": float(pn.min()),
    }


def main() -> int:
    global START, END, OUT, JPEG_DPI, JPEG_QUALITY
    from examples.backtest_15m_ribbon import universe

    p = argparse.ArgumentParser(description="固定日期回測 15 分五均線穿越。只讀 K 線，不下單。")
    p.add_argument("--start", default="2026-10-17", help="含當日，台北時間 YYYY-MM-DD")
    p.add_argument("--end", default="2026-10-30", help="含當日，台北時間 YYYY-MM-DD")
    p.add_argument("--output", default="", help="HTML 路徑；預設寫到 docs/binance")
    args = p.parse_args()
    START = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=TZ)
    END = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=TZ) + timedelta(days=1)
    OUT = Path(args.output) if args.output else Path(
        f"docs/binance/ma-ribbon-15m-{START:%Y%m%d}-{(END - timedelta(days=1)):%Y%m%d}.html"
    )

    print("載入標的…", flush=True)
    symbols = universe(asset="all")
    print(
        f"掃描 {len(symbols)} 個流動 USDT 永續，訊號 {START:%Y-%m-%d} → {END - timedelta(days=1):%Y-%m-%d} GMT+8",
        flush=True,
    )
    rows: list[SignalRow] = []
    data: dict[str, dict] = {}
    coverage: list[tuple[str, int, int]] = []
    failed: list[str] = []
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(scan_symbol, s): s for s in symbols}
        done = 0
        for fut in as_completed(futs):
            done += 1
            sym = futs[fut]
            try:
                sym, d, hits, first_ms, last_ms = fut.result()
            except Exception as e:
                failed.append(sym)
                print("err", sym, e, flush=True)
                continue
            if d is None or first_ms is None or last_ms is None:
                failed.append(sym)
            else:
                data[sym] = d
                coverage.append((sym, first_ms, last_ms))
            rows.extend(hits)
            if done % 40 == 0 or done == len(symbols):
                print(f"  {done}/{len(symbols)}  訊號 {len(rows)}  {time.time()-t0:.1f}s", flush=True)
    if failed:
        print(f"補抓 {len(failed)} 個剛剛失敗的標的…", flush=True)
        for sym in list(failed):
            try:
                sym, d, hits, first_ms, last_ms = scan_symbol(sym)
            except Exception as e:
                print("err", sym, e, flush=True)
                continue
            failed.remove(sym)
            if d is not None and first_ms is not None and last_ms is not None:
                data[sym] = d
                coverage.append((sym, first_ms, last_ms))
                rows.extend(hits)
    rows.sort(key=lambda r: r.time_ms)
    trades = [tv for r in rows if (tv := trade_view(r, data[r.symbol])) is not None]
    stats = {h: horizon_stats(rows, h) for h in HORIZONS}
    h4 = stats[HEADLINE_H]
    total, max_dd = drawdown(trades)
    pnls = np.array([t["pnl"] for t in trades], dtype=float) if trades else np.array([])
    worst = min(trades, key=lambda t: t["pnl"]) if trades else None
    print(
        f"訊號 {len(rows)}  4h n={len(trades)} 勝率 {h4['wr']:.1f}% 均 {h4['avg']:+.3f}% "
        f"合計 {total:+.2f}pp 最大回撤 {max_dd:.2f}pp",
        flush=True,
    )
    if failed:
        print("仍無資料:", ", ".join(failed), flush=True)
    month_cuts: list[tuple[str, datetime, datetime]] = []
    y, m = START.year, START.month
    while True:
        month_start = datetime(y, m, 1, tzinfo=TZ)
        month_end = datetime(y + (m == 12), 1 if m == 12 else m + 1, 1, tzinfo=TZ)
        left, right = max(month_start, START), min(month_end, END)
        if left < right:
            month_cuts.append((f"{left:%m-%d} → {(right - timedelta(minutes=15)):%m-%d}", left, right))
        if month_end >= END:
            break
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    prior_a, prior_b = datetime(2026, 11, 3, tzinfo=TZ), datetime(2026, 12, 3, tzinfo=TZ)
    if START <= prior_a and END >= prior_b:
        month_cuts.append(("11-03 → 12-02（對照先前一個月）", prior_a, prior_b))
    month_rows = []
    for label, a, b in month_cuts:
        st = slice_stats(trades, a, b)
        month_rows.append((label, st))
        print(
            f"  分段 {label}: n={st['n']} 勝率 {st['wr']:.1f}% 均 {st['avg']:+.3f}% "
            f"合計 {st['sum']:+.2f}pp 回撤 {st['dd']:.2f}pp 最差 {st['worst']:+.2f}%",
            flush=True,
        )
    if len(trades) > 1800:
        JPEG_DPI, JPEG_QUALITY = 56, 40
    rows = [t["row"] for t in trades]
    print("畫圖…", flush=True)
    images = []
    for n, row in enumerate(rows, 1):
        images.append(chart_png(row, data[row.symbol]))
        if n % 50 == 0 or n == len(rows):
            print(f"  圖 {n}/{len(rows)}", flush=True)

    now = datetime.now(TZ).strftime("%Y-%m-%d %H:%M")
    cards = []
    for n, (row, b64) in enumerate(zip(rows, images), 1):
        ret = row.moves.get(HEADLINE_H)
        ret_pct = ret.ret_pct if ret else None
        cls = "pos" if ret_pct and ret_pct > 0 else "neg"
        ret_s = f"{ret_pct:+.2f}%" if ret_pct is not None else "尚未滿 4h"
        bits = []
        for h in HORIZONS:
            m = row.moves.get(h)
            v = m.ret_pct if m else None
            bits.append(f"{HORIZON_LABEL[h]} {'—' if v is None else f'{v:+.2f}%'}")
        when = datetime.fromtimestamp(row.time_ms / 1000, TZ).strftime("%m-%d %H:%M")
        exit_px = "—"
        if ret_pct is not None:
            j = row.break_.idx + HEADLINE_H
            exit_px = f"{float(data[row.symbol]['c'][j]):g}"
        cards.append(
            f"""<section class="card" id="t{n}">
  <h2>{n}. {html.escape(sym_label(row.symbol))} {when} · 多 · 4h <span class="{cls}">{ret_s}</span></h2>
  <img alt="{html.escape(row.symbol)} {when}" src="data:image/jpeg;base64,{b64}"/>
  <p class="note">進場 {row.entry:g}（下一根開盤） · 4h 出場價 {exit_px}（持有 16 根的收盤） · 寬度 {row.width_pct:.3f}% · 量比 {row.vol_ratio:.2f}× · {'實體穿越' if row.body_through else '影線穿過、開盤已在帶內'}<br/>{' · '.join(bits)}</p>
</section>"""
        )

    def kpi(k, v, cls=""):
        return f'<div class="kpi"><div class="k">{k}</div><div class="v {cls}">{v}</div></div>'

    wr_cls = "pos" if h4["wr"] >= 50 else "neg"
    avg_cls = "pos" if h4["avg"] > 0 else "neg"
    max_loss = float(pnls.min()) if len(pnls) else 0.0
    kpis = "".join(
        [
            kpi("交易筆數", str(len(trades))),
            kpi("勝率", f"{h4['wr']:.1f}%", wr_cls),
            kpi("總報酬", f"{total:+.2f} 百分點", avg_cls),
            kpi("平均每筆", f"{h4['avg']:+.3f}%", avg_cls),
            kpi("最大單筆虧損", f"{max_loss:+.2f}%", "neg" if max_loss < 0 else ""),
            kpi("最大回撤", f"{max_dd:.2f} 百分點", "neg" if max_dd > 0 else ""),
        ]
    )
    start_ms = int(START.timestamp() * 1000)
    late = [(sym, first) for sym, first, last in coverage if first > start_ms]
    late_txt = (
        f"其中 {len(late)} 個第一根 15 分晚於 {START:%Y-%m-%d} 00:00（多半是這段期間才上線），只使用它實際有的 K 線。"
        if late
        else "抓到資料的標的都覆蓋到區間起點之前的均線熱身。"
    )
    fail_txt = (
        f"整段都抓不到、因此沒算進去的標的：{html.escape(', '.join(failed))}。"
        if failed
        else "沒有整段都抓不到的標的。"
    )
    span_txt = "—"
    if trades:
        span_txt = f"{_dt(min(t['row'].time_ms for t in trades))} → {_dt(max(t['row'].time_ms for t in trades))}"
    worst_txt = "—"
    if worst is not None:
        worst_txt = (
            f"{html.escape(sym_label(worst['row'].symbol))} {_dt(worst['row'].time_ms)} "
            f"進場 {worst['entry']:g} 出場 {worst['exit']:g} {worst['pnl']:+.2f}%"
        )
    trade_trs = []
    for n, t in enumerate(trades, 1):
        cls = "pos" if t["pnl"] > 0 else ("neg" if t["pnl"] < 0 else "")
        trade_trs.append(
            "<tr>"
            f"<td>{n}</td>"
            f"<td>{_dt(t['row'].time_ms)}</td>"
            f"<td>{_dt(t['entry_ms'])}</td>"
            f"<td>{_dt(t['exit_ms'])}</td>"
            "<td>多</td>"
            f"<td><a href=\"#t{n}\">{html.escape(sym_label(t['row'].symbol))}</a></td>"
            f"<td>{t['entry']:g}</td>"
            f"<td>{t['exit']:g}</td>"
            f"<td class=\"{cls}\">{t['pnl']:+.2f}%</td>"
            "</tr>"
        )
    heads = "".join(f"<th>{HORIZON_LABEL[h]}</th>" for h in HORIZONS)
    body_rows = []
    for name, getter in (
        ("已結算筆數", lambda s: str(s["n"])),
        ("勝率", lambda s: f"{s['wr']:.1f}%"),
        ("平均", lambda s: f"{s['avg']:+.3f}%"),
        ("中位數", lambda s: f"{s['med']:+.3f}%"),
        ("最好", lambda s: fmt_trade(s["best"])),
        ("最差", lambda s: fmt_trade(s["worst"])),
    ):
        tds = "".join(f"<td>{getter(stats[h])}</td>" for h in HORIZONS)
        body_rows.append(f"<tr><th>{name}</th>{tds}</tr>")
    month_trs = []
    for label, st in month_rows:
        if not st["n"]:
            continue
        avg_c = "pos" if st["avg"] > 0 else "neg"
        month_trs.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{st['n']}</td>"
            f"<td>{st['wr']:.1f}%</td>"
            f"<td class=\"{avg_c}\">{st['sum']:+.2f}</td>"
            f"<td class=\"{avg_c}\">{st['avg']:+.3f}%</td>"
            f"<td>{st['med']:+.3f}%</td>"
            f"<td class=\"neg\">{st['worst']:+.2f}%</td>"
            f"<td>{st['dd']:.2f}</td>"
            "</tr>"
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>15分同時站上 7/14/25/99/120 · {START:%Y-%m-%d} 至 {(END - timedelta(days=1)):%Y-%m-%d}</title>
<style>
body{{margin:0;background:#0c1210;color:#e8f0ea;font-family:-apple-system,BlinkMacSystemFont,"Noto Sans TC",sans-serif}}
.wrap{{max-width:980px;margin:0 auto;padding:20px 14px 64px}}
h1{{font-size:22px;margin:0 0 8px}}
h2{{font-size:16px;margin:0 0 8px}}
.sub,.note{{color:#8aa193;line-height:1.65}}
.card{{background:#14201b;border:1px solid rgba(232,240,234,.12);border-radius:12px;padding:14px;margin:14px 0}}
img{{width:100%;height:auto;border-radius:8px;background:#101814}}
.kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}
.kpi{{border:1px solid rgba(232,240,234,.12);border-radius:10px;padding:10px}}
.kpi .k{{color:#8aa193;font-size:12px}} .kpi .v{{font-size:18px;margin-top:4px}}
.pos{{color:#3dba7a}}.neg{{color:#e35d5d}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{padding:7px 8px;border-bottom:1px solid rgba(232,240,234,.12);text-align:right;vertical-align:top}}
th:first-child,td:first-child{{text-align:left}}
ol{{margin:8px 0 0;padding-left:1.2em}}
li{{margin:6px 0}}
code{{color:#e8d48b}}
@media(max-width:720px){{.kpis{{grid-template-columns:1fr 1fr}}}}
</style>
</head>
<body>
<div class="wrap">
  <h1>{START:%Y-%m-%d} 至 {(END - timedelta(days=1)):%Y-%m-%d} · 15 分同時站上 7 / 14 / 25 / 99 / 120</h1>
  <p class="sub">幣安 U 本位永續。訊號 K 的開盤時間在 {START:%Y-%m-%d} 00:00 至 {(END - timedelta(days=1)):%Y-%m-%d} 23:45（台北時間）。實際訊號 {span_txt}。產生於 {now}。只回測，沒有下單。損益是價差，未扣手續費、資金費率、滑價與稅。</p>
  <div class="card">
    <h2>觸發規則（照這支任務原本的程式，不是另做一套）</h2>
    <ol>
      <li><b>時間框架。</b>只做多，只用 15 分 K。未完成的最後一根先丟掉。</li>
      <li><b>標的。</b>USDT 計價、狀態 TRADING、合約類型 PERPETUAL 或 TRADIFI_PERPETUAL、標的類型不是 INDEX。24 小時成交額 ≥ 5,000,000 USDT，另外保留 {html.escape(", ".join(sorted(KEEP)))}。成交額用這次回測當下的 24h ticker，不是區間第一天當時的成交額。這次掃了 {len(symbols)} 個，有 K 線的 {len(coverage)} 個。</li>
      <li><b>進場條件。</b>收盤價的 MA7 / 14 / 25 / 99 / 120。前一根收盤低於這五條的最小值，這一根收盤高於這五條的最大值，而且這一根最低價碰到或低於前一根的均線最小值（跳空飛過不算）。圖上的 MA200 只是對照，不是條件。寬度、量比、實體穿越只註記，不過濾。</li>
      <li><b>進場價。</b>下一根 15 分 K 的開盤。沒有下一根的訊號不計。</li>
      <li><b>停損。</b>沒有。</li>
      <li><b>停利。</b>沒有。</li>
      <li><b>時間出場。</b>從進場那根算起持有 16 根，用第 16 根收盤價出場（4 小時）。這就是這支策略摘要用的出場。還沒走完 16 根的不計。</li>
      <li><b>總報酬怎麼算。</b>每筆名目相同，損益百分比直接相加，不是單一口袋複利。沒有停損，所以沒有 1R，總 R 不計。最大回撤是依出場時間累計這條加總曲線的峰谷落差，交易彼此會重疊。</li>
      <li><b>台股時段。</b>這次標的裡沒有台股現股或台股期貨，沒有 09:00–13:30 的 K 線要另計。美股、港股、韓股、陸股永續仍照幣安 24 小時 15 分 K，跟原本策略一樣。</li>
    </ol>
    <p class="note">{late_txt}{fail_txt}</p>
  </div>
  <div class="kpis">{kpis}</div>
  <p class="sub">總 R：沒有停損，無法定義 1R。最大單筆虧損是 {worst_txt}。下一根就跌回均線帶內的比例 {fail_rate(rows):.1f}%（這只是統計，不是出場）。</p>
  <div class="card">
    <h2>固定時間出場（未扣成本）</h2>
    <div style="overflow:auto">
      <table>
        <thead><tr><th></th>{heads}</tr></thead>
        <tbody>{''.join(body_rows)}</tbody>
      </table>
    </div>
    <p class="note">勝率 = 報酬 &gt; 0 的比例。最好、最差是該持有時間已結算的單筆。下面的交易清單與圖都以 4 小時出場為準。</p>
  </div>
  <div class="card">
    <h2>每 30 天（依訊號時間）</h2>
    <div style="overflow:auto">
      <table>
        <thead><tr><th>區間</th><th>筆數</th><th>勝率</th><th>總報酬（百分點）</th><th>平均</th><th>中位</th><th>最大單筆虧損</th><th>最大回撤（百分點）</th></tr></thead>
        <tbody>{''.join(month_trs)}</tbody>
      </table>
    </div>
    <p class="note">每段各自依出場時間重算回撤，不是整段資金曲線切下來的那一段。</p>
  </div>
  <div class="card">
    <h2>逐筆交易（{len(trades)} 筆，依訊號時間）</h2>
    <div style="overflow:auto;max-height:70vh">
      <table>
        <thead><tr><th>#</th><th>訊號</th><th>進場時間</th><th>出場時間</th><th>方向</th><th>標的</th><th>進場價</th><th>出場價</th><th>損益</th></tr></thead>
        <tbody>{''.join(trade_trs)}</tbody>
      </table>
    </div>
    <p class="note">時間是台北時間。出場時間是持有 16 根那一根的收盤時刻。損益 = 出場價 / 進場價 − 1。</p>
  </div>
  <h2>每一筆的 K 線</h2>
  <p class="sub">黃虛線是訊號 K。綠色上三角是進場（下一根開盤）。橘色下三角是 4 小時出場（進場後第 16 根收盤）。均線：黃 7、橙 14、紫 25、藍 99、青 120、白 200。</p>
  {''.join(cards)}
</div>
</body>
</html>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"已寫入 {OUT}  {OUT.stat().st_size/1_048_576:.1f} MB  圖 {len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
