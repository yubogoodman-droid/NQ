#!/usr/bin/env python3
"""SOXS、SOXL 用原本的撥開規則，回測固定區間。只讀幣安公開 K 線，不下單。

預設是台北時間 2026-11-03 到 2026-12-02。也可以指定起迄日：

    python3 examples/soxs_soxl_window.py 2026-09-03 2026-12-02

出場以原本的固定 +1 點為準。主數字用「先出一半、剩下抱到跌回或停損」。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from soxs_1m_ma200_peel import (  # noqa: E402
    EXIT_BUF_PCT,
    FEE_PCT,
    MA_PERIODS,
    TARGET_PTS,
    TZ,
    draw_stacked,
    entry_indices,
    hm,
    simulate,
    sma,
)
from soxs_stocks_month import Limiter, fetch_1m, resample  # noqa: E402

WIN_START = datetime(2026, 11, 3, tzinfo=TZ)
WIN_END = datetime(2026, 12, 3, tzinfo=TZ)  # 不含。最後一根是 12-02 23:59
OUT = Path("docs/soxs-soxl-20261103")
SYMBOLS = ("SOXSUSDT", "SOXLUSDT")


def _walk(h, l, c, m200, i: int, eq: float, peak: float, dd: float, floor: float) -> tuple[float, float, float, float]:
    """沿著這一筆的出場規則往前走，回傳（結束權益, 峰值, 最大回撤, 最低權益），單位 R。"""
    entry = float(c[i])
    stop = float(np.min(l[i - 40 : i]))
    risk = entry - stop
    if risk <= 0:
        return eq, peak, dd, floor
    fee = entry * FEE_PCT / 100.0
    buf = 1.0 - EXIT_BUF_PCT / 100.0
    booked = 0.0
    half = False

    def as_r(px: float, weight: float) -> float:
        return eq + (booked + weight * (px - entry) - fee) / risk

    def see(now: float) -> None:
        nonlocal peak, dd, floor
        peak = max(peak, now)
        dd = max(dd, peak - now)
        floor = min(floor, now)

    for k in range(i + 1, len(c)):
        hit_stop = l[k] <= stop
        hit_tgt = h[k] >= entry + TARGET_PTS
        lost = bool(np.isfinite(m200[k]) and c[k] < m200[k] * buf)
        if hit_stop:
            weight = 0.5 if half else 1.0
            see(as_r(stop, weight))
            return as_r(stop, weight), peak, dd, floor
        if hit_tgt and not half:
            see(as_r(max(float(l[k]), stop), 1.0))
            booked += 0.5 * TARGET_PTS
            half = True
            see(as_r(float(h[k]), 0.5))
        if lost:
            weight = 0.5 if half else 1.0
            see(as_r(float(c[k]), weight))
            return as_r(float(c[k]), weight), peak, dd, floor
        weight = 0.5 if half else 1.0
        see(as_r(float(h[k]), weight))
        see(as_r(max(float(l[k]), stop), weight))
    weight = 0.5 if half else 1.0
    see(as_r(float(c[-1]), weight))
    return as_r(float(c[-1]), weight), peak, dd, floor


def _prices(c, l, i: int, sim: dict) -> dict:
    entry = float(sim["entry"])
    stop = float(sim["stop"])
    scalp_i = i + int(sim["hold"])
    scale_i = i + int(sim["scale_hold"])
    if sim["scalp_reason"] == "停損":
        scalp_px = stop
    elif sim["scalp_reason"] == "+1":
        scalp_px = entry + TARGET_PTS
    else:
        scalp_px = float(c[min(scalp_i, len(c) - 1)])
    reason = sim["scale_reason"]
    if reason == "停損":
        half_px, rest_px = None, stop
    elif reason == "一半後停損":
        half_px, rest_px = entry + TARGET_PTS, stop
    elif reason == "一半後跌回":
        half_px, rest_px = entry + TARGET_PTS, float(c[min(scale_i, len(c) - 1)])
    elif reason == "未平":
        if float(sim["mfe"]) + 1e-9 >= TARGET_PTS:
            half_px, rest_px = entry + TARGET_PTS, float(c[-1])
        else:
            half_px, rest_px = None, float(c[-1])
    else:
        half_px, rest_px = None, float(c[min(scale_i, len(c) - 1)])
    return {
        "scalp_px": scalp_px,
        "half_px": half_px,
        "rest_px": rest_px,
        "scale_i": int(min(scale_i, len(c) - 1)),
    }


def run_symbol(symbol: str, d: dict, t_min: int, t_end: int) -> list[dict]:
    c = d["c"]
    d5 = resample(d, 5)
    d15 = resample(d, 15)
    mas = {n: sma(c, n) for n in MA_PERIODS}
    m7, m14, m25, m30, m99, m120, m200 = (mas[n] for n in (7, 14, 25, 30, 99, 120, 200))
    mas5 = {n: sma(d5["c"], n) for n in MA_PERIODS}
    m15 = sma(d15["c"], 200)
    htf = (
        d5["t"], d5["l"], d5["c"], mas5[7], mas5[14], mas5[60],
        mas5[99], mas5[120], mas5[200], d15["t"], m15,
    )
    rows = []
    for i in entry_indices(c, m7, m14, m25, m30, m99, m120, m200, d["t"], t_min, htf=htf):
        if int(d["t"][i]) >= t_end:
            continue
        sim = simulate(i, d["h"], d["l"], c, m200)
        px = _prices(c, d["l"], i, sim)
        risk = float(sim["risk"])
        rnet = float(sim["scale_net"]) / risk if risk else 0.0
        snet = float(sim["scalp_net"]) / risk if risk else 0.0
        exit_ms = int(d["t"][px["scale_i"]])
        rows.append(
            {
                "symbol": symbol,
                "i": int(i),
                "ms": int(d["t"][i]),
                "time": hm(int(d["t"][i])),
                "exit_ms": exit_ms,
                "exit_time": hm(exit_ms),
                "entry": float(sim["entry"]),
                "stop": float(sim["stop"]),
                "risk": risk,
                "half_px": px["half_px"],
                "rest_px": px["rest_px"],
                "scalp_px": px["scalp_px"],
                "hold": int(sim["hold"]),
                "scale_hold": int(sim["scale_hold"]),
                "mfe": float(sim["mfe"]),
                "scalp_reason": sim["scalp_reason"],
                "scale_reason": sim["scale_reason"],
                "scalp_net": float(sim["scalp_net"]),
                "scale_net": float(sim["scale_net"]),
                "scalp_r": snet,
                "scale_r": rnet,
                "dd_r": 0.0,
                "open": sim["scale_reason"] == "未平",
            }
        )
    return rows


def _stats(rows: list[dict]) -> dict:
    if not rows:
        return {
            "n": 0, "wins": 0, "win_rate": 0.0, "sum_pts": 0.0, "sum_r": 0.0,
            "avg_pts": 0.0, "avg_r": 0.0, "worst_pts": 0.0, "worst_r": 0.0, "max_dd_r": 0.0,
        }
    nets = [r["scale_net"] for r in rows]
    rs = [r["scale_r"] for r in rows]
    dd = max((r["dd_r"] for r in rows), default=0.0)
    worst = min(rows, key=lambda r: r["scale_net"])
    return {
        "n": len(rows),
        "wins": sum(1 for r in rows if r["scale_net"] > 0),
        "win_rate": 100.0 * sum(1 for r in rows if r["scale_net"] > 0) / len(rows),
        "sum_pts": float(sum(nets)),
        "sum_r": float(sum(rs)),
        "avg_pts": float(np.mean(nets)),
        "avg_r": float(np.mean(rs)),
        "worst_pts": float(worst["scale_net"]),
        "worst_r": float(worst["scale_r"]),
        "max_dd_r": float(dd),
    }


def _fmt_px(v: float | None) -> str:
    return "—" if v is None else f"{v:.2f}"


def write_report(rows: list[dict], coverage: dict, stats: dict, out: Path, win_start: datetime, win_end_inclusive: datetime) -> None:
    out.mkdir(parents=True, exist_ok=True)
    body = []
    for n, r in enumerate(rows, 1):
        half = _fmt_px(r["half_px"])
        img = f"img/{r['symbol'].lower()}_{r['time'].replace('-', '').replace(' ', '_').replace(':', '')}.png"
        cls = "pnl-win" if r["scale_net"] > 0 else "pnl-loss"
        body.append(
            f"<article class='trade-card'><header class='card-header'><div class='card-title'>"
            f"<span class='trade-no'>{n}. {r['symbol']}</span> "
            f"<span class='trade-time'>{r['time']} 做多</span></div>"
            f"<div class='card-pnl {cls}'>{r['scale_net']:+.2f} 點 / {r['scale_r']:+.2f}R</div></header>"
            f"<pre class='trade-detail'>進 {r['entry']:.2f}  {r['time']}\n"
            f"一半出場 {half}    剩下出場 {_fmt_px(r['rest_px'])}  {r['exit_time']}  {r['scale_reason']}\n"
            f"停損 {r['stop']:.2f}   風險 {r['risk']:.2f}\n"
            f"整筆先出 {r['scalp_reason']} @ {_fmt_px(r['scalp_px'])}  扣費 {r['scalp_net']:+.2f} 點 / {r['scalp_r']:+.2f}R\n"
            f"一半扣費 {r['scale_net']:+.2f} 點 / {r['scale_r']:+.2f}R   最大浮盈 {r['mfe']:.2f}</pre>"
            f"<div class='mini-chart'><img src='{img}' alt='{r['symbol']} {r['time']}' style='width:100%;display:block;border-radius:10px'/></div>"
            f"</article>"
        )
    label = f"{win_start.strftime('%m-%d')} 到 {win_end_inclusive.strftime('%m-%d')}"
    span = f"{win_start.strftime('%Y-%m-%d')} 00:00 到 {win_end_inclusive.strftime('%Y-%m-%d')} 23:59"
    soxl_n = sum(1 for r in rows if r["symbol"] == "SOXLUSDT")
    soxl_line = "SOXL 這段沒有進場。" if soxl_n == 0 else f"SOXL {soxl_n} 筆。"
    cov = "；".join(
        f"{s} 實際 {coverage[s]['first']} → {coverage[s]['last']}，{coverage[s]['bars']} 根"
        for s in SYMBOLS
    )
    empty = "" if rows else "<p class='muted'>這個區間沒有進場。</p>"
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<title>SOXS SOXL {span}</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans TC",sans-serif}}
.page{{max-width:560px;margin:0 auto;padding:14px 12px 32px}}
h1{{font-size:18px;margin:0 0 6px}}
h2{{font-size:15px;margin:16px 0 6px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.55}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:18px;margin-top:4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 14px 10px;margin-bottom:14px;overflow:hidden}}
.card-header{{display:flex;justify-content:space-between;gap:10px;margin-bottom:8px}}
.trade-no{{font-size:15px;font-weight:700}}
.trade-time{{font-size:12px;color:#8b949e}}
.card-pnl{{font-size:14px;font-weight:700;white-space:nowrap}}
.pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}}
.trade-detail{{margin:0 0 10px;padding:10px 12px;background:#0d1117;border-radius:10px;border:1px solid #21262d;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;line-height:1.55;color:#c9d1d9;white-space:pre-wrap}}
.mini-chart{{margin:0 -6px 8px;border-radius:10px;overflow:hidden}}
ol{{margin:6px 0 0;padding-left:18px}} li{{margin:4px 0;line-height:1.5;font-size:13px}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>SOXS、SOXL，原本的撥開，{label}</h1>
<p class="muted">只回測，沒有下單。台北 {span}。資料：{cov}。這兩檔是幣安美股永續，不是台股，所以沒有套 09:00–13:30。</p>
<h2>觸發規則</h2>
<ol>
<li>時間框架：1 分 K 進場，5 分、15 分只用已收盤的 K 棒。</li>
<li>標的：SOXSUSDT、SOXLUSDT，只做多。</li>
<li>進場：1 分長均線空頭收平（MA200 &gt; MA120 &gt; MA99），短均線撥開（MA7 &gt; MA14 &gt; MA25 &gt; MA30，MA14 &gt; MA120），MA7 剛上穿 MA200，連續 4 根收在 MA200 上，離 MA200 不超過 1%。</li>
<li>5 分已收盤 MA7 &gt; MA14，而且 MA120 &gt; MA200 &gt; MA99。15 分 MA200 近 10 根斜率不低於 -0.20%。</li>
<li>5 分要先跌破前四小時低點，再收盤站回 MA60，而且這條 MA60 離 1 分 MA200 不超過 1%。進場價離 1 分 MA200 放寬到 1.5%，最多再等 90 分鐘。</li>
<li>停損：進場前 40 根 1 分 K 的最低價。同一根先碰到停損，目標不算數。</li>
<li>停利：固定 +1 點。整筆碰到 +1、跌回或停損就全出。另一種先出一半 +1，剩下抱到跌回或停損。下面的總績效用後者。</li>
<li>跌回：收盤跌破 1 分 MA200 超過 0.3%。沒有時間出場。來回手續費 0.08%。</li>
</ol>
<h2>結果（先出一半）</h2>
<div class="cards">
<div class="card">筆數<b>{stats['n']}</b></div>
<div class="card">勝率<b>{stats['win_rate']:.0f}%</b></div>
<div class="card">總點數<b>{stats['sum_pts']:+.2f}</b></div>
<div class="card">總 R<b>{stats['sum_r']:+.2f}</b></div>
<div class="card">平均<b>{stats['avg_pts']:+.2f} 點</b></div>
<div class="card">最差一筆<b>{stats['worst_pts']:+.2f}</b></div>
<div class="card">最大回撤<b>{stats['max_dd_r']:.2f}R</b></div>
</div>
<p class="muted">R = 扣費損益 ÷ 進場前 40 根的風險。勝率是扣費後大於 0 的筆數。最大回撤 {stats['max_dd_r']:.2f}R 是浮盈高點 {stats['peak_r']:.2f}R 回到後面的低點，權益最低是 {stats['floor_r']:+.2f}R。{soxl_line}</p>
</section>
{empty}
{''.join(body)}
</div></body></html>
"""
    (out / "report.html").write_text(html, encoding="utf-8")


def _window_from_argv(argv: list[str]) -> tuple[datetime, datetime, Path]:
    if len(argv) >= 2:
        start = datetime.strptime(argv[0], "%Y-%m-%d").replace(tzinfo=TZ)
        end_day = datetime.strptime(argv[1], "%Y-%m-%d").replace(tzinfo=TZ)
        out = Path(argv[2]) if len(argv) >= 3 else Path(f"docs/soxs-soxl-{start.strftime('%Y%m%d')}")
        return start, end_day + timedelta(days=1), out
    return WIN_START, WIN_END, OUT


def main() -> None:
    win_start, win_end, out = _window_from_argv(sys.argv[1:])
    t_min = int(win_start.timestamp() * 1000)
    end_ms = int(win_end.timestamp() * 1000)
    fetch_start = int((win_start - timedelta(days=6)).timestamp() * 1000)
    print(
        f"統計 {win_start.strftime('%Y-%m-%d')} → {(win_end - timedelta(days=1)).strftime('%Y-%m-%d')}  輸出 {out}",
        flush=True,
    )
    limiter = Limiter(120)
    packs = {}
    coverage = {}
    for sym in SYMBOLS:
        d = fetch_1m(sym, fetch_start, end_ms, limiter)
        if d is None or len(d["c"]) < 500:
            raise SystemExit(f"{sym} 沒有足夠的 K 線")
        packs[sym] = d
        coverage[sym] = {
            "first": hm(int(d["t"][0])),
            "last": hm(int(d["t"][-1])),
            "bars": int(len(d["c"])),
        }
        print(f"{sym} {coverage[sym]['first']} → {coverage[sym]['last']}  {coverage[sym]['bars']} 根", flush=True)

    rows: list[dict] = []
    chart_src = []
    for sym in SYMBOLS:
        d = packs[sym]
        got = run_symbol(sym, d, t_min, end_ms)
        if got:
            d5 = resample(d, 5)
            mas = {n: sma(d["c"], n) for n in MA_PERIODS}
            mas5 = {n: sma(d5["c"], n) for n in MA_PERIODS}
            for r in got:
                r["pack_i"] = len(chart_src)
                rows.append(r)
            chart_src.append((d, mas, d5, mas5))
        print(f"{sym} {len(got)} 筆", flush=True)
        for r in got:
            print(
                f"  {r['time']} 多 進 {r['entry']:.2f} 半 {r['half_px']} 出 {r['rest_px']} {r['exit_time']} "
                f"{r['scale_reason']} {r['scale_net']:+.2f}點 {r['scale_r']:+.2f}R  整筆 {r['scalp_net']:+.2f}",
                flush=True,
            )

    rows.sort(key=lambda r: r["ms"])
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    for old in img.glob("*.png"):
        old.unlink()
    for n, r in enumerate(rows, 1):
        d, mas, d5, mas5 = chart_src[r["pack_i"]]
        stamp = r["time"].replace("-", "").replace(" ", "_").replace(":", "")
        trade = {
            "i": r["i"],
            "ms": r["ms"],
            "time": r["time"],
            "entry": r["entry"],
            "stop": r["stop"],
            "hold": r["hold"],
            "scale_hold": r["scale_hold"],
            "scalp_reason": r["scalp_reason"],
            "scalp_net": r["scalp_net"],
            "scale_reason": r["scale_reason"],
            "scale_net": r["scale_net"],
            "mfe": r["mfe"],
            "fit_exit": True,
        }
        draw_stacked(img / f"{r['symbol'].lower()}_{stamp}.png", d, mas, d5, mas5, trade, n)

    eq = peak = dd = 0.0
    floor = 0.0
    for r in rows:
        d = packs[r["symbol"]]
        m200 = sma(d["c"], 200)
        eq, peak, dd, floor = _walk(d["h"], d["l"], d["c"], m200, r["i"], eq, peak, dd, floor)
    stats = _stats(rows)
    stats["max_dd_r"] = dd
    stats["peak_r"] = peak
    stats["floor_r"] = floor
    print(f"權益核對 走完 {eq:+.3f}R  加總 {stats['sum_r']:+.3f}R  高點 {peak:+.3f}R  最低 {floor:+.3f}R", flush=True)
    slim = [{k: v for k, v in r.items() if k != "pack_i"} for r in rows]
    inclusive = win_end - timedelta(days=1)
    (out / "trades.json").write_text(
        json.dumps(
            {
                "window": [win_start.strftime("%Y-%m-%d"), inclusive.strftime("%Y-%m-%d")],
                "coverage": coverage,
                "stats": stats,
                "trades": slim,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_report(slim, coverage, stats, out, win_start, inclusive)
    print(
        f"筆數 {stats['n']} 勝率 {stats['win_rate']:.0f}% 總點 {stats['sum_pts']:+.2f} 總R {stats['sum_r']:+.2f} "
        f"平均 {stats['avg_pts']:+.2f} 最差 {stats['worst_pts']:+.2f} 回撤 {stats['max_dd_r']:.2f}R",
        flush=True,
    )


if __name__ == "__main__":
    main()
