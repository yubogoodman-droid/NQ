#!/usr/bin/env python3
"""2026-11-03～12-02（台北時間）幣安 MA200 通知回測。只讀 K 線，不下單。"""
from __future__ import annotations

import argparse
import base64
import html
import io
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nq.binance import INTERVAL_MS, fetch_klines, universe
from nq.ma15_bull import (
    add_15m_mas,
    confirm_reclaim_hold,
    detect_combo,
    htf_ma25_not_down,
    htf_ma7_25_stack,
)

TZ = timezone(timedelta(hours=8))
START = datetime(2026, 11, 3, 0, 0, tzinfo=TZ)
END = datetime(2026, 12, 2, 23, 59, 59, tzinfo=TZ)
START_MS = int(START.timestamp() * 1000)
END_MS = int(END.timestamp() * 1000)
OUT = ROOT / "docs" / "binance" / "ma-bull-20261103-1202.html"
PAL = {7: "#f0c14a", 14: "#ff8a4c", 25: "#d28cff", 200: "#ffffff"}
# 固定時間出場：進場後持有 4 小時（15m=16 根、1h=4 根），以該根收盤出場。
HOLD_BARS = {"15m": 16, "1h": 4}


def hm(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%Y-%m-%d %H:%M")


def _font() -> None:
    from matplotlib import font_manager, rcParams

    for path in (
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Droid Sans Fallback", "DejaVu Sans"]
            rcParams["axes.unicode_minus"] = False
            return


def fetch_days() -> int:
    return max(48, (datetime.now(TZ) - START).days + 20)


def scan(sym: str, tf: str) -> tuple[str, dict | None, list[dict]]:
    days = fetch_days()
    raw = fetch_klines(sym, interval=tf, days=days, extra_bars=240)
    if raw is None or len(raw["c"]) < 220:
        return sym, None, []
    d = add_15m_mas(raw)
    raw_h = None
    if tf == "15m":
        raw_h = fetch_klines(sym, interval="1h", days=days, extra_bars=240)
    d_h = add_15m_mas(raw_h) if raw_h is not None and len(raw_h["c"]) >= 26 else None
    src_1h = d if tf == "1h" else d_h
    out = []
    hold_n = HOLD_BARS[tf]
    for sig in detect_combo(d):
        if not sig.crossed_200:
            continue
        held = confirm_reclaim_hold(d, sig, 3)
        if held is None:
            continue
        ts = int(d["t"][held.idx])
        if ts < START_MS or ts > END_MS:
            continue
        if not htf_ma25_not_down(src_1h, ts, held.close, INTERVAL_MS["1h"]):
            continue
        if tf == "15m" and not htf_ma7_25_stack(src_1h, ts, held.close, INTERVAL_MS["1h"]):
            continue
        i = held.idx
        nxt = i + 1
        exit_i = nxt + hold_n - 1
        if nxt >= len(d["c"]) or exit_i >= len(d["c"]):
            out.append({
                "sym": sym, "tf": tf, "sig_ms": ts, "entry": None, "exit": None,
                "ret": None, "entry_ms": None, "exit_ms": None, "idx": i,
            })
            continue
        entry = float(d["o"][nxt])
        exit_px = float(d["c"][exit_i])
        ret = (exit_px / entry - 1.0) * 100.0 if entry else None
        out.append({
            "sym": sym,
            "tf": tf,
            "sig_ms": ts,
            "entry_ms": int(d["t"][nxt]),
            "exit_ms": int(d["t"][exit_i]),
            "entry": entry,
            "exit": exit_px,
            "ret": ret,
            "idx": i,
            "exit_i": exit_i,
        })
    return sym, d, out


def stats(rows: list[dict]) -> dict:
    done = [r for r in rows if r["ret"] is not None]
    if not done:
        return {"n": 0, "n_open": len(rows), "wr": 0, "total": 0, "avg": 0, "worst": 0, "best": 0, "dd": 0, "done": []}
    ordered = sorted(done, key=lambda r: (r["entry_ms"], r["sym"]))
    rets = np.array([r["ret"] for r in ordered], dtype=float)
    eq = np.cumsum(rets)
    peak = np.maximum.accumulate(eq)
    dd = float((eq - peak).min())
    return {
        "n": len(done),
        "n_open": len(rows) - len(done),
        "wr": float((rets > 0).mean() * 100.0),
        "total": float(rets.sum()),
        "avg": float(rets.mean()),
        "worst": float(rets.min()),
        "best": float(rets.max()),
        "dd": dd,
        "done": ordered,
    }


def draw(d: dict, row: dict) -> bytes | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.patches import Rectangle
        import matplotlib.pyplot as plt
        _font()
    except Exception:
        return None
    i = row["idx"]
    exit_i = row.get("exit_i", i)
    a0 = max(0, i - 48)
    a1 = min(len(d["c"]), max(exit_i + 3, i + 6))
    sl = slice(a0, a1)
    xs = np.arange(a1 - a0)
    o, h, l, c, v = d["o"][sl], d["h"][sl], d["l"][sl], d["c"][sl], d["v"][sl]
    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(9.0, 4.4), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 0.8]}, facecolor="#0c1210",
    )
    for a in (ax, axv):
        a.set_facecolor("#101814")
        a.tick_params(colors="#8aa193", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#2a3a33")
    for k in range(len(c)):
        up = c[k] >= o[k]
        col = "#3dba7a" if up else "#e35d5d"
        ax.vlines(xs[k], l[k], h[k], color=col, lw=0.7)
        y0, y1 = min(o[k], c[k]), max(o[k], c[k])
        if y1 == y0:
            y1 = y0 + max(h[k] - l[k], 1e-12) * 0.02
        ax.add_patch(Rectangle((xs[k] - 0.32, y0), 0.64, y1 - y0, facecolor=col, edgecolor=col, lw=0.3))
        axv.bar(xs[k], v[k], width=0.7, color="#3dba7a99" if up else "#e35d5d99", linewidth=0)
    for n, col in PAL.items():
        ma = np.full(len(d["c"]), np.nan)
        if len(d["c"]) >= n:
            ma[n - 1 :] = np.convolve(d["c"], np.ones(n) / n, mode="valid")
        ax.plot(xs, ma[sl], color=col, lw=1.2 if n == 200 else 1.0, label=f"MA{n}")
    if a0 <= i < a1:
        ax.axvline(i - a0, color="#c9a227", ls="--", lw=0.8, label="訊號K")
    ei = i + 1
    if row["entry"] is not None and a0 <= ei < a1:
        ax.scatter([ei - a0], [row["entry"]], s=42, marker="^", color="#7CFFB2", zorder=6, label="進場")
    if row.get("exit") is not None and a0 <= exit_i < a1:
        ax.scatter([exit_i - a0], [row["exit"]], s=42, marker="v", color="#6ec6ff", zorder=6, label="4h出場")
    ax.legend(loc="upper left", fontsize=6.5, frameon=False, labelcolor="#c8d5cc", ncol=4)
    ret = "—" if row["ret"] is None else f"{row['ret']:+.2f}%"
    base = row["sym"].replace("USDT", "")
    ax.set_title(f"{base} {row['tf']}  {hm(row['sig_ms'])}  {ret}", color="#e8f0ea", fontsize=11)
    fig.tight_layout(pad=0.35)
    buf = io.BytesIO()
    fig.savefig(buf, format="jpg", dpi=68, facecolor=fig.get_facecolor(), pil_kwargs={"quality": 62})
    plt.close(fig)
    return buf.getvalue()


def section(title: str, rows: list[dict], frames: dict[str, dict], rules: str) -> str:
    st = stats(rows)
    parts = [
        f"<h2>{html.escape(title)}</h2>",
        f"<div class='rules'>{rules}</div>",
        "<div class='kpis'>"
        f"<div class='kpi'><div class='k'>交易筆數</div><div class='v'>{st['n']}</div></div>"
        f"<div class='kpi'><div class='k'>勝率</div><div class='v'>{st['wr']:.1f}%</div></div>"
        f"<div class='kpi'><div class='k'>總報酬（各筆加總）</div><div class='v'>{st['total']:+.2f}%</div></div>"
        f"<div class='kpi'><div class='k'>平均每筆</div><div class='v'>{st['avg']:+.3f}%</div></div>"
        f"<div class='kpi'><div class='k'>最大單筆虧損</div><div class='v'>{st['worst']:+.2f}%</div></div>"
        f"<div class='kpi'><div class='k'>加總曲線最大回撤</div><div class='v'>{st['dd']:+.2f}%</div></div>"
        "</div>",
        "<p class='note'>方向全部做多。沒有停損，所以沒有 R 倍數；上表是各筆報酬的加總與平均，未複利、未扣手續費與資金費。"
        "最大回撤是依進場時間把各筆損益累加後的最大回落（可同時持有多筆，不是單一帳戶全倉）。"
        f"樣本末端還沒走出 4 小時的 {st['n_open']} 筆不計入。</p>",
    ]
    body = []
    for n, r in enumerate(st["done"], 1):
        cls = "pos" if r["ret"] > 0 else ("neg" if r["ret"] < 0 else "")
        body.append(
            "<tr>"
            f"<td class='mono'>{n}</td>"
            f"<td>{html.escape(hm(r['sig_ms']))}</td>"
            f"<td>{html.escape(r['sym'].replace('USDT', ''))}</td>"
            f"<td>多</td>"
            f"<td class='mono'>{html.escape(hm(r['entry_ms']))}</td>"
            f"<td class='mono'>{r['entry']:g}</td>"
            f"<td class='mono'>{html.escape(hm(r['exit_ms']))}</td>"
            f"<td class='mono'>{r['exit']:g}</td>"
            f"<td class='{cls}'>{r['ret']:+.2f}%</td>"
            "</tr>"
        )
    parts.append(
        "<div class='table-wrap'><table><thead><tr>"
        "<th>#</th><th>訊號時間</th><th>標的</th><th>方向</th>"
        "<th>進場時間</th><th>進場價</th><th>出場時間</th><th>出場價</th><th>損益</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )
    parts.append("<h3>每筆 K 線（綠三角進場、藍倒三角 4 小時出場、黃虛線訊號 K）</h3>")
    for r in st["done"]:
        jpg = draw(frames[r["sym"]], r) if r["sym"] in frames else None
        cap = f"{r['sym'].replace('USDT','')} · 訊號 {hm(r['sig_ms'])} · 進 {r['entry']:g} → 出 {r['exit']:g} · {r['ret']:+.2f}%"
        parts.append(f"<div class='card'><div class='cap'>{html.escape(cap)}</div>")
        if jpg:
            b64 = base64.b64encode(jpg).decode("ascii")
            parts.append(f"<img src='data:image/jpeg;base64,{b64}' alt=''/>")
        parts.append("</div>")
    return "\n".join(parts), st


def run_tf(tf: str, symbols: list[str]) -> tuple[list[dict], dict[str, dict]]:
    rows, frames = [], {}
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(scan, s, tf) for s in symbols]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                sym, d, hits = fut.result()
            except Exception as e:
                print("err", tf, e, flush=True)
                continue
            if d is not None:
                frames[sym] = d
            rows.extend(hits)
            if done % 25 == 0 or done == len(symbols):
                print(f"  {tf} {done}/{len(symbols)} 訊號 {len(rows)} {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["sig_ms"])
    return rows, frames


def main() -> int:
    global START, END, START_MS, END_MS, OUT
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2026-11-03")
    p.add_argument("--end", default="2026-12-02")
    p.add_argument("--out", default="")
    args = p.parse_args()
    START = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=TZ)
    END = datetime.strptime(args.end, "%Y-%m-%d").replace(hour=23, minute=59, second=59, tzinfo=TZ)
    START_MS = int(START.timestamp() * 1000)
    END_MS = int(END.timestamp() * 1000)
    tag = f"{args.start.replace('-', '')}-{args.end.replace('-', '')[4:]}"
    OUT = Path(args.out) if args.out else ROOT / "docs" / "binance" / f"ma-bull-{tag}.html"
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    print(f"窗 {START} → {END}  回看 {fetch_days()} 天", flush=True)
    symbols = universe(top_n=100)
    print(f"標的 {len(symbols)}（執行當下 24h 成交額前 100）", flush=True)
    data_end = None
    probe = fetch_klines("BTCUSDT", interval="15m", days=2, extra_bars=8)
    if probe is not None and len(probe["t"]):
        data_end = hm(int(probe["t"][-1]))
        print("BTC 15m 最後一根", data_end, flush=True)
    r15, f15 = run_tf("15m", symbols)
    r1h, f1h = run_tf("1h", symbols)
    rules15 = """
    <ol>
      <li>時間框架：15 分已收盤 K。</li>
      <li>標的：幣安 USDT 永續，執行當下 24h 成交額前 100。不是台股，沒有 09:00–13:30 限制。</li>
      <li>進場條件（全部要成立）：前一根收盤 ≤ 15m SMA200、本根收盤站上，且收盤 &gt; SMA7 &gt; SMA25；
          從這根起連續 3 根收盤都在 SMA200 上，第 2～3 根低點也不跌破 SMA200；
          這 3 根裡最大量比（當根量 / 20 根均量）≥ 1.3；
          第 3 根當下 1h SMA25 未下彎，且 1h 收盤 &gt; SMA7 &gt; SMA25。SMA14 只畫圖。</li>
      <li>方向：做多。進場價＝訊號下一根 15 分開盤。</li>
      <li>停損：沒有。停利：沒有。</li>
      <li>時間出場：進場後持有 16 根 15 分（4 小時），以該根收盤出場。</li>
    </ol>"""
    rules1h = """
    <ol>
      <li>時間框架：1 小時已收盤 K。</li>
      <li>標的：同上，成交額前 100 USDT 永續。</li>
      <li>進場條件：前一根收盤 ≤ 1h SMA200、本根收盤站上，且收盤 &gt; SMA7 &gt; SMA25；
          連續 3 根守在 1h SMA200 上（第 2～3 根低點不破），3 根內最大量比 ≥ 1.3；
          第 3 根當下 1h SMA25 未下彎。4h 只對照、不擋單。</li>
      <li>方向：做多。進場價＝訊號下一根 1 小時開盤。</li>
      <li>停損：沒有。停利：沒有。</li>
      <li>時間出場：進場後持有 4 根 1 小時（4 小時），以該根收盤出場。</li>
    </ol>"""
    html15, s15 = section("15 分", r15, f15, rules15)
    html1h, s1h = section("1 小時", r1h, f1h, rules1h)
    now = datetime.now(TZ).strftime("%Y-%m-%d %H:%M")
    end_note = data_end or "未知"
    page = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"/>
<title>幣安 MA200 回測 {html.escape(args.start)}～{html.escape(args.end)}</title>
<style>
body{{background:#0c1210;color:#d5e0d8;font-family:ui-sans-serif,system-ui,sans-serif;margin:0;padding:24px;line-height:1.55}}
h1,h2,h3{{color:#e8f0ea}} a{{color:#c9a227}} .note{{color:#8aa193}}
.kpis{{display:flex;gap:10px;flex-wrap:wrap}} .kpi{{background:#16201c;border:1px solid #2a3a33;border-radius:10px;padding:10px 14px;min-width:120px}}
.kpi .k{{font-size:12px;color:#8aa193}} .kpi .v{{font-size:20px}}
.card{{background:#101814;border:1px solid #2a3a33;border-radius:12px;padding:10px;margin:12px 0}}
.cap{{font-size:13px;margin-bottom:6px}} img{{width:100%;height:auto;border-radius:8px}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{border-bottom:1px solid #2a3a33;padding:5px 7px;text-align:left}}
.mono{{font-variant-numeric:tabular-nums}} .pos{{color:#3dba7a}} .neg{{color:#e35d5d}}
.table-wrap{{overflow:auto;margin:12px 0 20px}}
</style></head><body>
<h1>幣安 MA200 多頭通知回測　{html.escape(args.start)} → {html.escape(args.end)}（台北時間）</h1>
<p class="note">產生於 {html.escape(now)}。這份策略是幣安 U 本位永續，不是台股，所以沒有套用 09:00–13:30。只回測、不下單。
K 線資料抓到 BTC 15 分最後一根 {html.escape(end_note)}（台北時間）。要求區間 {html.escape(args.start)} 00:00～{html.escape(args.end)} 23:59。
標的是執行當下的 24h 成交額前 {len(symbols)} 名，不是區間起點當時的排名。沒有停損，所以沒有 R。未扣手續費與資金費。</p>
{html15}
{html1h}
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    for name, st in (("15m", s15), ("1h", s1h)):
        print(f"{name} n={st['n']} wr={st['wr']:.1f}% total={st['total']:+.2f}% avg={st['avg']:+.3f}% worst={st['worst']:+.2f}% dd={st['dd']:+.2f}% best={st['best']:+.2f}% open={st['n_open']}")
        if st["done"]:
            worst = min(st["done"], key=lambda r: r["ret"])
            best = max(st["done"], key=lambda r: r["ret"])
            print("  best", best["sym"], hm(best["sig_ms"]), f"{best['ret']:+.2f}%")
            print("  worst", worst["sym"], hm(worst["sig_ms"]), f"{worst['ret']:+.2f}%")
            nov = [r for r in st["done"] if r["sig_ms"] >= int(datetime(2026, 11, 3, tzinfo=TZ).timestamp() * 1000)]
            if nov and len(nov) != len(st["done"]):
                ns = stats(nov)
                print(f"  其中 11-03 之後 n={ns['n']} wr={ns['wr']:.1f}% total={ns['total']:+.2f}% avg={ns['avg']:+.3f}% worst={ns['worst']:+.2f}% dd={ns['dd']:+.2f}%")
    print(f"寫入 {OUT} {OUT.stat().st_size/1e6:.1f}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
