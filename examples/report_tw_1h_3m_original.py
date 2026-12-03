#!/usr/bin/env python3
"""原本的台股 1h 破底翻（寬鬆版、無濾網）回測 2026-09-03～12-02。只回測、不下單。"""

from __future__ import annotations

import base64
import json
import pickle
import sys
from collections import defaultdict
from datetime import date, timedelta
from html import escape
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tw_1h_reclaim import detect_signals, draw_trade_png, loose_params, simulate, write_view_html  # noqa: E402

CACHE = Path("/tmp/tw1h_cache/cache_1h_sep.pkl")
OUT = Path(__file__).resolve().parents[1] / "docs" / "tw-1h-reclaim-20260903-1202"
LO, HI = date(2026, 9, 3), date(2026, 12, 2)
REASON = {"stop": "停損", "target": "停利 2R", "time": "時間出場", "open": "未平"}
CLOSED = "2026-09-25、09-28、10-09、10-23、10-26"


def load() -> dict:
    raw = pickle.loads(CACHE.read_bytes())
    return {"asof": raw["asof"], "universe": raw["universe"], "data": raw["data"]}


def collect(cache: dict):
    params = loose_params()
    hits = []
    for meta in cache["universe"]:
        df = cache["data"].get(meta["symbol"])
        if df is None or len(df) < 40:
            continue
        for trade in simulate(df, detect_signals(df, params), params):
            ts = df.index[trade.entry_idx]
            if LO <= ts.date() <= HI:
                risk = trade.entry_price - trade.stop_price
                hits.append(
                    {
                        "row": meta,
                        "df": df,
                        "trade": trade,
                        "r": (trade.pnl_points / risk) if risk else 0.0,
                    }
                )
    hits.sort(key=lambda h: h["df"].index[h["trade"].entry_idx])
    return hits


def max_dd(values) -> float:
    eq = peak = dd = 0.0
    for v in values:
        eq += v
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return dd


def month_rows(hits) -> list[dict]:
    buckets: dict[str, list] = defaultdict(list)
    for h in hits:
        buckets[h["df"].index[h["trade"].entry_idx].strftime("%Y-%m")].append(h)
    out = []
    for key in sorted(buckets):
        xs = buckets[key]
        pct = sum(h["trade"].pnl_pct for h in xs)
        rr = sum(h["r"] for h in xs)
        wins = sum(1 for h in xs if h["trade"].pnl_pct > 0)
        out.append(
            {
                "month": key,
                "n": len(xs),
                "win_rate": 100.0 * wins / len(xs),
                "total_pct": pct,
                "total_r": rr,
                "avg_pct": pct / len(xs),
            }
        )
    return out


def week_rows(hits) -> list[dict]:
    buckets: dict[date, list] = defaultdict(list)
    for h in hits:
        d = h["df"].index[h["trade"].entry_idx].date()
        buckets[d - timedelta(days=d.weekday())].append(h)
    out = []
    for monday in sorted(buckets):
        xs = buckets[monday]
        pct = sum(h["trade"].pnl_pct for h in xs)
        rr = sum(h["r"] for h in xs)
        wins = sum(1 for h in xs if h["trade"].pnl_pct > 0)
        stops = sum(1 for h in xs if h["trade"].exit_reason == "stop")
        out.append(
            {
                "monday": monday.isoformat(),
                "n": len(xs),
                "win_rate": 100.0 * wins / len(xs),
                "total_pct": pct,
                "total_r": rr,
                "stops": stops,
            }
        )
    return out


def draw_equity(path: Path, hits) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tw_1h_reclaim import _setup_cjk

    _setup_cjk()
    ordered = sorted(hits, key=lambda h: h["df"].index[h["trade"].exit_idx])
    xs = [h["df"].index[h["trade"].exit_idx] for h in ordered]
    pct, rs = [], []
    sp = sr = 0.0
    for h in ordered:
        sp += h["trade"].pnl_pct * 100
        sr += h["r"]
        pct.append(sp)
        rs.append(sr)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11.2, 6.4), sharex=True, facecolor="#0c1210")
    for a in (ax, ax2):
        a.set_facecolor("#101814")
        a.tick_params(colors="#8aa193", labelsize=8)
        for spn in a.spines.values():
            spn.set_color("#2a3a33")
        a.axhline(0, color="#2a3a33", lw=0.8)
    ax.plot(xs, pct, color="#f0c14b", lw=1.5)
    ax.set_ylabel("各筆 % 相加", color="#8aa193")
    ax.set_title("2026-09-03～12-02 原規則 · 依出場時間累加（未扣費稅，多筆同時持有）", color="#e8f0ea", fontsize=12)
    ax2.plot(xs, rs, color="#79c0ff", lw=1.5)
    ax2.set_ylabel("累積 R", color="#8aa193")
    ax2.set_title("同一批交易換成 R（停損 = −1R，停利 = +2R）", color="#e8f0ea", fontsize=12)
    fig.tight_layout(pad=0.55)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def cards(hits, img_dir: Path) -> str:
    import tw_1h_reclaim as tw

    setup, ready = tw._setup_cjk, {"ok": False}

    def once() -> None:
        if not ready["ok"]:
            setup()
            ready["ok"] = True

    tw._setup_cjk = once  # type: ignore[method-assign]
    out = []
    for i, h in enumerate(hits, 1):
        t = h["trade"]
        df = h["df"]
        row = h["row"]
        et = df.index[t.entry_idx]
        name = f"t{i:03d}_{row['code']}_{et.strftime('%m%d_%H%M')}.png"
        draw_trade_png(df, t, img_dir / name, i, title_extra=f"{row['code']} {row['name']}")
        klass = "pnl-win" if t.pnl_pct > 0 else "pnl-loss"
        xt = df.index[t.exit_idx]
        out.append(
            "<article class='trade-card'><header class='card-header'>"
            f"<span>#{i} · {escape(row['code'])} {escape(row['name'])} · 做多</span>"
            f"<span class='{klass}'>{t.pnl_pct * 100:+.2f}% · {h['r']:+.2f}R</span></header>"
            f"<p class='muted'>{et.strftime('%m-%d %H:%M')} 進 {t.entry_price:.2f} → "
            f"{xt.strftime('%m-%d %H:%M')} {escape(REASON.get(t.exit_reason, t.exit_reason))} {t.exit_price:.2f} · "
            f"停損 {t.stop_price:.2f} · 目標 {t.target_price:.2f}</p>"
            f"<img src='img/{name}' alt='{escape(row['code'])}'/></article>"
        )
        if i % 50 == 0:
            print(f"charts {i}/{len(hits)}", flush=True)
    return "".join(out)


def main() -> int:
    if not CACHE.exists():
        print(f"missing {CACHE}", file=sys.stderr)
        return 1
    cache = load()
    hits = collect(cache)
    ordered = sorted(hits, key=lambda h: h["df"].index[h["trade"].exit_idx])
    pcts = [h["trade"].pnl_pct for h in hits]
    rs = [h["r"] for h in hits]
    n = len(hits)
    wins = sum(1 for p in pcts if p > 0)
    months = month_rows(hits)
    weeks = week_rows(hits)
    out = OUT
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    draw_equity(img / "equity.png", hits)
    uri = "data:image/png;base64," + base64.b64encode((img / "equity.png").read_bytes()).decode("ascii")

    list_rows = []
    dump = []
    for i, h in enumerate(hits, 1):
        t = h["trade"]
        df = h["df"]
        et = df.index[t.entry_idx]
        xt = df.index[t.exit_idx]
        klass = "pnl-win" if t.pnl_pct > 0 else "pnl-loss"
        list_rows.append(
            f"<tr><td>{i}</td><td>{escape(h['row']['code'])} {escape(h['row']['name'])}</td>"
            f"<td>做多</td><td>{et.strftime('%m-%d %H:%M')}</td><td>{t.entry_price:.2f}</td>"
            f"<td>{xt.strftime('%m-%d %H:%M')}</td><td>{t.exit_price:.2f}</td>"
            f"<td>{escape(REASON.get(t.exit_reason, t.exit_reason))}</td>"
            f"<td class='{klass}'>{t.pnl_pct * 100:+.2f}%</td><td class='{klass}'>{h['r']:+.2f}R</td></tr>"
        )
        dump.append(
            {
                "no": i,
                "code": h["row"]["code"],
                "name": h["row"]["name"],
                "side": "long",
                "entry_time": et.isoformat(),
                "exit_time": xt.isoformat(),
                "entry": t.entry_price,
                "exit": t.exit_price,
                "stop": t.stop_price,
                "target": t.target_price,
                "pnl_pct": t.pnl_pct,
                "r": h["r"],
                "reason": t.exit_reason,
            }
        )
    month_html = "".join(
        f"<tr><td>{m['month']}</td><td>{m['n']}</td><td>{m['win_rate']:.1f}%</td>"
        f"<td class='{'pnl-win' if m['total_pct']>=0 else 'pnl-loss'}'>{m['total_pct']*100:+.1f}%</td>"
        f"<td class='{'pnl-win' if m['total_r']>=0 else 'pnl-loss'}'>{m['total_r']:+.2f}R</td>"
        f"<td>{m['avg_pct']*100:+.2f}%</td></tr>"
        for m in months
    )
    summary = {
        "n": n,
        "win_rate": 100.0 * wins / n if n else 0,
        "total_pct": sum(pcts),
        "total_r": sum(rs),
        "avg_pct": sum(pcts) / n if n else 0,
        "avg_r": sum(rs) / n if n else 0,
        "worst_pct": min(pcts) if pcts else 0,
        "best_pct": max(pcts) if pcts else 0,
        "max_dd_pct": max_dd(h["trade"].pnl_pct for h in ordered),
        "max_dd_r": max_dd(h["r"] for h in ordered),
        "open": sum(1 for h in hits if h["trade"].exit_reason == "open"),
        "reasons": {
            k: sum(1 for h in hits if h["trade"].exit_reason == k)
            for k in ("stop", "target", "time", "open")
        },
        "asof": cache["asof"],
        "universe": len(cache["universe"]),
        "months": months,
        "weeks": weeks,
        "closed_weekdays": CLOSED,
    }
    asof = cache["asof"]
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>台股 1h 破底翻 · 2026-09-03～12-02</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,"Noto Sans TC",sans-serif}}
.page{{max-width:860px;margin:0 auto;padding:14px 12px 48px}}
section{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
h1{{font-size:19px;margin:0 0 8px}} h2{{font-size:16px;margin:0 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.65}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{border-bottom:1px solid #21262d;padding:5px 4px;text-align:right;white-space:nowrap}}
th:nth-child(2),td:nth-child(2),th:nth-child(3),td:nth-child(3){{text-align:left}}
th{{color:#8b949e;font-weight:500}}
.pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}}
img{{width:100%;border-radius:10px;display:block}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:12px;margin-bottom:12px}}
.card-header{{display:flex;justify-content:space-between;gap:8px;font-weight:700}}
ol{{margin:6px 0 0;padding-left:1.2em}} li{{margin:0 0 6px}}
</style></head><body><div class="page">
<section>
<h1>台股 1h 破底翻 · 2026-09-03～12-02</h1>
<p class="muted">只回測、不下單。規則和 2026-11-03～12-02 那份一個月回測相同：寬鬆版，沒有日線濾網、沒有改 1R、也沒有要求在均線下待滿 21 根。報酬未扣手續費與稅。總報酬是各筆損益相加，多筆會同時持有，不是單一資金的複利曲線。</p>
<p class="muted">資料：Yahoo 60 分 K，<code>includePrePost=false</code>，再只留 09:00–13:30，並去掉 13:30、成交量 0 的收盤列。實際 K 線從 2025-12-04 放到 2026-12-03 13:00（前面用來算均線和找波段）。進場只統計 2026-09-03～12-02；還沒出場的單可以用 12/03 的一般盤 K 繼續判斷停損、停利和時間出場。這段平日裡 {CLOSED} 全市場都沒有 K，當成休市。宇宙是 {asof[:4]}-{asof[4:6]}-{asof[6:]} 成交額前 400 再刪股價 ≥ 1000，留下 {len(cache['universe'])} 檔。一個月那份用的是 2026-11-02 的名單，所以 11 月的筆數不會和那份完全一樣。</p>
</section>
<section>
<h2>觸發規則</h2>
<ol class="muted">
<li>時間框架：1 小時 K。時間戳是開盤。盤中只留 09:00、10:00、11:00、12:00、13:00 五根（13:00 這根收到 13:30）。</li>
<li>標的：上市櫃四碼普通股。基準日成交額先取前 400，刪掉收盤價 ≥ 1000，留成交額前 200。只做多。</li>
<li>均線：收盤 SMA 5 / 10 / 20。</li>
<li>開始一波：前一根收盤 ≥ MA20，這一根收盤 &lt; MA20。</li>
<li>在下面：從跌破那根起，收盤 ≤ MA20 要滿 6～36 根。中間不准假站上（收盤 &gt; MA20 就算失敗）。</li>
<li>深度：相對這段過程裡最高的 MA20，最低價深度 ≥ 3.5%。</li>
<li>破底：最低點要低於它前面 16 根的最低價。</li>
<li>成波：之後再出現一根收盤 &gt; MA20。破底和站回不能是同一根。</li>
<li>進場：破底之後 36 根內，第一根同時收盤 &gt; MA5、MA10、MA20，而且相對破底低點至少彈 3%。不要求 MA5&gt;MA10&gt;MA20。進場價 = 該根收盤。</li>
<li>停損：破底低點。若進場價不高於停損，改成進場價的 99%。</li>
<li>停利：進場價 + 2 ×（進場價 − 停損）。之後每一根先看最低價有沒有碰到停損，再看最高價有沒有碰到目標。</li>
<li>時間出場：進場後第 20 根收盤。資料在 20 根前結束就標未平，出場價用最後一根收盤。</li>
</ol>
</section>
<section>
<h2>結果</h2>
<p class="muted">筆數 {n}（未平 {summary['open']}）· 勝率 {summary['win_rate']:.1f}% · 總報酬 {summary['total_pct']*100:+.1f}% · 總 R {summary['total_r']:+.2f}R · 平均每筆 {summary['avg_pct']*100:+.2f}% / {summary['avg_r']:+.3f}R · 最大單筆虧損 {summary['worst_pct']*100:.2f}% · 最大回撤 {summary['max_dd_pct']*100:.1f} 個百分點（{summary['max_dd_r']:+.2f}R）。出場：時間 {summary['reasons']['time']} · 停損 {summary['reasons']['stop']} · 2R {summary['reasons']['target']} · 未平 {summary['reasons']['open']}。</p>
<p class="muted">對照一個月（2026-11-03～12-02、11/02 名單）：347 筆、勝率 51.0%、各筆相加 +337.6%、合計 +10.02R、平均 +0.97%、最大回撤 −388.5 個百分點。三個月把 10 月整段納進來之後轉負。</p>
<img src='{uri}' alt='累積報酬與累積 R'/>
<h2>分月</h2>
<table><tr><th>月</th><th>筆數</th><th>勝率</th><th>合計 %</th><th>合計 R</th><th>平均</th></tr>
{month_html}
</table>
<div style="overflow-x:auto;margin-top:14px"><table>
<tr><th>#</th><th>標的</th><th>方向</th><th>進場</th><th>進場價</th><th>出場</th><th>出場價</th><th>原因</th><th>損益</th><th>R</th></tr>
{''.join(list_rows)}
</table></div>
</section>
<section><h2>每一筆 K 線</h2>
<p class="muted">綠三角進場、黃叉出場、黃／藍／粉是 MA5／10／20、粉點是破底、紅虛線停損、綠虛線 2R。</p></section>
{cards(hits, img)}
</div></body></html>
"""
    index = out / "index.html"
    index.write_text(html, encoding="utf-8")
    write_view_html(index)
    (out / "summary.json").write_text(
        json.dumps({"summary": summary, "trades": dump}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({k: summary[k] for k in summary if k != "weeks"}, ensure_ascii=False, indent=2))
    print("html", index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
