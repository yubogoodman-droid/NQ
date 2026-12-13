#!/usr/bin/env python3
"""回測 7/14/25/60/99/120 微發散站上／跌破 MA200，每一根符合的 K 出一張圖。

    python3 examples/backtest_binance_ma_fan.py
    python3 examples/backtest_binance_ma_fan.py --symbol SOXSUSDT --preset balanced --days 200

進場價是訊號那根收盤。出場見 HTML 裡的規則。未扣手續費與滑價。
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watch_binance_ma_fan import (  # noqa: E402
    PRESETS,
    TZ,
    fetch_klines_range,
    fmt_px,
    iter_signals,
    simulate_trade,
)

MA_COLORS = {
    7: "#f0b90b",
    14: "#4dd0e1",
    25: "#d28cff",
    60: "#42a5f5",
    99: "#7e57c2",
    120: "#66bb6a",
    200: "#ff8a80",
}
REASON_ZH = {"stop": "停損", "be": "保本", "trail": "移動停利", "open": "未平"}


def _cjk():
    from matplotlib import font_manager

    for fp in (
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            name = font_manager.FontProperties(fname=fp).get_name()
            return name
    return None


def chart_bounds(n: int, entry: int, exit_i: int) -> tuple[int, int]:
    left = max(0, entry - 78)
    if exit_i - entry <= 110:
        right = min(n - 1, max(exit_i + 6, entry + 18))
    else:
        right = min(n - 1, entry + 42)
    return left, right


def draw_signal_png(candles, series, sig: dict, trade: dict, path: Path, trade_no: int, symbol: str, interval: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    font = _cjk()
    if font:
        plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

    entry, exit_i = sig["idx"], trade["exit_idx"]
    left, right = chart_bounds(len(candles), entry, exit_i)
    sl = slice(left, right + 1)
    window = candles[sl]
    xs = list(range(len(window)))
    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(10.6, 5.8), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1]}, facecolor="#0c1210",
    )
    for a in (ax, axv):
        a.set_facecolor("#101814")
        a.tick_params(colors="#8aa193", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#2a3a33")

    colors_v = []
    for k, bar in enumerate(window):
        up = bar["c"] >= bar["o"]
        col = "#3dba7a" if up else "#e35d5d"
        ax.vlines(xs[k], bar["l"], bar["h"], color=col, lw=0.7)
        y0, y1 = min(bar["o"], bar["c"]), max(bar["o"], bar["c"])
        if y1 == y0:
            y1 = y0 + max(bar["h"] - bar["l"], 1e-12) * 0.02
        ax.add_patch(Rectangle((xs[k] - 0.35, y0), 0.7, y1 - y0, facecolor=col, edgecolor=col, lw=0.3))
        colors_v.append("#3dba7a99" if up else "#e35d5d99")
    axv.bar(xs, [b["v"] for b in window], width=0.8, color=colors_v, linewidth=0)

    for n, col in MA_COLORS.items():
        seg = series["ma"][n][sl]
        ax.plot(xs, seg, color=col, lw=1.15 if n < 60 else 1.0, label=f"MA{n}")

    ax.axhline(sig["sl"], color="#e35d5d", ls=":", lw=1.0, alpha=0.9)
    ax.axhline(sig["be_trigger"], color="#f0c14b", ls=":", lw=0.9, alpha=0.85)
    ax.axhline(sig["price"], color="#8aa193", ls="--", lw=0.7, alpha=0.55)

    ex = entry - left
    side_col = "#00e676" if sig["side"] == "LONG" else "#ff5252"
    mark = "^" if sig["side"] == "LONG" else "v"
    ax.axvline(ex, color=side_col, ls="--", lw=0.9)
    ax.scatter([ex], [sig["price"]], s=64, color=side_col, marker=mark, zorder=6)
    ax.annotate("訊號", (ex, sig["price"]), textcoords="offset points", xytext=(6, 8), color=side_col, fontsize=8)
    xx = exit_i - left
    if 0 <= xx < len(window) and exit_i != entry:
        won = trade["pnl_pct"] > 0
        ax.scatter([xx], [trade["exit_px"]], s=46, color="#00c805" if won else "#ff5252", marker="x", zorder=6)
        ax.annotate(REASON_ZH.get(trade["reason"], trade["reason"]), (xx, trade["exit_px"]),
                    textcoords="offset points", xytext=(6, -12), color="#e8f0ea", fontsize=8)

    when = datetime.fromtimestamp(sig["ts"] / 1000, TZ)
    sign = "+" if trade["pnl_pct"] >= 0 else ""
    held = "圖內出場" if 0 <= xx < len(window) else f"出場在圖外 {trade['bars']} 根後"
    title = (
        f"#{trade_no}  {symbol} {interval}  {sig['side']}  {when.strftime('%m-%d %H:%M')}  "
        f"{REASON_ZH.get(trade['reason'], trade['reason'])}  {sign}{trade['pnl_pct']:.2f}%  {held}"
    )
    ax.set_title(title, color="#e8f0ea", fontsize=11)
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=7)
    step = max(1, len(xs) // 6)
    ticks = list(range(0, len(xs), step))
    axv.set_xticks(ticks)
    axv.set_xticklabels(
        [datetime.fromtimestamp(window[k]["ts"] / 1000, TZ).strftime("%m-%d %H:%M") for k in ticks],
        color="#8aa193",
    )
    fig.tight_layout(pad=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _stats(rows: list[dict]) -> dict:
    closed = [r for r in rows if r["reason"] != "open"]
    wins = [r for r in closed if r["pnl_pct"] > 0]
    pnls = [r["pnl_pct"] for r in rows]
    gain = sum(p for p in pnls if p > 0)
    loss = -sum(p for p in pnls if p < 0)
    return {
        "n": len(rows),
        "closed": len(closed),
        "wins": len(wins),
        "win_rate": (100.0 * len(wins) / len(closed)) if closed else 0.0,
        "avg": (sum(pnls) / len(pnls)) if pnls else 0.0,
        "total": sum(pnls),
        "pf": (gain / loss) if loss else float("inf") if gain else 0.0,
        "reasons": Counter(r["reason"] for r in rows),
        "longs": sum(1 for r in rows if r["side"] == "LONG"),
        "shorts": sum(1 for r in rows if r["side"] == "SHORT"),
    }


def _one_position(rows: list[dict]) -> list[dict]:
    """冷卻後會推的訊號，而且上一筆還沒出場就不再重疊進場。"""
    taken = []
    busy = -1
    for row in rows:
        if not row["alert"] or row["idx"] <= busy:
            continue
        taken.append(row)
        busy = row["exit_idx"]
    return taken


def _fmt_stats(s: dict) -> str:
    pf = "∞" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    reasons = " · ".join(f"{REASON_ZH.get(k, k)} {v}" for k, v in sorted(s["reasons"].items()))
    return (
        f"n={s['n']} 已平 {s['closed']} 勝率 {s['win_rate']:.1f}% "
        f"平均 {s['avg']:+.2f}% 累計 {s['total']:+.2f}% PF {pf} "
        f"多 {s['longs']} / 空 {s['shorts']} · {reasons}"
    )


def write_html(path: Path, symbol: str, interval: str, preset: str, candles, rows: list[dict], img_names: list[str]) -> Path:
    t0 = datetime.fromtimestamp(candles[0]["ts"] / 1000, TZ)
    t1 = datetime.fromtimestamp(candles[-1]["ts"] / 1000, TZ)
    all_s = _stats(rows)
    alert_rows = [r for r in rows if r["alert"]]
    alert_s = _stats(alert_rows)
    seq = _one_position(rows)
    seq_s = _stats(seq)
    cfg = PRESETS[preset]
    trail = "MA14" if preset == "balanced" else "MA25"
    cards = []
    for i, (row, img) in enumerate(zip(rows, img_names), 1):
        when = datetime.fromtimestamp(row["ts"] / 1000, TZ)
        xt = datetime.fromtimestamp(row["exit_ts"] / 1000, TZ)
        cls = "pnl-win" if row["pnl_pct"] > 0 else ("pnl-flat" if row["pnl_pct"] == 0 else "pnl-loss")
        pushed = "會推播" if row["alert"] else "冷卻略過"
        cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div><span class='trade-no'>#{i} · {escape(row['side'])}</span>"
            f"<span class='trade-time'>{escape(when.strftime('%Y-%m-%d %H:%M'))} → {escape(xt.strftime('%m-%d %H:%M'))}</span></div>"
            f"<div class='card-pnl {cls}'>{row['pnl_pct']:+.2f}%</div>"
            "</header>"
            "<div class='tags'>"
            f"<span class='tag'>{escape(REASON_ZH.get(row['reason'], row['reason']))}</span>"
            f"<span class='tag'>{escape(pushed)}</span>"
            f"<span class='tag'>{row['r_mult']:+.2f}R · {row['bars']} 根</span>"
            "</div>"
            "<pre class='trade-detail'>"
            f"收盤 {fmt_px(row['price'])}  MA200 {fmt_px(row['ma200'])}  乖離 {row['ext200']:.2f}%\n"
            f"帶寬 {row['spread']:.2f}%  量比 {row['vol_ratio']:.2f}x  ATR {row['atr_pct']:.2f}%\n"
            f"停損 {fmt_px(row['sl'])}  +1.5R {fmt_px(row['be_trigger'])}  移動 {row['trail_ma']}\n"
            f"出場 {fmt_px(row['exit_px'])}  {REASON_ZH.get(row['reason'], row['reason'])}"
            "</pre>"
            f"<img src='img/{escape(img)}' alt='#{i} {escape(row['side'])}'/>"
            "</article>"
        )
    body = "".join(cards) or "<div class='empty'>這段沒有符合的 K</div>"
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{escape(symbol)} {escape(interval)} 微發散 MA200 · {escape(preset)}</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,"Noto Sans TC","WenQuanYi Micro Hei",sans-serif}}
.page{{max-width:760px;margin:0 auto;padding:14px 12px 36px}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
h1{{font-size:18px;margin:0 0 6px}} h2{{font-size:15px;margin:16px 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.55}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:18px;margin-top:4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px;margin-bottom:14px}}
.card-header{{display:flex;justify-content:space-between;gap:10px;align-items:flex-start}}
.trade-no{{font-weight:700}} .trade-time{{font-size:12px;color:#8b949e;display:block}}
.card-pnl{{font-weight:700}} .pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.tags{{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}}
.tag{{font-size:11px;padding:3px 8px;border-radius:999px;border:1px solid #30363d;color:#79c0ff}}
.trade-detail{{background:#0d1117;padding:10px;border-radius:10px;font-size:12px;white-space:pre-wrap}}
img{{width:100%;display:block;border-radius:10px;margin-top:8px}}
.empty{{text-align:center;color:#8b949e;padding:40px 12px;border:1px solid #30363d;border-radius:14px}}
.rules{{margin:0;padding-left:1.2em;color:#c9d1d9;font-size:13px;line-height:1.65}}
code{{font-size:12px;background:#0d1117;padding:1px 4px;border-radius:4px}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>{escape(symbol)} {escape(interval)} 微發散站上／跌破 MA200</h1>
<p class="muted">{escape(t0.strftime('%Y-%m-%d %H:%M'))} → {escape(t1.strftime('%Y-%m-%d %H:%M'))}（UTC+8）· 檔位 {escape(preset)} · {len(candles)} 根已收盤 K · 每張圖是一根符合的 K</p>
<h2>規則</h2>
<ol class="rules">
<li>六線 MA7 &gt; MA14 &gt; MA25 &gt; MA60 &gt; MA99 &gt; MA120（空頭相反），收盤在 MA200 對的一側。</li>
<li>總帶寬 {cfg['min_spread']:.1f}%–{cfg['max_spread']:.1f}%，而且比 3 根前寬至少 0.10 個百分點。相鄰兩條至少分開 0.03%。</li>
<li>MA7／14／25／60 這根還在往訊號方向走。近 {cfg['fresh_bars']} 根曾碰到 MA200（多頭低點 ≤ MA200×1.003，空頭高點 ≥ MA200×0.997）。</li>
<li>收盤離 MA200 不超過 {cfg['max_ext200']:.1f}%。近 3 根最大量 ≥ {cfg['min_vol_ratio']:.1f} 倍 20 均量，ATR14/收盤 ≥ {cfg['min_atr_pct']:.2f}%。</li>
<li>前 4 根不是每一根都已經同時滿足六線和 MA200。這根才算剛啟動。</li>
<li>進場價＝這根收盤。停損＝max(0.8% 價, min(2.5% 價, 2×ATR14))。高點碰到 +1.5R 後，下一根起停損改掛進場價。</li>
<li>移動停利看 {trail}：要先收在均線獲利的那一側，之後收盤跌破（多）或站回（空）才出場。同一根先看當時已經生效的停損；跳空穿停損用開盤價出。</li>
<li>同方向 {cfg['cooldown_bars']} 根以內的下一筆，即時監控不會再推。圖仍全部畫出，卡片標「冷卻略過」。</li>
<li>報酬是出場價相對進場收盤的百分比。未扣手續費與滑價。{escape(symbol)} 是 −3 倍放空半導體的合約，做多這張等於看空半導體。</li>
</ol>
<h2>成績</h2>
<p class="muted">每一根符合、各自獨立（可重疊）<br/>{_fmt_stats(all_s)}</p>
<p class="muted">只算冷卻後會推播的<br/>{_fmt_stats(alert_s)}</p>
<p class="muted">會推播、且上一筆沒出場不再重疊<br/>{_fmt_stats(seq_s)}</p>
<div class="cards">
<div class="card">符合<b>{all_s['n']}</b></div>
<div class="card">會推播<b>{alert_s['n']}</b></div>
<div class="card">單筆持倉勝率<b>{seq_s['win_rate']:.1f}%</b></div>
<div class="card">單筆持倉累計<b>{seq_s['total']:+.2f}%</b></div>
</div>
<p class="muted">黃／青／粉／藍／紫／綠／淺紅＝MA7／14／25／60／99／120／200。紅點線＝停損，黃點線＝+1.5R，灰虛線＝進場收盤。三角是訊號 K，叉是出場（在這張圖的範圍裡才畫）。</p>
</section>
{body}
</div></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def write_view(index: Path, branch: str) -> Path:
    repo = Path(__file__).resolve().parents[1]
    rel = index.parent.resolve().relative_to(repo.resolve()).as_posix()
    base = f"https://raw.githubusercontent.com/yubogoodman-droid/NQ/{branch}/{rel}/"
    text = index.read_text(encoding="utf-8").replace("src='img/", f"src='{base}img/")
    out = index.with_name("view.html")
    out.write_text(text, encoding="utf-8")
    return out


def run(symbol: str, interval: str, preset: str, days: int, out_dir: Path, branch: str) -> Path:
    end_ms = int(datetime.now(TZ).timestamp() * 1000)
    start_ms = end_ms - days * 24 * 60 * 60 * 1000
    print(f"下載 {symbol} {interval} 近 {days} 天…", flush=True)
    candles = fetch_klines_range(symbol, interval, start_ms, end_ms)
    if len(candles) < 270:
        raise SystemExit(f"K 線只有 {len(candles)} 根，不夠判斷")
    print(f"已收盤 {len(candles)} 根，開始掃訊號", flush=True)
    series, signals = iter_signals(candles, preset, True, interval)
    print(f"符合 {len(signals)} 根", flush=True)
    rows = []
    for sig in signals:
        trade = simulate_trade(candles, series, sig["idx"], sig)
        rows.append({**sig, **trade})
    img_dir = out_dir / "img"
    names = []
    for i, row in enumerate(rows, 1):
        when = datetime.fromtimestamp(row["ts"] / 1000, TZ)
        name = f"t{i:03d}_{row['side'].lower()}_{when.strftime('%m%d_%H%M')}.png"
        draw_signal_png(candles, series, row, row, img_dir / name, i, symbol, interval)
        names.append(name)
        if i % 10 == 0 or i == len(rows):
            print(f"  圖 {i}/{len(rows)}", flush=True)
    index = write_html(out_dir / "index.html", symbol, interval, preset, candles, rows, names)
    view = write_view(index, branch)
    print(f"符合 {len(rows)} 根，報告 {index}", flush=True)
    print(f"預覽 {view}", flush=True)
    alert_n = sum(1 for r in rows if r["alert"])
    print(f"會推播 {alert_n} · 單筆持倉 {len(_one_position(rows))}", flush=True)
    print(_fmt_stats(_stats(_one_position(rows))), flush=True)
    return index


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="微發散 MA200 回測，每根符合的 K 一張圖")
    p.add_argument("--symbol", default="SOXSUSDT")
    p.add_argument("--interval", default="5m")
    p.add_argument("--preset", choices=sorted(PRESETS), default="balanced")
    p.add_argument("--days", type=int, default=200, help="往回看幾天。SOXS 5m 從 2026-07-16 才有")
    p.add_argument("--out", default="", help="輸出資料夾，預設 docs/binance-ma-fan-<symbol>-<interval>")
    p.add_argument("--branch", default="cursor/binance-ma-fan-alert-1991")
    args = p.parse_args(argv)
    symbol = args.symbol.upper()
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "docs" / f"binance-ma-fan-{symbol.lower()}-{args.interval}"
    run(symbol, args.interval, args.preset, args.days, out, args.branch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
