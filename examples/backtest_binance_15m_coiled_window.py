#!/usr/bin/env python3
"""用既有「底部七線黏帶 · 倍量穿 MA200」標準版，回測指定進場窗口。只讀 K 線，不下單、不推播。

進場沿用 watch_binance_15m_coiled_breakout.py 的 standard 模式與第二拍出場：
  第二拍確認收盤進場、觸價硬停損、+1.2R 後停損移到保本、收盤跌破 MA99 出場、最長 72 小時。

用法：
  python3 examples/backtest_binance_15m_coiled_window.py \
    --entry-from "2026-11-03 00:00" --entry-to "2026-12-02 23:59" \
    --html docs/binance-15m-coiled-20261103-1202/view.html
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timedelta
from html import escape
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WATCHER = REPO / "examples" / "watch_binance_15m_coiled_breakout.py"


def load_watcher():
    spec = importlib.util.spec_from_file_location("binance_15m_coiled_breakout", WATCHER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"無法載入 {WATCHER}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_taipei(text: str, tz) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=tz)


def reason_label(reason: str, *, marked: bool) -> str:
    if marked:
        return "尚未出場，以最後已收盤 K 結算"
    return {
        "stop": "觸價停損",
        "be": "保本出場",
        "trail_m99": "收盤跌破 MA99",
        "time": "持有滿 72 小時",
    }.get(reason, reason)


def is_marked_to_market(trade, n_bars: int, max_hold_bars: int) -> bool:
    return (
        trade.exit_reason == "time"
        and trade.exit_idx >= n_bars - 1
        and (trade.exit_idx - trade.entry_idx) < max_hold_bars
    )


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {
            "count": 0,
            "wins": 0,
            "losses": 0,
            "flats": 0,
            "win_rate": 0.0,
            "total_pct": 0.0,
            "total_r": 0.0,
            "avg_pct": 0.0,
            "avg_r": 0.0,
            "worst_pct": 0.0,
            "worst_r": 0.0,
            "best_pct": 0.0,
            "max_dd_pct": 0.0,
        }
    pnls = [r["pnl_pct"] for r in rows]
    rs = [r["r_multiple"] for r in rows]
    wins = sum(1 for p in pnls if p > 0)
    losses = sum(1 for p in pnls if p < 0)
    flats = len(pnls) - wins - losses
    eq = peak = max_dd = 0.0
    for row in sorted(rows, key=lambda r: (r["exit_time"], r["symbol"])):
        eq += row["pnl_pct"]
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
    return {
        "count": len(rows),
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "win_rate": wins / len(rows) * 100.0,
        "total_pct": float(sum(pnls)),
        "total_r": float(sum(rs)),
        "avg_pct": float(np.mean(pnls)),
        "avg_r": float(np.mean(rs)),
        "worst_pct": float(min(pnls)),
        "worst_r": float(min(rs)),
        "best_pct": float(max(pnls)),
        "max_dd_pct": float(max_dd),
    }


def write_report(path: Path, *, meta: dict, rows: list[dict], branch: str) -> None:
    out_dir = path.resolve().parent
    img_dir = out_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):
        old.unlink()

    cards_rel: list[str] = []
    cards_raw: list[str] = []
    table: list[str] = []
    hits: list[dict] = []
    raw_root = (
        "https://raw.githubusercontent.com/yubogoodman-droid/NQ/"
        f"{branch}/docs/{out_dir.name}/img/"
    )
    for i, row in enumerate(rows, 1):
        img_name = f"t{i:02d}_{row['symbol']}_{row['entry_time'].replace('-', '').replace(':', '').replace(' ', '_')[4:]}.png"
        img_path = img_dir / img_name
        row["draw"](str(img_path), i)
        cls = "pnl-win" if row["pnl_pct"] > 0 else ("pnl-loss" if row["pnl_pct"] < 0 else "pnl-flat")
        head = (
            f"<article class='trade-card' id='t-{i}'>"
            "<header class='card-header'>"
            f"<div><span class='trade-no'>#{i} · {escape(row['symbol'])} · 做多</span>"
            f"<span class='trade-time'>進場 {escape(row['entry_time'])} → 出場 {escape(row['exit_time'])}"
            f"（{escape(row['reason_zh'])}，持倉 {row['hold_h']:.1f} 小時）</span></div>"
            f"<div class='card-pnl {cls}'>{row['pnl_pct']:+.2f}% · {row['r_multiple']:+.2f}R</div>"
            "</header>"
            f"<pre class='trade-detail'>進場 {row['entry_price']:.8g}    出場 {row['exit_price']:.8g}    "
            f"停損 {row['stop_price']:.8g}（風險 {row['risk_pct']:.2f}%）\n"
            f"第一拍突破 {escape(row['breakout_time'])} @ {row['breakout_close']:.8g}</pre>"
        )
        cards_rel.append(head + f"<img src='img/{img_name}' alt='{escape(row['symbol'])}'/></article>")
        cards_raw.append(head + f"<img src='{raw_root}{img_name}' alt='{escape(row['symbol'])}'/></article>")
        table.append(
            "<tr>"
            f"<td>{i}</td><td><a href='#t-{i}'>{escape(row['symbol'])}</a></td><td>做多</td>"
            f"<td>{escape(row['entry_time'])}</td><td>{row['entry_price']:.8g}</td>"
            f"<td>{escape(row['exit_time'])}</td><td>{row['exit_price']:.8g}</td>"
            f"<td class='{cls}'>{row['pnl_pct']:+.2f}%</td>"
            f"<td class='{cls}'>{row['r_multiple']:+.2f}R</td>"
            f"<td>{escape(row['reason_zh'])}</td></tr>"
        )
        hits.append({k: v for k, v in row.items() if k != "draw"})

    st = meta["stats"]
    st_roll = meta["roll_stats"]
    empty = "<p class='muted'>這個窗口沒有第二拍進場。</p>" if not rows else ""
    body = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>幣安 15m 黏帶突破 · {escape(meta['entry_from'])}～{escape(meta['entry_to'][:10])} 回測</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,"Noto Sans TC",sans-serif}}
.page{{max-width:980px;margin:0 auto;padding:16px 14px 48px}}
h1{{font-size:20px;margin:0 0 8px}} h2{{font-size:16px;color:#79c0ff;margin:22px 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.65}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin:12px 0}}
.cards{{display:flex;gap:8px;flex-wrap:wrap}}
.cards div{{background:#0d1117;border:1px solid #21262d;border-radius:10px;padding:8px 12px;min-width:120px;flex:1}}
.cards span{{display:block;color:#8b949e;font-size:12px}} .cards b{{font-size:18px}}
ol{{color:#c9d1d9;font-size:13px;line-height:1.7}} code{{background:#0d1117;padding:1px 4px;border-radius:4px}}
table{{width:100%;border-collapse:collapse;font-size:12px;background:#0d1117}}
th,td{{padding:7px 8px;border-bottom:1px solid #21262d;text-align:left;white-space:nowrap}}
th{{color:#8b949e;background:#161b22}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:12px;margin:12px 0}}
.card-header{{display:flex;justify-content:space-between;gap:12px}}
.trade-no{{font-weight:700}} .trade-time{{display:block;color:#8b949e;font-size:12px;margin-top:3px}}
.trade-detail{{background:#0d1117;border:1px solid #21262d;border-radius:8px;padding:8px 10px;font-size:12px;white-space:pre-wrap}}
img{{width:100%;border-radius:10px;display:block;margin-top:8px;background:#fff}}
.pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.note{{color:#f0c14b;font-size:12px}}
</style></head><body><div class="page">
<h1>幣安 15m「底部七線黏帶 · 倍量穿 MA200」區間回測</h1>
<p class="muted">只讀幣安 USDⓈ-M 永續 K 線，沒有下單、沒有推播。進場窗口 {escape(meta['entry_from'])}～{escape(meta['entry_to'])}（台北時間）。資料實際收到最後一根已收盤 15m：{escape(meta['data_end'])}。產出 {escape(meta['generated'])}。</p>
<div class="cards">
<div><span>交易筆數</span><b>{st['count']}</b></div>
<div><span>勝率</span><b>{st['win_rate']:.1f}%（{st['wins']}勝{st['losses']}敗）</b></div>
<div><span>總報酬 / 總 R</span><b class="{'pnl-win' if st['total_pct']>0 else 'pnl-loss'}">{st['total_pct']:+.2f}% / {st['total_r']:+.2f}R</b></div>
<div><span>平均每筆</span><b>{st['avg_pct']:+.2f}% / {st['avg_r']:+.2f}R</b></div>
<div><span>最大單筆虧損</span><b class="pnl-loss">{st['worst_pct']:+.2f}%</b></div>
<div><span>最大回撤</span><b class="pnl-loss">-{st['max_dd_pct']:.2f} 個百分點</b></div>
</div>
<p class="note">總報酬是每筆獨立 1 倍本金的損益加總，可同時抱多檔。最大回撤是依出場時間把這些損益累加後的峰谷落差。若同一時間只留一筆，這段會執行 {st_roll['count']} 筆、加總 {st_roll['total_pct']:+.2f}%、回撤 -{st_roll['max_dd_pct']:.2f} 個百分點。</p>

<h2>1. 觸發規則</h2>
<div class="card"><ol>
<li><b>時間框架</b>：幣安 USDⓈ-M 永續 15 分鐘。這不是台股，24 小時都算，不套用 09:00–13:30。</li>
<li><b>標的</b>：狀態 TRADING 的 USDT <code>PERPETUAL</code>，24h 成交額 ≥ {meta['min_qv']/1e6:.0f}M USDT，並保留 ESPORTSUSDT。排除 <code>TRADIFI_PERPETUAL</code>。本次池內 {meta['universe_n']} 檔，成功讀到 {meta['loaded_n']} 檔。</li>
<li><b>第一拍</b>：突破前至少 35 根收在 MA200 下；前 8 根內 MA7/14/25/30/60/99/120 帶寬 ≤ 1.80%，MA60/99/120 帶寬 ≤ 1.20%；MA60 近 16 根斜率 ≥ 0%，MA200 斜率 ≥ -0.60%；MA200 與長均簇空間 0.40%～3.20%；前 12 根至少 8 根在 MA60 上；至少連 2 紅、近 4 根漲幅 ≥ 1.80%；當根從 MA200 下收上，漲幅 ≥ 0.80%、實體 ≥ 55%、上影 ≤ 24%、離 MA200 0.10%～3.50%、量 ≥ 20 根均量 × 2 且 ≥ 前 12 根最大量 × 1.25。MA7 &gt; MA14 &gt; MA25，MA7 穿出長均簇頂，MA25 可以還在簇內。</li>
<li><b>進場</b>：只在第二拍進場。突破後 1～3 根內，收盤仍在 MA200 上、確認棒收紅且收盤高於突破收盤、上影 ≤ 30%、離 MA200 ≥ 2.20%、量 ≥ 2 倍 20 根均量，並站上 15m MA240（1H MA60）。以該根收盤價做多。</li>
<li><b>停損</b>：進場當下掛在 <code>min(長均簇下緣, 突破當根含前 3 根最低價)</code>。之後若最低價碰到停損，成交在 <code>min(該根開盤, 停損價)</code>。</li>
<li><b>停利</b>：最高價先到進場價 + 1.2R 後，停損上移到進場價；之後 15m 收盤跌破 MA99 就出場。</li>
<li><b>時間出場</b>：最長 288 根（72 小時），以當時收盤出場。資料截止時還沒碰到停損、均線或 72 小時的單，用最後一根已收盤價結算，並標成尚未出場。</li>
</ol></div>

<h2>2. 逐筆交易</h2>
<p class="muted">{empty}每筆都是做多。R 用該筆進場到初始停損的距離。</p>
<div style="overflow-x:auto"><table><thead><tr>
<th>#</th><th>標的</th><th>方向</th><th>進場時間</th><th>進場價</th><th>出場時間</th><th>出場價</th><th>損益</th><th>R</th><th>出場原因</th>
</tr></thead><tbody>{''.join(table)}</tbody></table></div>
<p class="muted">單倉（新訊號若上一筆還沒出場就跳過）實際進出：{escape(meta['roll_note'])}</p>

<h2>3. K 線</h2>
<p class="muted">綠虛線與 ▲ 是進場，× 是出場，紅色水平點線是初始停損。黑圈是第一拍黏帶突破區。</p>
__CARDS__
<p class="note">{escape(meta['conclusion'])}</p>
</div></body></html>
"""
    (out_dir / "pages.html").write_text(body.replace("__CARDS__", "\n".join(cards_rel)), encoding="utf-8")
    path.write_text(body.replace("__CARDS__", "\n".join(cards_raw)), encoding="utf-8")
    (out_dir / "hits.json").write_text(json.dumps({"meta": meta, "trades": hits}, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    w = load_watcher()
    p = argparse.ArgumentParser(description="既有 15m 黏帶突破策略的區間回測（不下單）")
    p.add_argument("--entry-from", required=True, help="進場窗口起（台北時間 YYYY-mm-dd HH:MM，含）")
    p.add_argument("--entry-to", required=True, help="進場窗口迄（台北時間 YYYY-mm-dd HH:MM，含）")
    p.add_argument("--html", required=True, help="view.html 輸出路徑")
    p.add_argument("--min-qv", type=float, default=5_000_000)
    args = p.parse_args()

    entry_from = parse_taipei(args.entry_from, w.TZ)
    entry_to = parse_taipei(args.entry_to, w.TZ)
    if entry_to < entry_from:
        raise SystemExit("entry-to 早於 entry-from")
    warmup_start = entry_from - timedelta(days=12)
    days = max(20, int((datetime.now(w.TZ) - warmup_start).total_seconds() / 86400) + 1)
    params = w.params_for_mode("standard")
    syms = w.universe(args.min_qv, include_tradfi=False)
    print(f"回測 {len(syms)} 檔原生加密永續，抓近 {days} 天（含暖機），不下單。", flush=True)

    from concurrent.futures import ThreadPoolExecutor

    def _one(sym: str):
        raw = w.fetch_klines_days(sym, days=days, use_cache=True)
        if raw is None:
            return sym, None
        d = w.compute_indicators(raw)
        sigs = w.detect_signals(d, symbol=sym, params=params)
        trades = w.simulate_trades(
            d, sigs, stage="follow", trail_ma="m99", arm_r=1.2, max_hold_bars=288,
            hard_stop=True, breakeven_at_arm=True,
        )
        return sym, (d, sigs, trades)

    loaded = 0
    failed: list[str] = []
    late: list[str] = []
    data_end_ms = 0
    data_start_ms = None
    rows: list[dict] = []
    with ThreadPoolExecutor(6) as ex:
        for sym, payload in ex.map(_one, syms):
            if payload is None:
                failed.append(sym)
                continue
            d, sigs, trades = payload
            loaded += 1
            first_ms = int(d["t"][0])
            last_ms = int(d["t"][-1])
            data_end_ms = max(data_end_ms, last_ms)
            data_start_ms = first_ms if data_start_ms is None else min(data_start_ms, first_ms)
            if first_ms > int(entry_from.timestamp() * 1000):
                late.append(sym)
            by_entry = {t.entry_idx: t for t in trades}
            for sig in sigs:
                if sig.follow_idx is None:
                    continue
                trade = by_entry.get(sig.follow_idx)
                if trade is None or not (args.entry_from <= trade.entry_time <= args.entry_to):
                    continue
                marked = is_marked_to_market(trade, len(d["c"]), 288)
                risk = max(trade.risk_pct, 1e-9)
                hold_h = (trade.exit_idx - trade.entry_idx) * 0.25
                label = reason_label(trade.exit_reason, marked=marked)

                def _draw(path: str, number: int, d=d, sig=sig, trade=trade):
                    w.draw_chart(sig.symbol, d, sig, path, trade=trade, trade_no=number)

                rows.append(
                    {
                        "symbol": sym,
                        "direction": "做多",
                        "breakout_time": sig.breakout_time,
                        "breakout_close": sig.breakout_close,
                        "entry_time": trade.entry_time,
                        "entry_price": trade.entry_price,
                        "exit_time": trade.exit_time,
                        "exit_price": trade.exit_price,
                        "stop_price": trade.stop_price,
                        "risk_pct": trade.risk_pct,
                        "pnl_pct": trade.pnl_pct,
                        "r_multiple": trade.pnl_pct / risk,
                        "exit_reason": trade.exit_reason,
                        "reason_zh": label,
                        "marked_to_market": marked,
                        "hold_h": hold_h,
                        "draw": _draw,
                    }
                )
            print(f"  {sym} 讀到 {len(d['c'])} 根，窗口進場 {sum(1 for r in rows if r['symbol']==sym)}", flush=True)

    rows.sort(key=lambda r: (r["entry_time"], r["symbol"]))
    stats = summarize(rows)
    taken: list[dict] = []
    open_until = ""
    skipped: list[str] = []
    for row in rows:
        if open_until and row["entry_time"] < open_until:
            skipped.append(f"{row['symbol']} {row['entry_time']}")
            continue
        taken.append(row)
        open_until = row["exit_time"]
    roll_stats = summarize(taken)
    roll_note = "、".join(f"{r['symbol']} {r['entry_time']} → {r['exit_time']} {r['pnl_pct']:+.2f}%" for r in taken) or "無"
    if skipped:
        roll_note += "。跳過：" + "、".join(skipped)

    losers = sorted(rows, key=lambda r: r["pnl_pct"])
    if not rows:
        span_days = (entry_to - entry_from).total_seconds() / 86400
        span_name = "這三個月" if span_days >= 80 else ("這一個月" if span_days >= 25 else "這個區間")
        conclusion = f"{span_name}沒有觸發第二拍進場，沒有交易、也沒有虧損。"
    else:
        span_days = (entry_to - entry_from).total_seconds() / 86400
        span_name = "這三個月" if span_days >= 80 else ("這一個月" if span_days >= 25 else "這個區間")
        loss_bits = "、".join(f"{r['symbol']} {r['pnl_pct']:+.2f}%（{r['reason_zh']}）" for r in losers if r["pnl_pct"] < 0)
        conclusion = (
            f"{span_name}{'是正期望' if stats['total_pct'] > 0 else '是虧的'}："
            f"{stats['count']} 筆加總 {stats['total_pct']:+.2f}%（{stats['total_r']:+.2f}R），"
            f"勝率 {stats['win_rate']:.1f}%。"
            + (f"虧損來自 {loss_bits}。" if loss_bits else "沒有虧損單。")
        )
    data_end = w.hm(data_end_ms) if data_end_ms else "無資料"
    data_start = w.hm(data_start_ms) if data_start_ms else "無資料"
    meta = {
        "entry_from": args.entry_from,
        "entry_to": args.entry_to,
        "generated": datetime.now(w.TZ).strftime("%Y-%m-%d %H:%M"),
        "data_start": data_start,
        "data_end": data_end,
        "fetch_days": days,
        "min_qv": args.min_qv,
        "universe_n": len(syms),
        "loaded_n": loaded,
        "failed_n": len(failed),
        "failed": failed,
        "late_listing_n": len(late),
        "stats": stats,
        "roll_stats": roll_stats,
        "roll_note": roll_note,
        "conclusion": conclusion,
        "orders": 0,
    }
    branch = w._git_branch()
    write_report(Path(args.html), meta=meta, rows=rows, branch=branch)
    print(json.dumps({k: v for k, v in meta.items() if k != "failed"}, ensure_ascii=False, indent=2))
    print(f"失敗 {len(failed)} 檔，上市晚於窗口起點 {len(late)} 檔。報告：{args.html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
