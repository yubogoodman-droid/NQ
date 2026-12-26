#!/usr/bin/env python3
"""台股假跌破：最近可取得的 1 分 K（2026-12-15～12-24）回測，並把每筆畫成 K 線。"""

from __future__ import annotations

import html
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.chart_spring_top50 import save_png
from examples.report_spring_month_html import (
    LIMIT,
    MAX_BARS_HOLD,
    MAX_PRICE,
    SPEC,
    _exit_cls,
    _exit_zh,
    _fmt_px,
    _img_data,
    _local,
    _max_drawdown,
    _regular_session,
    _trade_window,
)
from examples.scan_tw_top50_spring import (
    _filter_max_price,
    fetch_top_turnover,
    fetch_yahoo_1m,
    tw_tick_size,
)
from nq.backtest import run_backtest
from nq.spring_report import add_mas
from nq.strategy import FakeBreakdownStrategy

DAYS = [
    "20261215",
    "20261216",
    "20261217",
    "20261218",
    "20261221",
    "20261222",
    "20261223",
    "20261224",
]
YAHOO_RANGE = "8d"
VIEW_DIR = Path("docs/spring/recent_20261215_1224")
HTML_PATH = VIEW_DIR / "index.html"
PNG_DIR = Path("output/spring_charts/recent_20261215_1224")


def _iso(ymd: str) -> str:
    return f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"


def build_html(*, covered_iso: list[str], scanned: int, missing: int, trades: list[dict], gallery: list[dict]) -> str:
    n = len(trades)
    ordered = sorted(trades, key=lambda t: (t["exit_dt"], t["entry_dt"], t["code"]))
    wins = [t for t in trades if t["pnl"] > 0]
    flats = [t for t in trades if t["pnl"] == 0]
    win_rate = (len(wins) / n) if n else 0.0
    total_pnl = sum(t["pnl"] for t in trades)
    total_r = sum(t["r"] for t in trades)
    avg_pnl = total_pnl / n if n else 0.0
    avg_r = total_r / n if n else 0.0
    rets = [t["ret"] for t in trades]
    avg_ret = sum(rets) / n if n else 0.0
    med_ret = float(statistics.median(rets)) if rets else 0.0
    dd_pts = _max_drawdown([t["pnl"] for t in ordered]) if ordered else 0.0
    dd_r = _max_drawdown([t["r"] for t in ordered]) if ordered else 0.0
    worst = min(trades, key=lambda t: t["pnl"]) if trades else None
    worst_txt = "—"
    if worst:
        worst_txt = (
            f"{worst['date']} {worst['time']} {worst['code']} {worst['name']} "
            f"{worst['pnl']:+.2f} 點 / {worst['r']:+.2f}R（{_exit_zh(worst['exit'])}）"
        )
    tp = sum(1 for t in trades if t["exit"] == "take_profit")
    sl = sum(1 for t in trades if t["exit"] == "stop_loss")
    tm = sum(1 for t in trades if t["exit"] == "time_stop")

    rows = []
    for t in sorted(trades, key=lambda t: (t["date"], t["time"], t["code"])):
        rows.append(
            "<tr>"
            f"<td>{t['date'][5:]} {t['time']}</td>"
            f"<td>{t['exit_date'][5:]} {t['exit_time']}</td>"
            f"<td>做多</td><td>{t['code']}</td><td>{html.escape(t['name'])}</td>"
            f"<td>{_fmt_px(t['entry'])}</td><td>{_fmt_px(t['exit_price'])}</td>"
            f"<td>{_fmt_px(t['stop'])}</td><td>{_fmt_px(t['target'])}</td>"
            f"<td>{_exit_zh(t['exit'])}</td><td>{t['pnl']:+.2f}</td><td>{t['r']:+.2f}</td>"
            f"<td>{t['ret']:+.2%}</td>"
            "</tr>"
        )
    cards = []
    for item in gallery:
        cards.append(
            f"""
    <article class="card" id="{html.escape(item['anchor'])}">
      <h2>{html.escape(item['label'])} · {html.escape(item['time'])} <span class="tag {item['cls']}">{html.escape(item['tag'])}</span></h2>
      <p>{html.escape(item['detail'])}</p>
      <img src="{item['src']}" alt="{html.escape(item['label'])}" />
    </article>"""
        )

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>假跌破 · 最近 1 分 K 2026-12-15～12-24</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: #0b0e11; color: #e6edf3; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif; }}
    .page {{ max-width: 980px; margin: 0 auto; padding: 20px 14px 48px; }}
    h1 {{ font-size: 22px; margin: 0 0 8px; }}
    h2 {{ font-size: 17px; margin: 22px 0 8px; }}
    p, li {{ color: #c9d1d9; font-size: 14px; line-height: 1.65; }}
    .sub {{ color: #8b949e; font-size: 13px; margin: 0 0 16px; }}
    .warn {{ background: #3d2a12; border: 1px solid #9a6b24; color: #f0c14b; border-radius: 10px; padding: 10px 12px; }}
    .wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin: 10px 0 16px; }}
    th, td {{ border: 1px solid #30363d; padding: 6px 8px; text-align: left; white-space: nowrap; }}
    th {{ background: #161b22; color: #8b949e; }}
    .stat {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 8px; margin: 12px 0 18px; }}
    .stat div {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 10px 12px; }}
    .stat b {{ display: block; font-size: 18px; margin-top: 4px; }}
    .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 14px; padding: 12px; margin-bottom: 14px; }}
    .card h2 {{ font-size: 15px; margin: 0 0 8px; }}
    .card p {{ font-size: 12px; color: #8b949e; margin: 0 0 8px; }}
    .card img {{ width: 100%; height: auto; border-radius: 10px; display: block; background: #0d1117; }}
    .tag {{ display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }}
    .time {{ background: rgba(255,193,7,.12); color: #f0c14b; }}
    .tp {{ background: rgba(0,200,5,.15); color: #3ddc68; }}
    .sl {{ background: rgba(255,82,82,.15); color: #ff7b72; }}
    .mas {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 16px; font-size: 12px; font-weight: 700; }}
    .mas span {{ padding: 4px 8px; border-radius: 8px; background: #161b22; border: 1px solid #30363d; }}
  </style>
</head>
<body>
  <div class="page">
    <h1>假跌破 1 分 K · 最近回測</h1>
    <p class="sub">實際期間 {covered_iso[0]}～{covered_iso[-1]}（台北時間），只算 09:00–13:30。報酬為點數／R，<strong>未扣手續費與稅</strong>。只回測，沒有下單。</p>
    <p class="warn">Yahoo 1 分 K 這次只涵蓋這 8 個交易日。12/25 證交所沒有行情，沒有納入。綠三角是進場，紅點是假跌破低點，紅叉是出場。</p>

    <h2>結果</h2>
    <div class="stat">
      <div>交易筆數<b>{n}</b></div>
      <div>勝率（點數&gt;0）<b>{win_rate:.1%}</b></div>
      <div>總點數<b>{total_pnl:+.2f}</b></div>
      <div>總 R<b>{total_r:+.2f}</b></div>
      <div>平均點數<b>{avg_pnl:+.2f}</b></div>
      <div>平均 R<b>{avg_r:+.2f}</b></div>
      <div>平均報酬率<b>{avg_ret:+.2%}</b></div>
      <div>中位數報酬率<b>{med_ret:+.2%}</b></div>
      <div>最大回撤（點數）<b>{dd_pts:.2f}</b></div>
      <div>最大回撤（R）<b>{dd_r:.2f}</b></div>
    </div>
    <p>最大單筆虧損：{html.escape(worst_txt)}。出場：停利 {tp}／停損 {sl}／時間出場 {tm}。打平 {len(flats)} 筆。掃描 {scanned} 檔，缺 1 分 K {missing} 檔。規則與先前同一套：盤整箱體、假跌破、站回、收盤突破箱頂且放量；停損假跌破低點，停利 2R，最多抱 {MAX_BARS_HOLD} 根。標的是每日成交額前 {LIMIT}、收盤價不超過 {MAX_PRICE:g}。</p>

    <h2>K 線（進場 ▲、假跌破 ●、出場 ×、均線）</h2>
    <div class="mas">
      <span style="color:#ffa726">MA5</span>
      <span style="color:#ffeb3b">MA10</span>
      <span style="color:#66bb6a">MA20</span>
      <span style="color:#42a5f5">MA60</span>
      <span style="color:#26c6da">MA120</span>
      <span style="color:#ab47bc">MA200</span>
    </div>
    {''.join(cards) if cards else '<p>無圖。</p>'}

    <h2>逐筆交易</h2>
    <div class="wrap">
    <table>
      <thead><tr><th>進場</th><th>出場</th><th>方向</th><th>代碼</th><th>名稱</th><th>進場價</th><th>出場價</th><th>停損</th><th>停利</th><th>出場原因</th><th>損益點數</th><th>R</th><th>報酬率</th></tr></thead>
      <tbody>
        {''.join(rows) if rows else '<tr><td colspan="13">無交易</td></tr>'}
      </tbody>
    </table>
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    covered_iso = [_iso(d) for d in DAYS]
    allowed: dict[str, set[str]] = {}
    unique: dict[str, dict] = {}
    for ymd, iso in zip(DAYS, covered_iso):
        raw = fetch_top_turnover(ymd, LIMIT)
        kept, skipped = _filter_max_price(raw, MAX_PRICE)
        allowed[iso] = {r["code"] for r in kept}
        for row in kept:
            unique.setdefault(row["code"], row)
        print(f"{ymd} 掃描 {len(kept)} 檔，剔除 > {MAX_PRICE:g} 共 {len(skipped)}")
        time.sleep(0.1)

    print(f"不重複 {len(unique)} 檔")
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    covered_set = set(covered_iso)
    trades: list[dict] = []
    cache: dict[str, object] = {}
    missing = 0
    scanned = 0

    for i, row in enumerate(unique.values(), 1):
        try:
            raw_df = fetch_yahoo_1m(row["symbol"], range=YAHOO_RANGE)
        except Exception as exc:  # noqa: BLE001
            missing += 1
            print(f"{row['code']} {row['name']} 失敗：{exc}")
            continue
        df = _regular_session(raw_df, covered_set)
        if df.empty:
            missing += 1
            print(f"{row['code']} {row['name']} | 無 1 分 K")
            continue
        scanned += 1
        cache[row["code"]] = df
        strategy = FakeBreakdownStrategy(tick_size=tw_tick_size(float(df["close"].iloc[-1])))
        for trade in run_backtest(df, strategy, max_bars_hold=MAX_BARS_HOLD):
            sig = trade.signal
            local = _local(sig.timestamp)
            date = local.strftime("%Y-%m-%d")
            clock = local.strftime("%H:%M")
            if date not in allowed or row["code"] not in allowed[date]:
                continue
            if clock < "09:00" or clock > "13:30":
                continue
            exit_local = _local(trade.exit_time)
            risk = sig.entry - sig.stop_loss
            pnl = round(float(trade.pnl_points), 2)
            r_mult = round(pnl / risk, 2) if risk else 0.0
            trades.append(
                {
                    "code": row["code"],
                    "name": row["name"],
                    "date": date,
                    "time": clock,
                    "entry_dt": local.isoformat(),
                    "exit_date": exit_local.strftime("%Y-%m-%d"),
                    "exit_time": exit_local.strftime("%H:%M"),
                    "exit_dt": exit_local.isoformat(),
                    "entry": float(sig.entry),
                    "exit_price": float(trade.exit_price),
                    "stop": float(sig.stop_loss),
                    "target": float(sig.target),
                    "exit": trade.exit_reason,
                    "pnl": pnl,
                    "r": r_mult,
                    "ret": pnl / sig.entry if sig.entry else 0.0,
                    "bar_idx": sig.bar_idx,
                }
            )
        if i % 20 == 0:
            print(f"進度 {i}/{len(unique)} 已有 {len(trades)} 筆")
        time.sleep(0.04)

    trades.sort(key=lambda t: (t["date"], t["time"], t["code"]))
    print(f"合計 {len(trades)} 筆")

    gallery: list[dict] = []
    wanted = {(t["code"], t["date"], t["time"]) for t in trades}
    by_key = {(t["code"], t["date"], t["time"]): t for t in trades}
    for code, df1 in cache.items():
        if not any(t["code"] == code for t in trades):
            continue
        df = add_mas(df1)
        row = unique[code]
        strategy = FakeBreakdownStrategy(tick_size=tw_tick_size(float(df1["close"].iloc[-1])))
        by_bar = {t.signal.bar_idx: t for t in run_backtest(df, strategy, max_bars_hold=MAX_BARS_HOLD)}
        for sig in strategy.generate_signals(df):
            local = _local(sig.timestamp)
            key = (code, local.strftime("%Y-%m-%d"), local.strftime("%H:%M"))
            if key not in wanted:
                continue
            trade = by_bar.get(sig.bar_idx)
            meta = by_key[key]
            window = _trade_window(df, sig, trade)
            dates = {_local(ts).date() for ts in window.index}
            png = PNG_DIR / f"{code}_{local.strftime('%Y%m%d_%H%M')}.png"
            save_png(
                df,
                sig,
                trade,
                png,
                f"{code} {row['name']}  {local.strftime('%Y-%m-%d')} 1m",
                window=window,
                source_df=df,
                time_fmt="%m-%d %H:%M" if len(dates) > 1 else "%H:%M",
            )
            gallery.append(
                {
                    "label": f"{code} {row['name']}",
                    "time": f"{local.strftime('%m-%d')} {local.strftime('%H:%M')}",
                    "sort": local.isoformat(),
                    "anchor": f"t-{code}-{local.strftime('%Y%m%d-%H%M')}",
                    "cls": _exit_cls(meta["exit"]),
                    "tag": f"{_exit_zh(meta['exit'])} {meta['pnl']:+.2f}",
                    "detail": (
                        f"做多 進 {_fmt_px(meta['entry'])} / 出 {_fmt_px(meta['exit_price'])}"
                        f" / 停 {_fmt_px(meta['stop'])} / 目標 {_fmt_px(meta['target'])}"
                        f" · {meta['exit_date'][5:]} {meta['exit_time']} {_exit_zh(meta['exit'])}"
                        f" · {meta['pnl']:+.2f} 點 / {meta['r']:+.2f}R"
                    ),
                    "src": _img_data(png),
                }
            )
    gallery.sort(key=lambda item: item["sort"])
    chart_dir = VIEW_DIR / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    payload = []
    for t in trades:
        stamp = t["date"].replace("-", "") + "_" + t["time"].replace(":", "")
        src = PNG_DIR / f"{t['code']}_{stamp}.png"
        dest = chart_dir / src.name
        dest.write_bytes(src.read_bytes())
        payload.append(
            {
                "id": f"{t['code']}-{t['date'].replace('-', '')}-{t['time'].replace(':', '')}",
                "code": t["code"],
                "name": t["name"],
                "date": t["date"],
                "time": t["time"],
                "exitDate": t["exit_date"],
                "exitTime": t["exit_time"],
                "side": "做多",
                "entry": _fmt_px(t["entry"]),
                "exitPrice": _fmt_px(t["exit_price"]),
                "stop": _fmt_px(t["stop"]),
                "target": _fmt_px(t["target"]),
                "exit": t["exit"],
                "exitZh": _exit_zh(t["exit"]),
                "pnl": t["pnl"],
                "r": t["r"],
                "ret": f"{t['ret']:+.2%}",
                "chart": f"charts/{dest.name}",
            }
        )
    (VIEW_DIR / "trades.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"看圖頁 {HTML_PATH.resolve()}  {len(trades)} 筆  {len(gallery)} 圖")


if __name__ == "__main__":
    main()
