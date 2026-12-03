#!/usr/bin/env python3
"""台股假跌破：2026-11-03～12-02 回測。Yahoo 1 分 K 不夠覆蓋整月時，只算實際有的交易日。"""

from __future__ import annotations

import base64
import html
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.chart_spring_top50 import save_png
from examples.scan_tw_top50_spring import (
    _filter_max_price,
    fetch_top_turnover,
    fetch_yahoo_1m,
    list_trading_days,
    tw_tick_size,
)
from nq.backtest import run_backtest
from nq.spring_report import add_mas
from nq.strategy import FakeBreakdownStrategy

START = "20261103"
END = "20261202"
LIMIT = 100
MAX_PRICE = 700.0
YAHOO_RANGE = "8d"
PROBE_SYMBOL = "2330.TW"
MAX_BARS_HOLD = 60
HTML_PATH = Path("docs/spring/month_20261103_1202/index.html")
PNG_DIR = Path("output/spring_charts/month_20261103_1202")
SPEC = FakeBreakdownStrategy()


def _iso(ymd: str) -> str:
    return f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"


def _regular_session(df: pd.DataFrame, trading_iso: set[str]) -> pd.DataFrame:
    """只留交易日 09:00–13:30（含）的 1 分 K。"""
    if df.empty:
        return df
    idx = df.index
    local = idx.tz_localize("Asia/Taipei") if getattr(idx, "tz", None) is None else idx.tz_convert("Asia/Taipei")
    minutes = local.hour * 60 + local.minute
    days = local.strftime("%Y-%m-%d")
    mask = days.isin(trading_iso) & (minutes >= 9 * 60) & (minutes <= 13 * 60 + 30)
    out = df.loc[mask]
    return out[~out.index.duplicated(keep="last")].sort_index()


def _local(ts) -> pd.Timestamp:
    if getattr(ts, "tzinfo", None) is None:
        return ts
    return ts.tz_convert("Asia/Taipei")


def _fmt_px(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.4f}".rstrip("0").rstrip(".")


def _img_data(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _exit_zh(reason: str) -> str:
    return {"take_profit": "停利", "stop_loss": "停損", "time_stop": "時間出場"}.get(reason, reason)


def _exit_cls(reason: str) -> str:
    return {"take_profit": "tp", "stop_loss": "sl", "time_stop": "time"}.get(reason, "time")


def _max_drawdown(values: list[float]) -> float:
    eq = 0.0
    peak = 0.0
    worst = 0.0
    for v in values:
        eq += v
        if eq > peak:
            peak = eq
        worst = max(worst, peak - eq)
    return worst


def _trade_window(df: pd.DataFrame, signal, trade) -> pd.DataFrame:
    """箱體到出場都留在圖裡，避免出場點被截掉後黏到最後一根。"""
    pattern = signal.pattern
    start = max(0, pattern.range_start_idx - 8)
    end = pattern.breakout_idx + 35
    if trade is not None:
        exit_idx = int(df.index.get_indexer([trade.exit_time], method="nearest")[0])
        end = max(end, exit_idx + 8)
    end = min(end, len(df) - 1)
    return df.iloc[start : end + 1]


def _conclusion(trades: list[dict], actual_from: str, actual_to: str) -> str:
    if not trades:
        return f"{actual_from}～{actual_to} 有 1 分 K 的交易日沒有可回測的進場。"
    total_r = sum(t["r"] for t in trades)
    sl = [t for t in trades if t["exit"] == "stop_loss"]
    time_losses = [t for t in trades if t["exit"] == "time_stop" and t["pnl"] < 0]
    bits = []
    if sl:
        bits.append(f"{len(sl)} 筆停損合計 {sum(t['r'] for t in sl):+.2f}R")
    if time_losses:
        bits.append(
            f"{len(time_losses)} 筆時間出場虧損合計 {sum(t['r'] for t in time_losses):+.2f}R"
        )
    where = "、".join(bits) if bits else "沒有集中的虧損來源"
    tone = "略虧" if total_r < 0 else "普通偏正" if total_r < 3 else "好"
    ordered = sorted(trades, key=lambda t: (t["exit_dt"], t["entry_dt"], t["code"]))
    eq = peak = 0.0
    peak_txt = trough_txt = ""
    worst_dd = 0.0
    for t in ordered:
        eq += t["pnl"]
        if eq > peak:
            peak = eq
            peak_txt = f"{t['exit_date'][5:]} {t['exit_time']} {t['code']} {t['name']}"
        if peak - eq > worst_dd:
            worst_dd = peak - eq
            trough_txt = f"{t['exit_date'][5:]} {t['exit_time']} {t['code']} {t['name']}"
    tp = [t for t in trades if t["exit"] == "take_profit"]
    tp_r = sum(t["r"] for t in tp)
    return (
        f"實際有 1 分 K 的 {actual_from}～{actual_to} 合計 {total_r:+.2f}R，表現{tone}，這不是完整的一個月。"
        f"{len(tp)} 筆停利合計 {tp_r:+.2f}R，但主要虧在 {where}。"
        f"點數高點在 {peak_txt} 出場時，之後回吐到 {trough_txt}；高價股讓點數回撤比 R 大。"
    )


def build_html(
    *,
    trading_iso: list[str],
    covered_iso: list[str],
    skipped_holidays: list[str],
    uncovered_iso: list[str],
    scanned: int,
    missing: int,
    trades: list[dict],
    gallery: list[dict],
) -> str:
    n = len(trades)
    ordered = sorted(trades, key=lambda t: (t["exit_dt"], t["entry_dt"], t["code"]))
    pnls = [t["pnl"] for t in trades]
    rs = [t["r"] for t in trades]
    rets = [t["pnl"] / t["entry"] for t in trades if t["entry"]]
    wins = [t for t in trades if t["pnl"] > 0]
    flats = [t for t in trades if t["pnl"] == 0]
    win_rate = (len(wins) / n) if n else 0.0
    dd_pts = _max_drawdown([t["pnl"] for t in ordered]) if ordered else 0.0
    dd_r = _max_drawdown([t["r"] for t in ordered]) if ordered else 0.0
    worst = min(trades, key=lambda t: t["pnl"]) if trades else None
    worst_r = min(trades, key=lambda t: t["r"]) if trades else None
    actual_from = covered_iso[0] if covered_iso else "無"
    actual_to = covered_iso[-1] if covered_iso else "無"
    conclusion = _conclusion(trades, actual_from, actual_to)

    def avg(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    def med(xs: list[float]) -> float:
        return float(statistics.median(xs)) if xs else 0.0

    worst_txt = "—"
    if worst:
        worst_txt = (
            f"{worst['date']} {worst['time']} {worst['code']} {worst['name']} "
            f"{worst['pnl']:+.2f} 點 / {worst['r']:+.2f}R（{_exit_zh(worst['exit'])}）"
        )
    worst_r_txt = ""
    if worst_r and worst and (worst_r["code"], worst_r["date"], worst_r["time"]) != (
        worst["code"],
        worst["date"],
        worst["time"],
    ):
        worst_r_txt = (
            f"依 R 最差是 {worst_r['date']} {worst_r['time']} {worst_r['code']} {worst_r['name']} "
            f"{worst_r['pnl']:+.2f} 點 / {worst_r['r']:+.2f}R。"
        )

    trade_rows = []
    for t in sorted(trades, key=lambda t: (t["date"], t["time"], t["code"])):
        trade_rows.append(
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
    <article class="card">
      <h2>{html.escape(item['label'])} · {html.escape(item['time'])} <span class="tag {item['cls']}">{html.escape(item['tag'])}</span></h2>
      <p>{html.escape(item['detail'])}</p>
      <img src="{item['src']}" alt="{html.escape(item['label'])}" />
    </article>"""
        )

    uncovered_note = "、".join(uncovered_iso) if uncovered_iso else "無"
    holiday_note = "、".join(skipped_holidays) if skipped_holidays else "無"
    covered_note = "、".join(covered_iso) if covered_iso else "無"
    trading_note = "、".join(trading_iso) if trading_iso else "無"

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>假跌破 · 台股回測 2026-11-03～12-02</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: #0b0e11; color: #e6edf3; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif; }}
    .page {{ max-width: 980px; margin: 0 auto; padding: 20px 14px 48px; }}
    h1 {{ font-size: 22px; margin: 0 0 8px; }}
    h2 {{ font-size: 17px; margin: 22px 0 8px; }}
    p, li {{ color: #c9d1d9; font-size: 14px; line-height: 1.65; }}
    .sub {{ color: #8b949e; font-size: 13px; margin: 0 0 16px; }}
    .warn {{ background: #3d2a12; border: 1px solid #9a6b24; color: #f0c14b; border-radius: 10px; padding: 10px 12px; }}
    code {{ background: #161b22; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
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
    <h1>假跌破 1 分 K · 台股回測</h1>
    <p class="sub">要求期間 2026-11-03～2026-12-02（台北時間）。報酬為點數／R，<strong>未扣手續費與稅</strong>。僅供回測，不構成投資建議，也沒有下單。</p>
    <p class="warn">資料限制：Yahoo 1 分 K 最多約 8 個日曆日（<code>range=8d</code>，10 日以上會 422）。這次實際用到的 1 分 K 是 <strong>{actual_from}～{actual_to}</strong>。沒有 1 分 K、因此沒有回測的交易日：{uncovered_note}。</p>

    <h2>觸發規則（照 repo 實際程式）</h2>
    <ul>
      <li><strong>時間框架</strong>：1 分 K。<code>FakeBreakdownStrategy</code> + <code>detect_fake_breakdowns</code> + <code>run_backtest(..., max_bars_hold={MAX_BARS_HOLD})</code>。</li>
      <li><strong>標的</strong>：每個有資料的交易日，TWSE＋TPEX 成交額前 {LIMIT}，收盤價 &gt; {MAX_PRICE:g} 剔除；該日不在當日名單者不計。只留 09:00–13:30（含），忽略試搓／盤前。休市日 K 線刪除，不參與箱體。</li>
      <li><strong>盤整</strong>：約 {SPEC.range_bars} 根、箱幅 ≤ {SPEC.range_max_pct:.0%}；首尾收盤距離不得大於箱高 60%；至少 85% 收盤在箱內。MA5／10／20 糾結（均線間距／價格 ≤ {SPEC.ma_cluster_pct:.1%}，價格距均線中點 ≤ {SPEC.ma_cluster_pct * 1.5:.1%}）。</li>
      <li><strong>假跌破</strong>：低點跌破支撐 {SPEC.min_break_pct:.1%}～{SPEC.max_break_pct:.0%}；假跌破期間均量不得超過成交量 MA20 的 {SPEC.spring_vol_max_mult:g} 倍。最多等 {SPEC.max_spring_bars} 根。</li>
      <li><strong>站回</strong>：假跌破後最多 {SPEC.max_reclaim_bars} 根收盤站回支撐；期間低點不得再破假跌破低的 0.999 倍。</li>
      <li><strong>進場條件</strong>：站回後最多 {SPEC.max_breakout_bars} 根，收盤站上箱頂，且當根量 ≥ 成交量 MA20 × {SPEC.breakout_vol_mult:g}。允許跨夜箱體（<code>same_session={SPEC.same_session}</code>）。略過當日第一根 K 之後 {SPEC.skip_open_minutes} 分鐘。同一波上拉只留一筆（同一突破 K，以及相鄰 5 根合併）。</li>
      <li><strong>進場價</strong>：突破根收盤，依台股 tick 四捨五入。方向一律做多。</li>
      <li><strong>停損</strong>：假跌破最低點，round 到 tick。同一根若先碰到停損，不再看停利。</li>
      <li><strong>停利</strong>：進場價 + {SPEC.reward_r:g}R（風險 = 進場 − 停損），round 到 tick。</li>
      <li><strong>時間出場</strong>：進場下一根起算，最多抱 {MAX_BARS_HOLD} 根 1 分 K，未觸及停損／停利則以該根收盤出場。持倉中忽略新訊號。</li>
    </ul>

    <h2>資料範圍</h2>
    <ul>
      <li>要求窗：{_iso(START)}～{_iso(END)}。</li>
      <li>TWSE 有行情的交易日：{trading_note}。</li>
      <li>休市／無日線（略過）：{holiday_note}。</li>
      <li>實際拿得到 1 分 K、有做回測的交易日：{covered_note}。</li>
      <li>交易日但沒有 1 分 K：{uncovered_note}。</li>
      <li>不重複掃描 {scanned} 檔，缺 1 分 K {missing} 檔。</li>
    </ul>

    <h2>結果</h2>
    <div class="stat">
      <div>交易筆數<b>{n}</b></div>
      <div>勝率（點數&gt;0）<b>{win_rate:.1%}</b></div>
      <div>總點數<b>{sum(pnls):+.2f}</b></div>
      <div>總 R<b>{sum(rs):+.2f}</b></div>
      <div>平均點數<b>{avg(pnls):+.2f}</b></div>
      <div>平均 R<b>{avg(rs):+.2f}</b></div>
      <div>平均報酬率<b>{avg(rets):+.2%}</b></div>
      <div>中位數報酬率<b>{med(rets):+.2%}</b></div>
      <div>最大單筆虧損<b>{(min(pnls) if pnls else 0):+.2f}</b></div>
      <div>最大回撤（點數）<b>{dd_pts:.2f}</b></div>
      <div>最大回撤（R）<b>{dd_r:.2f}</b></div>
    </div>
    <p>最大單筆虧損：{html.escape(worst_txt)}。{html.escape(worst_r_txt)}</p>
    <p>出場：停利 {sum(1 for t in trades if t['exit']=='take_profit')}／停損 {sum(1 for t in trades if t['exit']=='stop_loss')}／時間出場 {sum(1 for t in trades if t['exit']=='time_stop')}。打平 {len(flats)} 筆，不算勝。點數與 R 先四捨五入到小數兩位再加總，不是固定資金的複利報酬；最大回撤是依出場時間累計後的峰谷落差。</p>
    <p><strong>結論</strong>：{html.escape(conclusion)} 11/03 到 1 分 K 開始之前的交易日沒有納入，不能把這段數字當成整月。</p>

    <h2>逐筆交易</h2>
    <div class="wrap">
    <table>
      <thead><tr><th>進場</th><th>出場</th><th>方向</th><th>代碼</th><th>名稱</th><th>進場價</th><th>出場價</th><th>停損</th><th>停利</th><th>出場原因</th><th>損益點數</th><th>R</th><th>報酬率</th></tr></thead>
      <tbody>
        {''.join(trade_rows) if trade_rows else '<tr><td colspan="13">無交易</td></tr>'}
      </tbody>
    </table>
    </div>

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
  </div>
</body>
</html>
"""


def main() -> None:
    ymds = [d for d in list_trading_days(END, 30) if START <= d <= END]
    trading_iso = [_iso(d) for d in ymds]
    trading_set = set(trading_iso)

    holidays: list[str] = []
    cursor = datetime.strptime(START, "%Y%m%d")
    end_dt = datetime.strptime(END, "%Y%m%d")
    while cursor <= end_dt:
        ymd = cursor.strftime("%Y%m%d")
        if cursor.weekday() < 5 and ymd not in ymds:
            holidays.append(_iso(ymd))
        cursor += timedelta(days=1)

    probe = fetch_yahoo_1m(PROBE_SYMBOL, range=YAHOO_RANGE)
    probe_days = set()
    if not probe.empty:
        probe_days = set(probe.index.tz_convert("Asia/Taipei").strftime("%Y-%m-%d").unique().tolist())
    covered_iso = [d for d in trading_iso if d in probe_days]
    uncovered_iso = [d for d in trading_iso if d not in probe_days]
    covered_set = set(covered_iso)
    print("交易日", trading_iso)
    print("休市", holidays)
    print("有 1 分 K", covered_iso)
    print("無 1 分 K", uncovered_iso)
    if not covered_iso:
        raise SystemExit("Yahoo 1 分 K 在要求窗內沒有交易日")

    universes: dict[str, list[dict]] = {}
    allowed: dict[str, set[str]] = {}
    unique: dict[str, dict] = {}
    for iso in covered_iso:
        ymd = iso.replace("-", "")
        raw = fetch_top_turnover(ymd, LIMIT)
        kept, skipped = _filter_max_price(raw, MAX_PRICE)
        universes[iso] = kept
        allowed[iso] = {r["code"] for r in kept}
        for row in kept:
            unique.setdefault(row["code"], row)
        print(f"{ymd} 掃描 {len(kept)} 檔，剔除 > {MAX_PRICE:g} 共 {len(skipped)}")
        time.sleep(0.15)

    print(f"不重複 {len(unique)} 檔")
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)

    trades: list[dict] = []
    cache: dict[str, pd.DataFrame] = {}
    missing = 0
    scanned = 0
    bar_days: set[str] = set()

    for row in unique.values():
        try:
            raw_df = fetch_yahoo_1m(row["symbol"], range=YAHOO_RANGE)
        except Exception as exc:  # noqa: BLE001
            missing += 1
            print(f"{row['code']} {row['name']} 抓 1 分 K 失敗：{exc}")
            time.sleep(0.2)
            continue
        time.sleep(0.2)
        df = _regular_session(raw_df, covered_set)
        if df.empty:
            missing += 1
            print(f"{row['code']} {row['name']} | 無 1 分 K")
            continue
        scanned += 1
        bar_days.update(df.index.tz_convert("Asia/Taipei").strftime("%Y-%m-%d").unique().tolist())
        cache[row["code"]] = df
        last_close = float(df["close"].iloc[-1])
        strategy = FakeBreakdownStrategy(tick_size=tw_tick_size(last_close))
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
                    "symbol": row["symbol"],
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
            print(
                f"{row['code']} {row['name']} | {date} {clock} {trade.exit_reason} "
                f"{pnl:+.2f} {r_mult:+.2f}R"
            )

    trades.sort(key=lambda t: (t["date"], t["time"], t["code"]))
    print("K 線日期", sorted(bar_days))

    gallery: list[dict] = []
    wanted = {(t["code"], t["date"], t["time"]) for t in trades}
    by_key = {(t["code"], t["date"], t["time"]): t for t in trades}
    for code, df1 in cache.items():
        if df1.empty:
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
            stamp = f"{code}_{local.strftime('%Y%m%d_%H%M')}"
            png = PNG_DIR / f"{stamp}.png"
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

    page = build_html(
        trading_iso=trading_iso,
        covered_iso=covered_iso,
        skipped_holidays=holidays,
        uncovered_iso=uncovered_iso,
        scanned=scanned,
        missing=missing,
        trades=trades,
        gallery=gallery,
    )
    HTML_PATH.write_text(page, encoding="utf-8")
    print(f"HTML {HTML_PATH.resolve()}  {len(trades)} 筆  {len(gallery)} 圖")
    if trades:
        pnls = [t["pnl"] for t in trades]
        rs = [t["r"] for t in trades]
        ordered = sorted(trades, key=lambda t: (t["exit_dt"], t["entry_dt"], t["code"]))
        print(
            f"勝率 {sum(p > 0 for p in pnls) / len(pnls):.1%}  "
            f"總 {sum(pnls):+.2f} 點 / {sum(rs):+.2f}R  "
            f"平均 {sum(pnls) / len(pnls):+.2f} / {sum(rs) / len(rs):+.2f}R  "
            f"最大虧 {min(pnls):+.2f}  "
            f"DD { _max_drawdown([t['pnl'] for t in ordered]):.2f} 點 / "
            f"{_max_drawdown([t['r'] for t in ordered]):.2f}R"
        )


if __name__ == "__main__":
    main()
