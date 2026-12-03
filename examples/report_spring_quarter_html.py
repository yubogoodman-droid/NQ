#!/usr/bin/env python3
"""台股假跌破：要求 2026-09-03～12-02。Yahoo 1 分 K 只到 11/04 起，用同一套規則回測實際有的交易日。"""

from __future__ import annotations

import html
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.chart_spring_top50 import save_png
from examples.report_spring_month_html import (
    MAX_BARS_HOLD,
    MAX_PRICE,
    LIMIT,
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
    _get_json,
    _twse_has_quotes,
    fetch_top_turnover,
    tw_tick_size,
)
from nq.backtest import run_backtest
from nq.spring_report import add_mas
from nq.strategy import FakeBreakdownStrategy

START = "20260903"
END = "20261202"
# Yahoo 1 分 K 以 period 逐段抓，11/03 以前會 422，11/04 起才有。
DATA_START = "20261104"
PROBE_SYMBOL = "2330.TW"
HTML_PATH = Path("docs/spring/quarter_20260903_1202/index.html")
PNG_DIR = Path("output/spring_charts/quarter_20260903_1202")
TW = timezone(timedelta(hours=8))
# 上次一個月回測（當時 1 分 K 只從 11/23 起）的公布數字。
MONTH_REF = {
    "window": "2026-11-23～2026-12-02",
    "n": 55,
    "wins": 19,
    "flats": 5,
    "win_rate": 0.345,
    "pnl": -8.24,
    "r": -3.69,
    "avg_pnl": -0.15,
    "avg_r": -0.07,
    "max_loss": -12.0,
    "dd_pts": 66.05,
    "dd_r": 12.42,
    "tp": 5,
    "sl": 15,
    "time": 35,
}


def _iso(ymd: str) -> str:
    return f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"


def _parse_yahoo(payload: dict | list) -> pd.DataFrame:
    result = (payload.get("chart") or {}).get("result") if isinstance(payload, dict) else None
    if not result:
        return pd.DataFrame()
    ts = result[0].get("timestamp") or []
    quotes = (result[0].get("indicators") or {}).get("quote") or []
    if not ts or not quotes or "close" not in quotes[0]:
        return pd.DataFrame()
    quote = quotes[0]
    df = pd.DataFrame(
        {
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        },
        index=pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Taipei"),
    )
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0)
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_yahoo_1m_between(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """以 7 個日曆日為一段抓 1 分 K。超過這段 Yahoo 會 422。"""
    frames: list[pd.DataFrame] = []
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=7), end + timedelta(days=1))
        p1 = int(datetime(cur.year, cur.month, cur.day, tzinfo=TW).timestamp())
        p2 = int(datetime(nxt.year, nxt.month, nxt.day, tzinfo=TW).timestamp())
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
            f"?interval=1m&period1={p1}&period2={p2}&includePrePost=false"
        )
        try:
            payload = _get_json(url)
        except Exception as exc:  # noqa: BLE001
            print(f"  {symbol} {cur.date()} 段失敗：{exc}")
            cur = nxt
            continue
        frames.append(_parse_yahoo(payload))
        cur = nxt
        time.sleep(0.08)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    local = df.index.tz_convert("Asia/Taipei")
    keep = (local.strftime("%Y-%m-%d") >= start.strftime("%Y-%m-%d")) & (
        local.strftime("%Y-%m-%d") <= end.strftime("%Y-%m-%d")
    )
    return df.loc[keep]


def list_days(start: str, end: str) -> tuple[list[str], list[str], list[str]]:
    """回傳 (交易日, 平日但無行情, 查詢失敗)。"""
    trading: list[str] = []
    closed: list[str] = []
    failed: list[str] = []
    cur = datetime.strptime(start, "%Y%m%d")
    end_dt = datetime.strptime(end, "%Y%m%d")
    while cur <= end_dt:
        if cur.weekday() < 5:
            ymd = cur.strftime("%Y%m%d")
            url = (
                "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
                f"?date={ymd}&type=ALLBUT0999&response=json"
            )
            try:
                payload = _get_json(url)
            except Exception as exc:  # noqa: BLE001
                failed.append(_iso(ymd))
                print(f"TWSE {ymd} 失敗：{exc}")
            else:
                if _twse_has_quotes(payload):
                    trading.append(ymd)
                else:
                    closed.append(_iso(ymd))
            time.sleep(0.12)
        cur += timedelta(days=1)
    return trading, closed, failed


def _stats(trades: list[dict]) -> dict:
    n = len(trades)
    ordered = sorted(trades, key=lambda t: (t["exit_dt"], t["entry_dt"], t["code"]))
    pnls = [t["pnl"] for t in trades]
    rs = [t["r"] for t in trades]
    wins = [t for t in trades if t["pnl"] > 0]
    worst = min(trades, key=lambda t: t["pnl"]) if trades else None
    return {
        "n": n,
        "wins": len(wins),
        "flats": sum(1 for t in trades if t["pnl"] == 0),
        "win_rate": (len(wins) / n) if n else 0.0,
        "pnl": sum(pnls) if pnls else 0.0,
        "r": sum(rs) if rs else 0.0,
        "avg_pnl": (sum(pnls) / n) if n else 0.0,
        "avg_r": (sum(rs) / n) if n else 0.0,
        "avg_ret": (sum(t["ret"] for t in trades) / n) if n else 0.0,
        "med_ret": float(statistics.median([t["ret"] for t in trades])) if trades else 0.0,
        "max_loss": min(pnls) if pnls else 0.0,
        "worst": worst,
        "dd_pts": _max_drawdown([t["pnl"] for t in ordered]) if ordered else 0.0,
        "dd_r": _max_drawdown([t["r"] for t in ordered]) if ordered else 0.0,
        "tp": sum(1 for t in trades if t["exit"] == "take_profit"),
        "sl": sum(1 for t in trades if t["exit"] == "stop_loss"),
        "time": sum(1 for t in trades if t["exit"] == "time_stop"),
        "sl_r": sum(t["r"] for t in trades if t["exit"] == "stop_loss"),
        "time_loss_r": sum(t["r"] for t in trades if t["exit"] == "time_stop" and t["pnl"] < 0),
        "time_loss_n": sum(1 for t in trades if t["exit"] == "time_stop" and t["pnl"] < 0),
        "tp_r": sum(t["r"] for t in trades if t["exit"] == "take_profit"),
    }


def _conclusion(trades: list[dict], slice_trades: list[dict], actual_from: str, actual_to: str) -> str:
    if not trades:
        return f"{actual_from}～{actual_to} 沒有可回測的進場。"
    full = _stats(trades)
    part = _stats(slice_trades)
    before = [t for t in trades if t["date"] < "2026-11-23"]
    before_r = sum(t["r"] for t in before)
    tone = "略虧" if full["r"] < 0 else "普通偏正" if full["r"] < 3 else "好"
    return (
        f"實際有 1 分 K 的 {actual_from}～{actual_to} 共 {full['n']} 筆、{full['r']:+.2f}R，表現{tone}。"
        f"這不是完整三個月：09/03～11/03 沒有 1 分 K。"
        f"主要虧在 {full['sl']} 筆停損合計 {full['sl_r']:+.2f}R，以及 {full['time_loss_n']} 筆時間出場虧損合計 {full['time_loss_r']:+.2f}R；"
        f"停利 {full['tp']} 筆合計 {full['tp_r']:+.2f}R。"
        f"上次一個月報告在資料只從 11/23 起時是 {MONTH_REF['n']} 筆、{MONTH_REF['r']:+.2f}R；"
        f"這次把 K 線接到 11/04 之後，11/23 以後變成 {part['n']} 筆、{part['r']:+.2f}R"
        f"（跨夜箱體和持倉會改到後面的單），11/23 之前另有 {len(before)} 筆、{before_r:+.2f}R。"
    )


def build_html(
    *,
    trading_iso: list[str],
    covered_iso: list[str],
    closed: list[str],
    uncovered_iso: list[str],
    failed: list[str],
    scanned: int,
    missing: int,
    trades: list[dict],
    gallery: list[dict],
) -> str:
    full = _stats(trades)
    slice_trades = [t for t in trades if t["date"] >= "2026-11-23"]
    part = _stats(slice_trades)
    before = [t for t in trades if t["date"] < "2026-11-23"]
    actual_from = covered_iso[0] if covered_iso else "無"
    actual_to = covered_iso[-1] if covered_iso else "無"
    conclusion = _conclusion(trades, slice_trades, actual_from, actual_to)
    worst = full["worst"]
    worst_txt = "—"
    if worst:
        worst_txt = (
            f"{worst['date']} {worst['time']} {worst['code']} {worst['name']} "
            f"{worst['pnl']:+.2f} 點 / {worst['r']:+.2f}R（{_exit_zh(worst['exit'])}）"
        )

    by_day = []
    for iso in covered_iso:
        day = [t for t in trades if t["date"] == iso]
        st = _stats(day)
        by_day.append(
            "<tr>"
            f"<td>{iso}</td><td>{st['n']}</td><td>{st['tp']} / {st['sl']} / {st['time']}</td>"
            f"<td>{st['pnl']:+.2f}</td><td>{st['r']:+.2f}</td>"
            "</tr>"
        )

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
    <article class="card">
      <h2>{html.escape(item['label'])} · {html.escape(item['time'])} <span class="tag {item['cls']}">{html.escape(item['tag'])}</span></h2>
      <p>{html.escape(item['detail'])}</p>
      <img src="{item['src']}" alt="{html.escape(item['label'])}" />
    </article>"""
        )

    def join(xs: list[str]) -> str:
        return "、".join(xs) if xs else "無"

    ref = MONTH_REF
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>假跌破 · 台股三個月回測 2026-09-03～12-02</title>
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
    <h1>假跌破 1 分 K · 台股三個月回測</h1>
    <p class="sub">要求期間 2026-09-03～2026-12-02（台北時間）。報酬為點數／R，<strong>未扣手續費與稅</strong>。只回測，沒有下單。</p>
    <p class="warn">資料限制：Yahoo 1 分 K 用 7 日一段去抓，2026-11-03 以前（含 9 月、10 月）回 422。實際用到的是 <strong>{actual_from}～{actual_to}</strong> 的 09:00–13:30。沒有 1 分 K 的交易日共 {len(uncovered_iso)} 天。</p>

    <h2>觸發規則（與一個月回測同一套）</h2>
    <ul>
      <li><strong>時間框架</strong>：1 分 K。<code>FakeBreakdownStrategy</code> + <code>detect_fake_breakdowns</code> + <code>run_backtest(..., max_bars_hold={MAX_BARS_HOLD})</code>。</li>
      <li><strong>標的</strong>：每個有資料的交易日，TWSE＋TPEX 成交額前 {LIMIT}，收盤價 &gt; {MAX_PRICE:g} 剔除。只留 09:00–13:30，忽略試搓／盤前。休市日不參與箱體。</li>
      <li><strong>盤整</strong>：約 {SPEC.range_bars} 根、箱幅 ≤ {SPEC.range_max_pct:.0%}；首尾收盤距離不得大於箱高 60%；至少 85% 收盤在箱內。MA5／10／20 糾結（均線間距／價格 ≤ {SPEC.ma_cluster_pct:.1%}，價格距均線中點 ≤ {SPEC.ma_cluster_pct * 1.5:.1%}）。</li>
      <li><strong>假跌破</strong>：低點跌破支撐 {SPEC.min_break_pct:.1%}～{SPEC.max_break_pct:.0%}；這段均量不得超過成交量 MA20 的 {SPEC.spring_vol_max_mult:g} 倍。最多等 {SPEC.max_spring_bars} 根。</li>
      <li><strong>站回</strong>：最多 {SPEC.max_reclaim_bars} 根收盤站回支撐；期間低點不得再破假跌破低的 0.999 倍。</li>
      <li><strong>進場</strong>：站回後最多 {SPEC.max_breakout_bars} 根，收盤站上箱頂，且當根量 ≥ 成交量 MA20 × {SPEC.breakout_vol_mult:g}。允許跨夜箱體（<code>same_session={SPEC.same_session}</code>）。略過當日第一根之後 {SPEC.skip_open_minutes} 分鐘。同一波只留一筆。進場價是突破根收盤，依台股檔位四捨五入。方向一律做多。</li>
      <li><strong>停損</strong>：假跌破最低點。同一根先檢查停損。</li>
      <li><strong>停利</strong>：進場價 + {SPEC.reward_r:g}R。</li>
      <li><strong>時間出場</strong>：下一根起最多 {MAX_BARS_HOLD} 根，否則以該根收盤出場。持倉中忽略新訊號。</li>
    </ul>

    <h2>資料範圍</h2>
    <ul>
      <li>要求窗：{_iso(START)}～{_iso(END)}。TWSE 交易日 {len(trading_iso)} 天。</li>
      <li>平日但無日線（休市）：{join(closed)}。</li>
      <li>查詢失敗：{join(failed)}。</li>
      <li>有 1 分 K、有做回測：{join(covered_iso)}。</li>
      <li>交易日但沒有 1 分 K：{join(uncovered_iso)}。</li>
      <li>不重複掃描 {scanned} 檔，缺 1 分 K {missing} 檔。</li>
    </ul>

    <h2>結果</h2>
    <div class="stat">
      <div>交易筆數<b>{full['n']}</b></div>
      <div>勝率（點數&gt;0）<b>{full['win_rate']:.1%}</b></div>
      <div>總點數<b>{full['pnl']:+.2f}</b></div>
      <div>總 R<b>{full['r']:+.2f}</b></div>
      <div>平均點數<b>{full['avg_pnl']:+.2f}</b></div>
      <div>平均 R<b>{full['avg_r']:+.2f}</b></div>
      <div>平均報酬率<b>{full['avg_ret']:+.2%}</b></div>
      <div>中位數報酬率<b>{full['med_ret']:+.2%}</b></div>
      <div>最大單筆虧損<b>{full['max_loss']:+.2f}</b></div>
      <div>最大回撤（點數）<b>{full['dd_pts']:.2f}</b></div>
      <div>最大回撤（R）<b>{full['dd_r']:.2f}</b></div>
    </div>
    <p>最大單筆虧損：{html.escape(worst_txt)}。出場：停利 {full['tp']}／停損 {full['sl']}／時間出場 {full['time']}。打平 {full['flats']} 筆，不算勝。點數與 R 先四捨五入到小數兩位再加總；最大回撤依出場時間累計。</p>
    <p><strong>和一個月那次比</strong>：上次實際窗 {ref['window']} 是 {ref['n']} 筆、勝率 {ref['win_rate']:.1%}、{ref['pnl']:+.2f} 點／{ref['r']:+.2f}R、平均 {ref['avg_pnl']:+.2f} 點／{ref['avg_r']:+.2f}R、最大單筆 {ref['max_loss']:+.2f}、回撤 {ref['dd_pts']:.2f} 點／{ref['dd_r']:.2f}R（停利 {ref['tp']}／停損 {ref['sl']}／時間 {ref['time']}，打平 {ref['flats']}）。這次同一段進場日（11/23 起）是 {part['n']} 筆、{part['pnl']:+.2f} 點／{part['r']:+.2f}R、勝率 {part['win_rate']:.1%}、回撤 {part['dd_pts']:.2f} 點／{part['dd_r']:.2f}R。11/04–11/20 多出來 {len(before)} 筆、{sum(t['pnl'] for t in before):+.2f} 點／{sum(t['r'] for t in before):+.2f}R。</p>
    <p><strong>結論</strong>：{html.escape(conclusion)}</p>

    <h2>逐日</h2>
    <table>
      <thead><tr><th>日期</th><th>筆數</th><th>停利 / 停損 / 時間</th><th>點數</th><th>R</th></tr></thead>
      <tbody>{''.join(by_day)}</tbody>
    </table>

    <h2>逐筆交易</h2>
    <div class="wrap">
    <table>
      <thead><tr><th>進場</th><th>出場</th><th>方向</th><th>代碼</th><th>名稱</th><th>進場價</th><th>出場價</th><th>停損</th><th>停利</th><th>出場原因</th><th>損益點數</th><th>R</th><th>報酬率</th></tr></thead>
      <tbody>
        {''.join(rows) if rows else '<tr><td colspan="13">無交易</td></tr>'}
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
    trading, closed, failed = list_days(START, END)
    trading_iso = [_iso(d) for d in trading]
    covered_iso = [_iso(d) for d in trading if DATA_START <= d <= END]
    uncovered_iso = [iso for iso in trading_iso if iso not in set(covered_iso)]
    print("交易日", len(trading_iso), "休市", closed, "失敗", failed)
    print("有 1 分 K", covered_iso)
    print("無 1 分 K", len(uncovered_iso))
    if not covered_iso:
        raise SystemExit("沒有可回測的交易日")

    probe_start = datetime.strptime(DATA_START, "%Y%m%d")
    probe_end = datetime.strptime(END, "%Y%m%d")
    probe = fetch_yahoo_1m_between(PROBE_SYMBOL, probe_start, probe_end)
    probe_days = []
    if not probe.empty:
        probe_days = sorted(set(probe.index.tz_convert("Asia/Taipei").strftime("%Y-%m-%d")))
    print("2330 1 分 K", probe_days)
    missing_probe = [d for d in covered_iso if d not in set(probe_days)]
    if missing_probe:
        print("2330 缺少", missing_probe)

    allowed: dict[str, set[str]] = {}
    unique: dict[str, dict] = {}
    for iso in covered_iso:
        ymd = iso.replace("-", "")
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
    cache: dict[str, pd.DataFrame] = {}
    missing = 0
    scanned = 0

    for i, row in enumerate(unique.values(), 1):
        try:
            raw_df = fetch_yahoo_1m_between(row["symbol"], probe_start, probe_end)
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

    trades.sort(key=lambda t: (t["date"], t["time"], t["code"]))
    st = _stats(trades)
    print(
        f"合計 {st['n']} 筆 勝率 {st['win_rate']:.1%}  "
        f"{st['pnl']:+.2f} 點 / {st['r']:+.2f}R  "
        f"平均 {st['avg_pnl']:+.2f}/{st['avg_r']:+.2f}R  "
        f"最大虧 {st['max_loss']:+.2f}  DD {st['dd_pts']:.2f}/{st['dd_r']:.2f}R"
    )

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
        closed=closed,
        uncovered_iso=uncovered_iso,
        failed=failed,
        scanned=scanned,
        missing=missing,
        trades=trades,
        gallery=gallery,
    )
    HTML_PATH.write_text(page, encoding="utf-8")
    print(f"HTML {HTML_PATH.resolve()}  {len(trades)} 筆  {len(gallery)} 圖")


if __name__ == "__main__":
    main()
