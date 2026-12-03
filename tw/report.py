"""五分 K 回測報告：PNG 圖 + HTML。"""

from __future__ import annotations

import html
import io
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from tw.backtest_5m import BacktestHit, BacktestResult, DayUniverse
from tw.forward import HourLater, book_stats, hour_later_for_hit, summarize_hour_later
from tw.kline import resample_ohlcv
from tw.signals import add_moving_averages

WEEKDAY_ZH = "一二三四五六日"
MA_COLORS = {
    5: "#ffa726",
    10: "#ffeb3b",
    20: "#66bb6a",
    60: "#00e5ff",
    240: "#ce93d8",
}
CHART_BARS = {
    "5m": (36, 8),
    "15m": (28, 4),
    "1h": (20, 2),
    "1d": (80, 8),
}
_PANEL_FREQ = {
    "5m": "5min",
    "15m": "15min",
    "1h": "1h",
    "1d": "D",
}
UP = "#ef5350"
DOWN = "#26a69a"
BG = "#161b22"
FG = "#e6edf3"
GRID = "#30363d"

_FONT = None
for _path in (
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
):
    if Path(_path).exists():
        _FONT = fm.FontProperties(fname=_path)
        break


def weekday_zh(d) -> str:
    return f"週{WEEKDAY_ZH[d.weekday()]}"


def _result_side(result: BacktestResult) -> str:
    return getattr(result, "side", "long")


def _hour_later_summary_html(result: BacktestResult) -> str:
    stats = summarize_hour_later(result.hits)
    note = "空方以一小時後價格下跌為贏。" if _result_side(result) == "short" else ""
    if stats.n_scored <= 0 or stats.win_rate is None:
        return f"進場後一小時勝率 —（沒有滿一小時的樣本）{note}<br/>"
    avg = f"{stats.avg_pct:+.2f}%" if stats.avg_pct is not None else "—"
    med = f"{stats.med_pct:+.2f}%" if stats.med_pct is not None else "—"
    short = (
        f"，另 {stats.n_short} 則尾盤不足一小時不列入"
        if stats.n_short
        else ""
    )
    return (
        f"進場後一小時勝率 <span class=\"ok\">{stats.win_rate:.0f}%</span>"
        f"（滿一小時 {stats.n_scored}/{stats.n_hits} 則，"
        f"{stats.wins} 贏 {stats.flats} 平 {stats.losses} 輸，"
        f"平均 {avg}、中位 {med}{short}）{note}<br/>"
        f"{_book_summary_html(result)}"
    )


def _book_summary_html(result: BacktestResult) -> str:
    stats = book_stats(result.hits)
    if stats.n_scored <= 0 or stats.sum_pct is None:
        return ""
    notes = ""
    if result.errors:
        notes = "資料缺口：" + "、".join(html.escape(item) for item in result.errors) + "<br/>"
    return (
        f"{notes}"
        f"沒有停損，不以 R 計。每筆損益＝出場價／進場價−1。"
        f"總報酬（各筆相加）<b>{stats.sum_pct:+.2f}%</b>，"
        f"依進場時間串接複利 <b>{stats.compound_pct:+.2f}%</b>，"
        f"平均每筆 <b>{stats.avg_pct:+.2f}%</b>，"
        f"最大單筆虧損 <b>{stats.max_loss_pct:+.2f}%</b>，"
        f"串接曲線最大回撤 <b>{stats.max_drawdown_pct:.2f}%</b>。"
        f"尾盤不足一小時的 {stats.n_open} 則沒有出場、不列入。<br/>"
    )


def _trades_table(result: BacktestResult) -> str:
    rows = []
    open_rows = []
    ordered = sorted(result.hits, key=lambda hit: (hit.snapshot.timestamp, hit.stock.symbol))
    for hit in ordered:
        move = hour_later_for_hit(hit)
        ts = pd.Timestamp(hit.snapshot.timestamp)
        when = ts.strftime("%m/%d %H:%M")
        name = html.escape(f"{hit.stock.name} {hit.stock.symbol}")
        if move is None:
            open_rows.append(
                f"<tr><td>{when}</td><td>做多</td><td>{name}</td>"
                f"<td>{hit.snapshot.close:.2f}</td><td>—</td><td>尾盤不足一小時</td></tr>"
            )
            continue
        exit_ts = pd.Timestamp(move.later_ts).strftime("%H:%M")
        cls = "win" if move.win else ("lose" if not move.flat else "")
        rows.append(
            f"<tr><td>{when}</td><td>{exit_ts}</td><td>做多</td><td>{name}</td>"
            f"<td>{move.entry:.2f}</td><td>{move.later:.2f}</td>"
            f'<td class="{cls}">{move.ret_pct:+.2f}%</td></tr>'
        )
    scored = ""
    if rows:
        scored = (
            "<table class=\"trades\"><thead><tr>"
            "<th>進場</th><th>出場</th><th>方向</th><th>標的</th>"
            "<th>進場價</th><th>出場價</th><th>損益</th>"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )
    pending = ""
    if open_rows:
        pending = (
            "<p class=\"lead\">尾盤不足一小時，沒有出場</p>"
            "<table class=\"trades\"><thead><tr>"
            "<th>時間</th><th>方向</th><th>標的</th><th>進場價</th><th>出場價</th><th>損益</th>"
            "</tr></thead><tbody>"
            + "".join(open_rows)
            + "</tbody></table>"
        )
    if not scored and not pending:
        return ""
    return f"<h2>逐筆</h2>{scored}{pending}"


def _hour_later_row(move: HourLater | None) -> str:
    if move is None:
        return '<div class="row"><span>一小時後</span><b>尾盤不足一小時</b></div>'
    cls = "win" if move.win else ("lose" if not move.flat else "")
    clock = pd.Timestamp(move.later_ts).strftime("%H:%M")
    return (
        f'<div class="row"><span>一小時後（{clock}）</span>'
        f'<b class="{cls}">{move.entry:.2f} → {move.later:.2f}　{move.ret_pct:+.2f}%</b></div>'
    )


def _universe_line(uni: DayUniverse, hit_count: int) -> str:
    drops = []
    if uni.price_dropped:
        drops.append(f"股價濾掉 {uni.price_dropped}")
    drops.append(f"ETF {uni.etf_dropped}")
    drops.append(f"金融 {uni.financial_dropped}")
    drops.append(f"電信 {uni.telecom_dropped}")
    return (
        f"成交額前 {len(uni.universe)} → "
        + "、".join(drops)
        + f" → 掃描 {len(uni.candidates)} → 通知 {hit_count} 則"
    )


def _lead_block(result: BacktestResult) -> str:
    short = _result_side(result) == "short"
    top = getattr(result, "top", 100)
    pool = f"每天上市＋上櫃成交額前 {top}"
    if result.signal_tf == "15m":
        if short:
            return f"""
    <div class="banner">每檔一張圖：上五分K、中十五分K、下小時K、最下日K（十五分與小時由五分合成，日K另抓 Yahoo 日線）</div>
    <p class="lead">
      同一套台股掃描池：{pool}，濾掉 ETF、金融股、電信股與收盤價 500 以上。
      十五分K <strong>MA5 &lt; MA10 &lt; MA20 且往下</strong>，
      <strong>當根收盤剛跌破十五分 MA240</strong>（前一根尚未跌破），
      且這根收盤必須低於 MA5／10／20／240。
      開盤第一根十五分跳空跌破也算。
      <strong>均線只數交易日 K 棒</strong>（週末／休市沒有 K 就不算），圖上 K 棒等距排列，換日會標日期並畫虛線。
      最下面是 <strong>Yahoo 日K</strong>（約兩年，含日線 MA5／10／20／60／200）方便對照。
      K 棒漲紅跌綠。
    </p>"""
        return f"""
    <div class="banner">每檔一張圖：上五分K、中十五分K、下小時K、最下日K（十五分與小時由五分合成，日K另抓 Yahoo 日線）</div>
    <p class="lead">
      同一套台股掃描池：{pool}，濾掉 ETF、金融股、電信股與收盤價 500 以上。
      十五分K <strong>MA5 &gt; MA10 &gt; MA20 且往上</strong>，
      <strong>當根收盤剛站上十五分 MA240</strong>（前一根尚未站上），
      且這根收盤必須高於 MA5／10／20／240。
      開盤第一根十五分跳空站上也算。
      <strong>均線只數交易日 K 棒</strong>（週末／休市沒有 K 就不算），圖上 K 棒等距排列，換日會標日期並畫虛線。
      最下面是 <strong>Yahoo 日K</strong>（約兩年，含日線 MA5／10／20／60／200）方便對照。
      K 棒漲紅跌綠。
    </p>"""
    if short:
        return f"""
    <div class="banner">每檔一張圖：上五分K、中十五分K、下小時K、最下日K（十五分與小時由五分合成，日K另抓 Yahoo 日線）</div>
    <p class="lead">
      同一套台股掃描池：{pool}，濾掉 ETF、金融股、電信股與收盤價 500 以上。
      五分K <strong>MA5 &lt; MA10 &lt; MA20 且往下</strong>，
      <strong>當根收盤剛跌破五分 MA240</strong>（前一根尚未跌破），
      且這根收盤必須低於 MA5／10／20／240。開盤第一根跳空跌破也算。
      <strong>均線只數交易日 K 棒</strong>（週末／休市沒有 K 就不算），圖上 K 棒等距排列，換日會標日期並畫虛線。
      最下面是 <strong>Yahoo 日K</strong>（約兩年，含日線 MA5／10／20／60／200）方便對照。
      K 棒漲紅跌綠。
    </p>"""
    return f"""
    <div class="banner">每檔一張圖：上五分K、中十五分K、下小時K、最下日K（十五分與小時由五分合成，日K另抓 Yahoo 日線）</div>
    <p class="lead">
      同一套台股掃描池：{pool}，濾掉 ETF、金融股、電信股與收盤價 500 以上。
      五分K <strong>MA5 &gt; MA10 &gt; MA20 且往上</strong>，
      <strong>當根收盤剛站上五分 MA240</strong>（前一根尚未站上），
      且這根收盤必須高於 MA5／10／20／240。開盤第一根跳空站上也算。
      <strong>均線只數交易日 K 棒</strong>（週末／休市沒有 K 就不算），圖上 K 棒等距排列，換日會標日期並畫虛線。
      最下面是 <strong>Yahoo 日K</strong>（約兩年，含日線 MA5／10／20／60／200）方便對照。
      K 棒漲紅跌綠。
    </p>"""


def _chips_html(result: BacktestResult) -> str:
    top = getattr(result, "top", 100)
    if _result_side(result) == "short":
        common = f"""
      <span class="chip">不含 ETF</span>
      <span class="chip">不含金融股</span>
      <span class="chip">不含電信股</span>
      <span class="chip">成交額前 {top}</span>
      <span class="chip">股價 &lt; 500</span>
      <span class="chip">空方</span>
      <span class="chip">MA5 &lt; 10 &lt; 20 往下</span>
      <span class="chip">當根收盤跌破 MA240</span>
      <span class="chip">收盤 &lt; 所有均線</span>"""
    else:
        common = f"""
      <span class="chip">不含 ETF</span>
      <span class="chip">不含金融股</span>
      <span class="chip">不含電信股</span>
      <span class="chip">成交額前 {top}</span>
      <span class="chip">股價 &lt; 500</span>
      <span class="chip">MA5 &gt; 10 &gt; 20 往上</span>
      <span class="chip">當根收盤站上 MA240</span>
      <span class="chip">收盤 &gt; 所有均線</span>"""
    if result.signal_tf == "15m":
        return f"""
      <span class="chip">十五分K</span>{common}
      <span class="chip">五分K對照</span>
      <span class="chip">小時K對照</span>
      <span class="chip">日K對照</span>"""
    return f"""
      <span class="chip">五分K</span>{common}
      <span class="chip">十五分K對照</span>
      <span class="chip">小時K對照</span>
      <span class="chip">日K對照</span>"""


def save_backtest_html(result: BacktestResult, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    chart_rel = Path("charts") / out.stem
    chart_dir = out.parent / chart_rel
    if chart_dir.exists():
        shutil.rmtree(chart_dir)
    chart_dir.mkdir(parents=True, exist_ok=True)
    image_base = _github_raw_base(out.parent)
    out.write_text(
        _render(result, chart_rel=chart_rel, chart_dir=chart_dir, image_base=image_base),
        encoding="utf-8",
    )
    return out


def _render(
    result: BacktestResult,
    *,
    chart_rel: Path,
    chart_dir: Path,
    image_base: str | None,
) -> str:
    scanned = result.scanned_at.strftime("%Y-%m-%d %H:%M:%S")
    start, end = result.days[0], result.days[-1]
    prefix = "空方" if _result_side(result) == "short" else ""
    if result.signal_tf == "15m":
        title = f"台股{prefix}十五分K回測 {start.isoformat()}～{end.isoformat()}"
    else:
        title = f"台股{prefix}五分K回測 {start.isoformat()}～{end.isoformat()}"
    day_chips = "".join(
        f'<span class="chip">{weekday_zh(day)} {day.isoformat()} · {len(result.hits_on(day))} 則</span>'
        for day in result.days
    )
    sections = []
    card_no = 0
    for day in result.days:
        uni = result.universes[day]
        day_hits = result.hits_on(day)
        cards = []
        for hit in day_hits:
            card_no += 1
            cards.append(
                _hit_card(
                    card_no,
                    hit,
                    chart_rel=chart_rel,
                    chart_dir=chart_dir,
                    image_base=image_base,
                    signal_tf=result.signal_tf,
                )
            )
        body = "\n".join(cards) or '<p class="empty">這天沒有符合條件的通知。</p>'
        sections.append(
            f"""
    <section class="day">
      <h2>{weekday_zh(day)} {day.isoformat()}</h2>
      <p class="lead">{_universe_line(uni, len(day_hits))}</p>
      {body}
    </section>"""
        )
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0b0e11;
      --card: #161b22;
      --line: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --up: #ff5c7a;
      --ok: #7ee787;
      --chip: #21262d;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif;
      -webkit-font-smoothing: antialiased;
    }}
    .page {{ max-width: 760px; margin: 0 auto; padding: 16px 12px 40px; }}
    h1 {{ font-size: 1.2rem; margin: 0 0 6px; }}
    h2 {{ font-size: 1.05rem; margin: 22px 0 8px; }}
    .lead {{ color: var(--muted); font-size: .9rem; line-height: 1.55; margin: 0 0 12px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
    .chip {{
      background: var(--chip); border: 1px solid var(--line); border-radius: 999px;
      padding: 4px 10px; font-size: 12px; color: var(--muted);
    }}
    .legend {{
      display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--muted);
      margin: 0 0 12px;
    }}
    .swatch {{ display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 4px; }}
    .summary {{
      background: var(--card); border: 1px solid var(--line); border-radius: 14px;
      padding: 12px 14px; margin-bottom: 14px; font-size: .9rem; line-height: 1.65;
      color: var(--muted);
    }}
    .summary .ok {{ color: var(--ok); font-weight: 700; font-size: 1.05rem; }}
    .row .win {{ color: var(--ok); }}
    .row .lose {{ color: var(--up); }}
    .card {{
      background: var(--card); border: 1px solid var(--line); border-radius: 14px;
      padding: 14px 10px 10px; margin: 0 0 14px; color: inherit;
    }}
    .top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; padding: 0 6px; }}
    .name {{ font-weight: 700; font-size: 1.05rem; }}
    .sym a {{ color: var(--muted); font-weight: 500; margin-left: 6px; font-size: .9rem; text-decoration: none; }}
    .price {{ color: var(--up); font-weight: 700; white-space: nowrap; }}
    .row {{ display: flex; justify-content: space-between; gap: 8px; margin-top: 6px; font-size: .9rem; color: var(--muted); padding: 0 6px; }}
    .row b {{ color: var(--text); font-weight: 600; }}
    .chart {{ margin-top: 6px; }}
    .chart img {{ width: 100%; height: auto; display: block; border-radius: 8px; }}
    .banner {{
      background: #3d2a00; border: 1px solid #fbbf24; color: #fde68a;
      border-radius: 12px; padding: 10px 12px; margin: 0 0 14px;
      font-size: .95rem; line-height: 1.5; font-weight: 700;
    }}
    .chart-label {{
      font-size: 13px; color: #fbbf24; font-weight: 700;
      padding: 10px 6px 2px;
    }}
    .empty {{ color: var(--muted); }}
    table.trades {{
      width: 100%; border-collapse: collapse; font-size: 13px; margin: 8px 0 18px;
    }}
    table.trades th, table.trades td {{
      border-bottom: 1px solid var(--line); padding: 6px 4px; text-align: left;
      white-space: nowrap;
    }}
    table.trades th {{ color: var(--muted); font-weight: 600; }}
    .page {{ overflow-x: auto; }}
    footer {{ color: var(--muted); font-size: 12px; margin-top: 18px; line-height: 1.5; }}
  </style>
</head>
<body>
  <div class="page">
    <h1>{html.escape(title)}</h1>
    {_lead_block(result)}
    <div class="chips">
      {_chips_html(result)}
      {day_chips}
    </div>
    <div class="legend">
      <span><i class="swatch" style="background:#ffa726"></i>MA5</span>
      <span><i class="swatch" style="background:#ffeb3b"></i>MA10</span>
      <span><i class="swatch" style="background:#66bb6a"></i>MA20</span>
      <span><i class="swatch" style="background:#00e5ff"></i>MA60</span>
      <span><i class="swatch" style="background:#ce93d8"></i>MA240</span>
    </div>
    <div class="summary">
      {len(result.days)} 個交易日共通知 <span class="ok">{len(result.hits)}</span> 則<br/>
      {_hour_later_summary_html(result)}
      掃描時間 {html.escape(scanned)}（台北）<br/>
      資料：證交所／櫃買盤後成交額 ＋ Yahoo 五分K。只算 09:00–13:30。
    </div>
    {_trades_table(result)}
    {''.join(sections)}
    <footer>僅供研究，不構成投資建議。代號可開 Yahoo 報價。</footer>
  </div>
</body>
</html>
"""


def _hit_card(
    index: int,
    hit: BacktestHit,
    *,
    chart_rel: Path,
    chart_dir: Path,
    image_base: str | None,
    signal_tf: str = "5m",
) -> str:
    s = hit.stock
    snap = hit.snapshot
    chg = ""
    if s.change_percent is not None:
        chg = f" {s.change_percent:+.2f}%"
    ts = snap.timestamp.strftime("%H:%M")
    url = f"https://tw.stock.yahoo.com/quote/{html.escape(s.symbol)}"
    chart = _chart_img(hit, chart_rel=chart_rel, chart_dir=chart_dir, image_base=image_base)
    extra_rows = ""
    if signal_tf != "15m" and (
        snap.m15_close is not None
        and snap.m15_ma5 is not None
        and snap.m15_ma10 is not None
        and snap.m15_ma20 is not None
    ):
        extra_rows += (
            f'<div class="row"><span>十五分K / MA5 10 20</span>'
            f"<b>{snap.m15_close:.2f} &gt; {snap.m15_ma5:.2f} / {snap.m15_ma10:.2f} / {snap.m15_ma20:.2f}</b></div>"
        )
        if snap.m15_ma240 is not None and snap.m15_above_ma240_minutes is not None:
            extra_rows += (
                f'<div class="row"><span>十五分K / MA240</span>'
                f"<b>{snap.m15_close:.2f} &gt; {snap.m15_ma240:.2f}　已在上 {snap.m15_above_ma240_minutes} 分</b></div>"
            )
    if signal_tf == "15m" and snap.hourly_close_above_short_mas:
        extra_rows += (
            f'<div class="row"><span>小時K / MA5 10 20</span>'
            f"<b>{snap.h1_close:.2f} &gt; {snap.h1_ma5:.2f} / {snap.h1_ma10:.2f} / {snap.h1_ma20:.2f}</b></div>"
        )
    elif snap.h1_close is not None and snap.h1_ma20 is not None:
        extra_rows += (
            f'<div class="row"><span>小時K / MA20</span>'
            f"<b>{snap.h1_close:.2f} &gt; {snap.h1_ma20:.2f}</b></div>"
        )
    extra_rows += _hour_later_row(hour_later_for_hit(hit))
    extra_rows += _daily_ma_row(hit)
    short = getattr(snap, "side", "long") == "short"
    if signal_tf == "15m":
        stand_label = "十五分跌破時間" if short else "十五分站上時間"
    else:
        stand_label = "五分跌破時間" if short else "五分站上時間"
    cmp = "&lt;" if short else "&gt;"
    prev_cmp = "≥" if short else "≤"
    return f"""
    <article class="card">
      <div class="top">
        <div class="name">{index}. {html.escape(s.name)}<span class="sym"><a href="{url}" target="_blank" rel="noopener">{html.escape(s.symbol)}</a></span></div>
        <div class="price">{s.price:.2f}{html.escape(chg)}</div>
      </div>
      <div class="row"><span>{stand_label}</span><b>{ts}</b></div>
      <div class="row"><span>收盤 / MA240</span><b>{snap.close:.2f} {cmp} {snap.ma240:.2f}</b></div>
      <div class="row"><span>收盤 vs 均線</span><b>{snap.close:.2f} {cmp} MA5 {snap.ma5:.2f} / 10 {snap.ma10:.2f} / 20 {snap.ma20:.2f}</b></div>
      <div class="row"><span>均線發散</span><b>MA5/MA20 {snap.ribbon_fan_pct:+.2f}%　5–10 {snap.gap_5_10_pct:.2f}%　10–20 {snap.gap_10_20_pct:.2f}%</b></div>
      {extra_rows}
      <div class="row"><span>前收 / 前MA240</span><b>{snap.prev_close:.2f} {prev_cmp} {snap.prev_ma240:.2f}</b></div>
      <div class="row"><span>成交額排名</span><b>#{s.rank} · {s.turnover/1e8:.2f} 億</b></div>
      <div class="chart-label">▼ 同一張圖：上＝五分K　中＝十五分K　下＝小時K　最下＝日K</div>
      <div class="chart">{chart}</div>
    </article>
"""


def _chart_img(
    hit: BacktestHit,
    *,
    chart_rel: Path,
    chart_dir: Path,
    image_base: str | None,
) -> str:
    png = render_stacked_png(hit)
    if not png:
        return '<p class="empty">無 K 線資料</p>'
    stamp = hit.snapshot.timestamp.strftime("%H%M")
    fname = f"{hit.day.isoformat()}-{_safe_symbol(hit.stock.symbol)}-{stamp}-stack.png"
    (chart_dir / fname).write_bytes(png)
    rel = f"{chart_rel.as_posix()}/{fname}"
    src = html.escape(f"{image_base}{rel}" if image_base else rel)
    alt = html.escape(f"{hit.stock.name} {hit.stock.symbol} 五分K＋十五分K＋小時K＋日K")
    return f'<img alt="{alt}" src="{src}"/>'


def _chart_frame(hit: BacktestHit, timeframe: str) -> pd.DataFrame | None:
    if hit.frame is None or hit.frame.empty:
        return None
    if timeframe == "15m":
        return resample_ohlcv(hit.frame, "15min")
    if timeframe == "1h":
        return resample_ohlcv(hit.frame, "1h")
    if timeframe == "1d":
        if hit.daily is None or hit.daily.empty:
            return None
        return hit.daily
    return hit.frame


def render_stacked_png(hit: BacktestHit) -> bytes | None:
    """一張圖：上五分K、中十五分K、下小時K、最下日K。"""
    fig, axes = plt.subplots(4, 1, figsize=(8.4, 14.8), dpi=130)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "上：五分K　　中：十五分K　　下：小時K　　最下：日K",
        color="#7ee787",
        fontsize=13,
        fontproperties=_FONT,
        y=0.995,
    )
    if not _draw_panel(axes[0], hit, "5m"):
        plt.close(fig)
        return None
    _draw_or_empty(axes[1], hit, "15m", "無十五分 K 線資料")
    _draw_or_empty(axes[2], hit, "1h", "無小時 K 線資料")
    _draw_or_empty(axes[3], hit, "1d", "無日 K 線資料")
    fig.tight_layout(pad=0.45, h_pad=1.0, rect=(0, 0, 1, 0.97))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return buf.getvalue()


def _draw_or_empty(ax, hit: BacktestHit, timeframe: str, empty_text: str) -> None:
    if _draw_panel(ax, hit, timeframe):
        return
    ax.set_facecolor(BG)
    ax.text(0.5, 0.5, empty_text, ha="center", va="center", color=FG, fontproperties=_FONT)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)


def render_k_chart_png(hit: BacktestHit, timeframe: str = "5m") -> bytes | None:
    fig, ax = plt.subplots(figsize=(8.4, 3.8), dpi=130)
    fig.patch.set_facecolor(BG)
    if not _draw_panel(ax, hit, timeframe):
        plt.close(fig)
        return None
    fig.tight_layout(pad=0.35)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return buf.getvalue()


def _draw_panel(ax, hit: BacktestHit, timeframe: str) -> bool:
    frame = _chart_frame(hit, timeframe)
    if frame is None or frame.empty:
        return False
    work = add_moving_averages(frame)
    mark_ts = _panel_mark(hit, timeframe, work)
    if timeframe != "1d":
        work = work[work.index < mark_ts.normalize() + pd.Timedelta(days=1)]
    before, after = CHART_BARS.get(timeframe, CHART_BARS["5m"])
    exit_move = hour_later_for_hit(hit) if timeframe != "1d" else None
    if exit_move is not None:
        exit_ts = _align_ts(pd.Timestamp(exit_move.later_ts), work.index)
        loc_m = int(work.index.get_indexer([mark_ts], method="nearest")[0])
        loc_x = int(work.index.get_indexer([exit_ts], method="nearest")[0])
        if loc_m >= 0 and loc_x >= loc_m:
            after = max(after, loc_x - loc_m + 2)
    window = _window_around(work, mark_ts, before=before, after=after)
    if window.empty:
        return False

    n = len(window)
    xs = list(range(n))
    ax.set_facecolor(BG)
    body_w = 0.7
    if timeframe != "1d":
        for i in range(1, n):
            if pd.Timestamp(window.index[i]).date() != pd.Timestamp(window.index[i - 1]).date():
                ax.axvline(i - 0.5, color="#8b949e", linewidth=0.9, linestyle="--", alpha=0.55, zorder=1)
    for i, (_, row) in enumerate(window.iterrows()):
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        color = UP if c >= o else DOWN
        ax.vlines(i, l, h, color=color, linewidth=0.9, zorder=2)
        body = abs(c - o)
        if body < 1e-9:
            body = max((h - l) * 0.04, 1e-6)
        ax.add_patch(
            Rectangle(
                (i - body_w / 2, min(o, c)),
                body_w,
                body,
                facecolor=color,
                edgecolor=color,
                linewidth=0.4,
                zorder=3,
            )
        )

    for period, color in MA_COLORS.items():
        col = f"ma{period}"
        if col not in window.columns:
            continue
        vals = window[col].astype(float)
        if vals.notna().sum() == 0:
            continue
        if period == 60:
            width = 2.6
        elif period == 240 or (period == 20 and timeframe == "1h"):
            width = 2.4
        else:
            width = 1.35
        ax.plot(
            xs,
            vals,
            color=color,
            linewidth=width,
            label=f"MA{period}",
            zorder=4,
            solid_capstyle="round",
        )

    loc = int(window.index.get_indexer([mark_ts], method="nearest")[0])
    if 0 <= loc < n:
        ax.scatter(
            [loc],
            [float(window["close"].iloc[loc])],
            marker="^",
            s=70,
            color="#7ee787",
            zorder=5,
            label="進場",
        )
    if exit_move is not None:
        exit_ts = _align_ts(pd.Timestamp(exit_move.later_ts), window.index)
        xloc = int(window.index.get_indexer([exit_ts], method="nearest")[0])
        if 0 <= xloc < n:
            bar_ts = pd.Timestamp(window.index[xloc])
            bar_sec = {"5m": 5, "15m": 15, "1h": 60}.get(timeframe, 5) * 60
            if abs((bar_ts - exit_ts).total_seconds()) <= bar_sec:
                ax.scatter(
                    [xloc],
                    [float(window["close"].iloc[xloc])],
                    marker="v",
                    s=70,
                    color="#ffb020",
                    zorder=6,
                    label="一小時出場",
                )

    ref = float(hit.snapshot.close) if hit.snapshot.close else float(window["close"].iloc[-1])
    ax.set_ylim(*_axis_ylim(window, ref, min_span_pct=0.03))
    ax.set_xlim(-1, n)
    bar_time = (
        pd.Timestamp(window.index[loc]).strftime("%m/%d" if timeframe == "1d" else "%H:%M")
        if 0 <= loc < n
        else hit.snapshot.timestamp.strftime("%m/%d" if timeframe == "1d" else "%H:%M")
    )
    if timeframe == "1h":
        title = f"▼ 小時K（由五分合成）  {hit.stock.name} {hit.stock.symbol}  {bar_time}"
        title_color = "#7dd3fc"
        title_size = 12
    elif timeframe == "15m":
        title = f"▼ 十五分K（由五分合成）  {hit.stock.name} {hit.stock.symbol}  {bar_time}"
        title_color = "#fbbf24"
        title_size = 12
    elif timeframe == "1d":
        title = f"▼ 日K  {hit.stock.name} {hit.stock.symbol}  {bar_time}"
        title_color = "#e879f9"
        title_size = 12
    else:
        title = f"▲ 五分K  {hit.stock.name} {hit.stock.symbol}  {bar_time}"
        title_color = FG
        title_size = 11
    ax.set_title(title, color=title_color, fontsize=title_size, pad=8, fontproperties=_FONT)
    ax.tick_params(colors="#9aa4b2", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["left"].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.legend(
        loc="upper left",
        fontsize=8,
        frameon=False,
        labelcolor=FG,
        ncol=6,
        prop=_FONT,
    )
    ticks, labels = (
        _daily_tick_labels(window.index) if timeframe == "1d" else _session_tick_labels(window.index)
    )
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    return True


def _align_ts(ts: pd.Timestamp, idx: pd.DatetimeIndex) -> pd.Timestamp:
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        return ts.tz_convert(idx.tz) if ts.tzinfo else ts.tz_localize(idx.tz)
    if ts.tzinfo is not None:
        return ts.tz_localize(None)
    return ts


def _panel_mark(hit: BacktestHit, timeframe: str, work: pd.DataFrame) -> pd.Timestamp:
    ts = pd.Timestamp(hit.snapshot.timestamp)
    idx = work.index
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        ts = ts.tz_convert(idx.tz) if ts.tzinfo else ts.tz_localize(idx.tz)
    elif ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    if timeframe == "1d":
        day = ts.date()
        matched = [stamp for stamp in idx if pd.Timestamp(stamp).date() == day]
        return pd.Timestamp(matched[0]) if matched else ts.normalize()
    freq = _PANEL_FREQ.get(timeframe, "5min")
    return ts.floor(freq)


def _daily_ma_row(hit: BacktestHit) -> str:
    if hit.daily is None or hit.daily.empty:
        return ""
    work = add_moving_averages(hit.daily)
    mark = _panel_mark(hit, "1d", work)
    loc = int(work.index.get_indexer([mark], method="nearest")[0])
    if loc < 0:
        return ""
    row = work.iloc[loc]
    parts = [f"{float(row['close']):.2f}"]
    for name in ("ma5", "ma10", "ma20", "ma60", "ma240"):
        val = row.get(name)
        parts.append("—" if val is None or pd.isna(val) else f"{float(val):.2f}")
    return (
        f'<div class="row"><span>日K / MA5 10 20 60 240</span>'
        f"<b>{parts[0]}　MA {parts[1]} / {parts[2]} / {parts[3]} / {parts[4]} / {parts[5]}</b></div>"
    )


def _daily_tick_labels(index: pd.DatetimeIndex) -> tuple[list[int], list[str]]:
    n = len(index)
    if n == 0:
        return [], []
    ticks = {0, n - 1}
    step = max(1, n // 6)
    ticks.update(range(0, n, step))
    ordered = sorted(ticks)
    return ordered, [pd.Timestamp(index[i]).strftime("%m/%d") for i in ordered]


def _session_tick_labels(index: pd.DatetimeIndex) -> tuple[list[int], list[str]]:
    """換日的刻度帶日期，避免週五 13:00 旁邊的週一只寫 09:00、看起來像沒扣假日。"""
    n = len(index)
    if n == 0:
        return [], []
    dates = [pd.Timestamp(ts).date() for ts in index]
    ticks = {0, n - 1}
    for i in range(1, n):
        if dates[i] != dates[i - 1]:
            ticks.add(i)
    step = max(1, n // 6)
    ticks.update(range(0, n, step))
    ordered = sorted(ticks)
    labels: list[str] = []
    prev_date = None
    for i in ordered:
        ts = pd.Timestamp(index[i])
        day = ts.date()
        clock = ts.strftime("%H:%M")
        if prev_date is None or day != prev_date:
            labels.append(f"{ts.strftime('%m/%d')}\n{clock}")
        else:
            labels.append(clock)
        prev_date = day
    return ordered, labels



def _axis_ylim(
    window: pd.DataFrame,
    ref_price: float,
    min_span_pct: float = 0.03,
) -> tuple[float, float]:
    lows: list[float] = [float(window["low"].min())]
    highs: list[float] = [float(window["high"].max())]
    for col in ("ma5", "ma10", "ma20", "ma60", "ma240"):
        if col not in window.columns:
            continue
        series = window[col].astype(float)
        if series.notna().any():
            lows.append(float(series.min()))
            highs.append(float(series.max()))
    lo, hi = min(lows), max(highs)
    if not (lo < hi):
        pad = abs(ref_price) * 0.01 or 1.0
        return lo - pad, hi + pad
    span = hi - lo
    min_span = abs(ref_price) * min_span_pct if ref_price else 0.0
    if span < min_span:
        mid = (lo + hi) / 2.0
        lo = mid - min_span / 2.0
        hi = mid + min_span / 2.0
        span = min_span
    pad = span * 0.04
    return lo - pad, hi + pad


def _window_around(df: pd.DataFrame, ts: pd.Timestamp, before: int = 36, after: int = 8) -> pd.DataFrame:
    if df.empty:
        return df
    loc = df.index.get_indexer([ts], method="nearest")[0]
    if loc < 0:
        return df.iloc[-44:]
    start = max(0, int(loc) - before)
    end = min(len(df), int(loc) + after + 1)
    return df.iloc[start:end]


def _safe_symbol(symbol: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ".-_" else "_" for ch in symbol)


def _github_raw_base(page_dir: Path) -> str | None:
    try:
        root = Path(
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=page_dir,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        remote = subprocess.check_output(
            ["git", "remote", "get-url", "origin"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    parsed = _parse_github_owner_repo(remote)
    if parsed is None or not branch or branch == "HEAD":
        return None
    owner, repo = parsed
    rel = page_dir.resolve().relative_to(root).as_posix().strip("/")
    prefix = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/"
    return f"{prefix}{rel}/" if rel != "." else prefix


def _parse_github_owner_repo(remote: str) -> tuple[str, str] | None:
    text = re.sub(r"^git@", "https://", remote)
    text = text.replace("github.com:", "github.com/")
    match = re.search(r"github.com[:/](?P<owner>[^/]+)/(?P<repo>[^/]+?)(?:\\.git)?$", text)
    if not match:
        return None
    return match.group("owner"), match.group("repo")
