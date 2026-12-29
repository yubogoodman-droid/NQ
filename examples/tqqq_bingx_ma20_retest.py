"""BingX TQQQ 永續，同一套 1 分 K 破底翻。只回測，不下單。

NQ 點數門檻先除以 27000 變成百分比，再乘 3 套到 TQQQ（3 倍槓桿）。
均線長度、K 棒數、美東時段不乘 3。價格先取對數，讓固定點數門檻等於固定百分比。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "examples"))

from nq.ma20_retest import (  # noqa: E402
    Signal,
    TradeResult,
    detect_kwargs,
    detect_signals,
    drop_open_end_trades,
    simulate,
    simulate_kwargs,
)
from nq_5m_ma20_retest import _setup_mpl  # noqa: E402

ET = ZoneInfo("America/New_York")
TPE = ZoneInfo("Asia/Taipei")
NQ_REF = 27000.0
LEVERAGE = 3.0
SYMBOL = "NCSKTQQQ2USD-USDT"
API = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
RAW = (
    "https://raw.githubusercontent.com/yubogoodman-droid/NQ/"
    "cursor/1m-right-shoulder-ma20-d3c2/docs/tqqq-bingx-ma20-retest-202609/"
)

# 1m 點數門檻。百分比 = 點數 / 27000 × 槓桿。
POINT_RULES = [
    ("跌破近 2 小時低點", 10.0),
    ("離開 MA20 的緩衝", 6.0),
    ("低點可高於 MA20", 8.0),
    ("低點可刺穿 MA20", 20.0),
    ("收盤跌破 MA20 整波失敗", 40.0),
    ("停損在右肩低點下", 10.0),
    ("單筆風險下限", 20.0),
    ("單筆風險上限", 100.0),
    ("貼下彎 5 分 MA60", 40.0),
    ("夾在下彎 5 分 MA20/MA30", 45.0),
    ("遠低於下彎 5 分 MA20", 45.0),
    ("追在下彎 5 分 MA20 上", 35.0),
    ("噴離 5 分 MA20", 120.0),
    ("5 分 MA20 走平斜率", -5.0),
    ("5 分 MA20 蓋子斜率", -15.0),
    ("5 分均線糾結間距", 25.0),
    ("右肩至少拉回", 25.0),
    ("大陰線整波作廢", 30.0),
    ("大陰線這根不進", 20.0),
    ("前一根收盤離 MA20", 50.0),
    ("收盤可高於 MA20", 20.0),
    ("大陰線確認額外低點", 8.0),
    ("大陰線確認額外收盤", 12.0),
]


def pct(points: float, leverage: float = LEVERAGE) -> float:
    return points / NQ_REF * leverage * 100.0


def fetch_klines(start: datetime, end: datetime) -> pd.DataFrame:
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    step = 1440 * 60 * 1000
    rows: list[dict] = []
    cur = start_ms
    while cur < end_ms:
        nxt = min(cur + step, end_ms)
        q = urllib.parse.urlencode(
            {
                "symbol": SYMBOL,
                "interval": "1m",
                "startTime": cur,
                "endTime": nxt,
                "limit": 1440,
            }
        )
        with urllib.request.urlopen(API + "?" + q, timeout=30) as resp:
            payload = json.load(resp)
        if payload.get("code") not in (0, "0", None):
            raise RuntimeError(payload)
        rows.extend(payload.get("data") or [])
        cur = nxt
        time.sleep(0.12)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"].astype("int64"), unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df = df.drop_duplicates("time").sort_values("time")
    return df.set_index("time")


def to_et(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "time" in out.columns:
        out["time"] = pd.to_datetime(out["time"], utc=True)
        out = out.set_index("time")
    elif out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    out.index = out.index.tz_convert(ET)
    return out.rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )[["Open", "High", "Low", "Close", "Volume"]]


def to_synth(df: pd.DataFrame, leverage: float) -> pd.DataFrame:
    """對數價格 × (27000 / 槓桿)。既有點數門檻因此等於該百分比的對數報酬。"""
    scale = NQ_REF / leverage
    out = df.copy()
    for col in ("Open", "High", "Low", "Close"):
        out[col] = np.log(df[col].clip(lower=1e-9)) * scale
    return out


def inv_price(synth: float, leverage: float) -> float:
    return float(np.exp(synth / (NQ_REF / leverage)))


def run(df: pd.DataFrame, leverage: float):
    syn = to_synth(df, leverage)
    sigs = detect_signals(syn, **detect_kwargs("1m", session="rth"))
    trades = simulate(syn, sigs, **simulate_kwargs("1m"))
    trades, open_trades = drop_open_end_trades(syn, trades, 180)
    return syn, trades, open_trades


def in_window(ts: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    tpe = ts.tz_convert(TPE)
    return start <= tpe < end


def real_trade(df: pd.DataFrame, trade: TradeResult, leverage: float) -> TradeResult:
    def px(x: float) -> float:
        return inv_price(x, leverage)

    sig = trade.signal
    real_sig = Signal(
        break_idx=sig.break_idx,
        trough_idx=sig.trough_idx,
        reclaim_idx=sig.reclaim_idx,
        entry_idx=sig.entry_idx,
        entry_price=px(sig.entry_price),
        stop_price=px(sig.stop_price),
        target_price=px(sig.target_price),
        break_low=px(sig.break_low),
        support=px(sig.support),
        ma5=px(sig.ma5),
        ma10=px(sig.ma10),
        ma20=px(sig.ma20),
        ma60=px(sig.ma60),
        ma60_5m=px(sig.ma60_5m) if sig.ma60_5m else 0.0,
        ma60_5m_slope=sig.ma60_5m_slope,
        ma20_5m=px(sig.ma20_5m) if sig.ma20_5m else 0.0,
        ma20_5m_slope=sig.ma20_5m_slope,
        ma30_5m=px(sig.ma30_5m) if sig.ma30_5m else 0.0,
        ma30_5m_slope=sig.ma30_5m_slope,
        quality=sig.quality,
        quality_score=sig.quality_score,
    )
    entry = px(trade.entry_price)
    exit_p = px(trade.exit_price)
    return TradeResult(
        signal=real_sig,
        entry_idx=trade.entry_idx,
        exit_idx=trade.exit_idx,
        entry_price=entry,
        exit_price=exit_p,
        stop_price=px(trade.stop_price),
        target_price=px(trade.target_price),
        pnl_points=(exit_p - entry) / entry * 100.0,
        exit_reason=trade.exit_reason,
        quality=trade.quality,
    )


def trade_stats(rows: list[dict]) -> dict:
    n = len(rows)
    pnls = [r["pnl"] for r in rows]
    rs = [r["r"] for r in rows]
    eq = peak = max_dd = 0.0
    for pnl in pnls:
        eq += pnl
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
    wins = sum(1 for p in pnls if p > 0)
    return {
        "n": n,
        "wins": wins,
        "losses": sum(1 for p in pnls if p < 0),
        "flats": sum(1 for p in pnls if p == 0),
        "win_rate": 100.0 * wins / n if n else 0.0,
        "total": sum(pnls),
        "total_r": sum(rs),
        "avg": sum(pnls) / n if n else 0.0,
        "max_loss": min(pnls) if pnls else 0.0,
        "max_dd": max_dd,
    }


REASON = {
    "target": "停利",
    "stop": "停損",
    "be_stop": "保本",
    "ma20": "收破 MA20",
    "timeout": "時間出場",
}


def draw_trade(df: pd.DataFrame, trade: TradeResult, path: Path, trade_no: int) -> None:
    plt = _setup_mpl()
    from matplotlib.patches import Ellipse, Rectangle

    sig = trade.signal
    start = max(0, sig.break_idx - 12)
    end = min(len(df) - 1, trade.exit_idx + 8)
    window = df.iloc[start : end + 1]
    xs = list(range(len(window)))
    fig, ax = plt.subplots(figsize=(10.4, 5.2), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    ax.tick_params(colors="#8aa193", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    for k in xs:
        o = float(window["Open"].iloc[k])
        h = float(window["High"].iloc[k])
        l = float(window["Low"].iloc[k])
        c = float(window["Close"].iloc[k])
        col = "#3dba7a" if c >= o else "#e35d5d"
        ax.vlines(k, l, h, color=col, lw=0.7)
        y0, y1 = min(o, c), max(o, c)
        if y1 == y0:
            y1 = y0 + max(h - l, 1e-6) * 0.15
        ax.add_patch(Rectangle((k - 0.35, y0), 0.7, y1 - y0, facecolor=col, edgecolor=col, lw=0.2))
    close = df["Close"].astype(float)
    for n, col, lw in ((20, "#f472b6", 1.8), (60, "#4ade80", 1.1)):
        ma = close.rolling(n, min_periods=n).mean().iloc[start : end + 1]
        ax.plot(xs, ma, color=col, lw=lw, label=f"MA{n}")
    ax.axhline(trade.stop_price, color="#e35d5d", ls=":", lw=1.0)
    ax.axhline(trade.target_price, color="#3dba7a", ls=":", lw=1.0)
    yspan = float(window["High"].max() - window["Low"].min()) or 1.0

    def mark(idx: int, price: float, color: str, marker: str, text: str, dy: int) -> None:
        x = idx - start
        if 0 <= x < len(window):
            ax.scatter([x], [price], s=46, color=color, marker=marker, zorder=6)
            ax.annotate(text, (x, price), textcoords="offset points", xytext=(0, dy), ha="center", color=color, fontsize=8)

    mark(sig.break_idx, sig.break_low, "#f9a8d4", "o", "破底", -14)
    mark(trade.entry_idx, trade.entry_price, "#00e676", "^", "進場", 10)
    ex = trade.entry_idx - start
    if 0 <= ex < len(window):
        ax.add_patch(
            Ellipse(
                (ex, trade.entry_price),
                width=3.2,
                height=yspan * 0.12,
                fill=False,
                edgecolor="#38bdf8",
                lw=1.6,
                zorder=7,
            )
        )
    xx = trade.exit_idx - start
    if 0 <= xx < len(window):
        ax.axvline(xx, color="#f0c14b", ls=":", lw=0.9)
        exit_color = "#00c805" if trade.pnl_points > 0 else ("#8aa193" if trade.pnl_points == 0 else "#ff5252")
        ax.scatter([xx], [trade.exit_price], s=42, color=exit_color, marker="x", zorder=6)
        ax.annotate("出場", (xx, trade.exit_price), textcoords="offset points", xytext=(8, -12), color=exit_color, fontsize=8)
    et = df.index[trade.entry_idx].tz_convert(TPE)
    xt = df.index[trade.exit_idx].tz_convert(TPE)
    sign = "+" if trade.pnl_points >= 0 else ""
    ax.set_title(
        f"#{trade_no}  {et.strftime('%m-%d %H:%M')} → {xt.strftime('%H:%M')} 台北  "
        f"{REASON.get(trade.exit_reason, trade.exit_reason)}  {sign}{trade.pnl_points:.3f}%",
        color="#e8f0ea",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc")
    step = max(1, len(window) // 6)
    ticks = list(range(0, len(window), step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([window.index[i].tz_convert(TPE).strftime("%m-%d %H:%M") for i in ticks], color="#8aa193")
    fig.tight_layout(pad=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_html(rows: list[dict], stats: dict, note: str) -> str:
    cards = []
    for r in rows:
        pnl_cls = "pnl-win" if r["pnl"] > 0 else ("pnl-flat" if r["pnl"] == 0 else "pnl-loss")
        sign = "+" if r["pnl"] >= 0 else ""
        cards.append(
            "<article class='trade-card'>"
            f"<header class='card-header'><div class='card-title'><span class='trade-no'>#{r['no']} · {REASON[r['reason']]}</span>"
            f"<span class='trade-time'>{r['entry_tpe']} → {r['exit_tpe']} 台北</span></div>"
            f"<div class='card-pnl {pnl_cls}'>{sign}{r['pnl']:.3f}%</div></header>"
            f"<pre class='trade-detail'>做多  {r['entry_et']} → {r['exit_et']} 美東\n"
            f"進場 {r['entry']:.4f}   出場 {r['exit']:.4f}\n"
            f"停損 {r['stop']:.4f}   停利 {r['target']:.4f}\n"
            f"損益 {sign}{r['pnl']:.3f}%   {r['r']:+.2f}R   風險 {r['risk']:.3f}%</pre>"
            f"<img src='img/{r['img']}' alt='#{r['no']}' style='width:100%;display:block;border-radius:10px'/>"
            "</article>"
        )
    return f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>TQQQ 永續 1m 破底翻 · 2026-09 至 12 月</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans TC",sans-serif}}
.page{{max-width:560px;margin:0 auto;padding:14px 12px 32px}}
h1{{font-size:18px;margin:0 0 6px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.55}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:18px;margin-top:4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px;margin-bottom:14px}}
.card-header{{display:flex;justify-content:space-between;gap:10px;margin-bottom:8px}}
.trade-no{{font-size:15px;font-weight:700}}
.trade-time{{display:block;font-size:12px;color:#8b949e;font-weight:400}}
.card-pnl{{font-size:16px;font-weight:700}}
.pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.trade-detail{{margin:0 0 10px;padding:10px 12px;background:#0d1117;border-radius:10px;border:1px solid #21262d;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;line-height:1.55;color:#c9d1d9;white-space:pre-wrap}}
</style></head><body><div class="page">
<section class="summary">
<h1>BingX TQQQ 永續 · 1 分 K 破底翻</h1>
<p class="muted">{note}</p>
<div class="cards">
<div class="card">筆數<b>{stats['n']}</b></div>
<div class="card">勝率<b>{stats['win_rate']:.1f}%</b></div>
<div class="card">總報酬<b class="pnl-win">{stats['total']:+.3f}%</b></div>
<div class="card">總 R<b class="pnl-win">{stats['total_r']:+.2f}</b></div>
<div class="card">平均<b>{stats['avg']:+.3f}%</b></div>
<div class="card">最大虧損<b class="pnl-loss">{stats['max_loss']:+.3f}%</b></div>
<div class="card">最大回撤<b>{stats['max_dd']:.3f}%</b></div>
</div>
<p class="muted">{stats['wins']} 勝、{stats['losses']} 負、{stats['flats']} 保本。勝率只算損益大於 0。總報酬是各筆報酬相加，不是複利。</p>
</section>
{''.join(cards)}
</div></body></html>
"""


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default="")
    p.add_argument("--out", default=str(REPO / "docs/tqqq-bingx-ma20-retest-202609"))
    args = p.parse_args()
    if args.pickle:
        raw = pd.read_pickle(args.pickle)
    else:
        raw = fetch_klines(datetime(2026, 9, 1, tzinfo=timezone.utc), datetime(2026, 12, 3, tzinfo=timezone.utc))
    df = to_et(raw)
    win_start = pd.Timestamp("2026-09-03 00:00", tz=TPE)
    win_end = pd.Timestamp("2026-12-03 00:00", tz=TPE)
    _, trades, _opens = run(df, LEVERAGE)
    kept = [t for t in trades if in_window(df.index[t.entry_idx], win_start, win_end)]
    real = [real_trade(df, t, LEVERAGE) for t in kept]
    rows = []
    for i, t in enumerate(real, 1):
        entry_ts = df.index[t.entry_idx]
        exit_ts = df.index[t.exit_idx]
        risk = (t.entry_price - t.stop_price) / t.entry_price * 100.0
        rmul = (t.exit_price - t.entry_price) / (t.entry_price - t.stop_price)
        img = f"t{i:02d}_{entry_ts.tz_convert(TPE).strftime('%m%d_%H%M')}.png"
        rows.append(
            {
                "no": i,
                "reason": t.exit_reason,
                "entry_tpe": entry_ts.tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
                "exit_tpe": exit_ts.tz_convert(TPE).strftime("%Y-%m-%d %H:%M"),
                "entry_et": entry_ts.strftime("%m-%d %H:%M"),
                "exit_et": exit_ts.strftime("%m-%d %H:%M"),
                "entry": t.entry_price,
                "exit": t.exit_price,
                "stop": t.stop_price,
                "target": t.target_price,
                "pnl": t.pnl_points,
                "r": rmul,
                "risk": risk,
                "img": img,
            }
        )
        draw_trade(df, t, Path(args.out) / "img" / img, i)
    stats = trade_stats(rows)
    note = (
        "標的 NCSKTQQQ2USD-USDT，只回測、不下單。NQ 點數 ÷ 27000 換成百分比後再 ×3，"
        "因為 TQQQ 是 3 倍槓桿；均線根數與 09:30–15:45 美東（進場到 13:00）不變。"
        "資料 2026-09-01 00:00 UTC 到 2026-12-02 23:59 UTC。進場只計 2026-09-03 00:00 到 2026-12-02 24:00 台北。"
        "缺 2026-09-04 08:00 到 09-05 08:00 台北這一天。"
    )
    out = Path(args.out)
    html = render_html(rows, stats, note)
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "view.html").write_text(html.replace("src='img/", f"src='{RAW}img/"), encoding="utf-8")
    print(
        f"n={stats['n']} WR={stats['win_rate']:.1f}% pnl={stats['total']:+.3f}% "
        f"R={stats['total_r']:+.2f} avg={stats['avg']:+.3f}% "
        f"max_loss={stats['max_loss']:+.3f}% maxDD={stats['max_dd']:.3f}%"
    )
    for r in rows:
        print(
            f"#{r['no']} {r['entry_tpe']} {REASON[r['reason']]} "
            f"{r['entry']:.4f}->{r['exit']:.4f} {r['pnl']:+.3f}% {r['r']:+.2f}R"
        )


if __name__ == "__main__":
    main()
