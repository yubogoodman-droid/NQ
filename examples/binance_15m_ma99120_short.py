#!/usr/bin/env python3
"""幣安 15 分 K：MA7 < MA14 < MA25 空頭排列，且同一根收盤同時跌破 MA99 與 MA120，做空。

訊號以收盤確認，進場價用該根收盤。均線是 SMA，對齊幣安 App 的 MA。
預設掃近 7 天流動 USDT 永續，並固定納入截圖標的 CLOUSDT。

    python3 examples/binance_15m_ma99120_short.py --days 7 --pages
    python3 examples/binance_15m_ma99120_short.py --symbol CLOUSDT --days 7
    python3 examples/test_binance_15m_ma99120_short.py
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib import font_manager

TPE = ZoneInfo("Asia/Taipei")
REPO = Path(__file__).resolve().parents[1]
PAGES = REPO / "docs" / "binance-15m-ma99120-short-7d" / "index.html"
INTERVAL = "15m"
BAR_MS = 15 * 60 * 1000
WARMUP = 130
MIN_QV = 5_000_000
KEEP = ("CLOUSDT",)
FEE_PCT = 0.08  # 來回手續費估計
RR = 2.0
MAX_HOLD = 32  # 8 小時
STOP_BUFFER = 0.001
KLINE_LIMIT = 1000
WORKERS = 10
MAX_CHARTS = 60

SESSION = requests.Session()
SESSION.headers.update(
    {"User-Agent": "Mozilla/5.0", "Clienttype": "web", "Accept": "application/json"}
)
HOSTS = ("https://www.binance.com", "https://fapi.binance.com")

MA_COLORS = {
    7: "#f0c14a",
    14: "#79c0ff",
    25: "#f472b6",
    99: "#5c6bc0",
    120: "#43a047",
}

for _fp in (
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
):
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=_fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class Signal:
    symbol: str
    bar_idx: int
    timestamp: str
    entry: float
    stop: float
    target: float
    ma7: float
    ma14: float
    ma25: float
    ma99: float
    ma120: float
    break_pct: float
    fan_pct: float
    red: bool


@dataclass
class Trade:
    signal: Signal
    exit_idx: int
    exit_time: str
    exit_price: float
    exit_reason: str
    pnl_pct: float
    pnl_net_pct: float
    fwd_1h: float | None
    fwd_4h: float | None
    fwd_8h: float | None
    fwd_24h: float | None
    mae_pct: float
    mfe_pct: float


def get_json(path: str, params: dict[str, Any] | None = None, retries: int = 6) -> Any:
    last: Exception | None = None
    for i in range(retries):
        for host in HOSTS:
            try:
                r = SESSION.get(host + path, params=params, timeout=25)
                if r.status_code in (418, 429):
                    time.sleep(1.2 * (i + 1))
                    last = RuntimeError(f"HTTP {r.status_code} {path}")
                    continue
                r.raise_for_status()
                data = r.json()
                if isinstance(data, dict) and data.get("code") not in (None, 0, 200):
                    raise RuntimeError(str(data)[:200])
                return data
            except Exception as exc:  # noqa: BLE001
                last = exc
        time.sleep(0.35 * (i + 1))
    raise RuntimeError(f"{path}: {last}")


def sma(close: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(close), np.nan)
    if len(close) < n:
        return out
    c = np.cumsum(np.insert(close.astype(float), 0, 0.0))
    out[n - 1 :] = (c[n:] - c[:-n]) / n
    return out


def klines_to_df(raw: list) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    idx = pd.to_datetime([int(r[0]) for r in raw], unit="ms", utc=True).tz_convert(TPE)
    df = pd.DataFrame(
        {
            "open": [float(r[1]) for r in raw],
            "high": [float(r[2]) for r in raw],
            "low": [float(r[3]) for r in raw],
            "close": [float(r[4]) for r in raw],
            "volume": [float(r[5]) for r in raw],
        },
        index=idx,
    )
    df.index.name = "datetime"
    return df


def fetch_klines(symbol: str, limit: int = KLINE_LIMIT) -> pd.DataFrame:
    raw = get_json(
        "/fapi/v1/klines",
        {"symbol": symbol, "interval": INTERVAL, "limit": min(limit, 1500)},
    )
    df = klines_to_df(raw)
    if df.empty:
        return df
    now_ms = int(time.time() * 1000)
    last_open = int(df.index[-1].tz_convert("UTC").timestamp() * 1000)
    if last_open + BAR_MS > now_ms:
        df = df.iloc[:-1]
    return df


def universe(min_qv: float = MIN_QV) -> list[str]:
    info = get_json("/fapi/v1/exchangeInfo")
    tickers = {t["symbol"]: t for t in get_json("/fapi/v1/ticker/24hr")}
    out: list[str] = []
    for s in info["symbols"]:
        if s.get("quoteAsset") != "USDT":
            continue
        if s.get("status") != "TRADING":
            continue
        if s.get("contractType") not in ("PERPETUAL", "TRADIFI_PERPETUAL"):
            continue
        if s.get("underlyingType") == "INDEX":
            continue
        sym = s["symbol"]
        qv = float((tickers.get(sym) or {}).get("quoteVolume") or 0)
        if qv < min_qv and sym not in KEEP:
            continue
        out.append(sym)
    for k in KEEP:
        if k not in out:
            out.append(k)
    return sorted(set(out))


def add_mas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"].to_numpy(float)
    for n in (7, 14, 25, 99, 120):
        out[f"ma{n}"] = sma(close, n)
    return out


def detect_signals(
    df: pd.DataFrame,
    symbol: str = "",
    *,
    eval_start: pd.Timestamp | None = None,
    funnel: dict[str, int] | None = None,
) -> list[Signal]:
    """收盤確認：7<14<25，且前收仍在 MA99 與 MA120 之上，本根一次收到兩條之下。"""
    if len(df) < WARMUP + 2:
        return []
    work = add_mas(df) if "ma120" not in df.columns else df
    o = work["open"].to_numpy(float)
    h = work["high"].to_numpy(float)
    c = work["close"].to_numpy(float)
    m7 = work["ma7"].to_numpy(float)
    m14 = work["ma14"].to_numpy(float)
    m25 = work["ma25"].to_numpy(float)
    m99 = work["ma99"].to_numpy(float)
    m120 = work["ma120"].to_numpy(float)

    def bump(key: str) -> None:
        if funnel is not None:
            funnel[key] = funnel.get(key, 0) + 1

    signals: list[Signal] = []
    for i in range(1, len(work)):
        vals = (m7[i], m14[i], m25[i], m99[i], m120[i], m99[i - 1], m120[i - 1])
        if np.isnan(vals).any():
            continue
        if eval_start is not None and work.index[i] < eval_start:
            continue
        bump("ready")
        stacked = m7[i] < m14[i] < m25[i]
        if stacked:
            bump("stack")
        prev_above_both = c[i - 1] > m99[i - 1] and c[i - 1] > m120[i - 1]
        now_below_both = c[i] < m99[i] and c[i] < m120[i]
        if not (prev_above_both and now_below_both):
            continue
        bump("break")
        if not stacked:
            bump("skip_stack")
            continue
        entry = float(c[i])
        stop = float(h[i]) * (1.0 + STOP_BUFFER)
        risk = stop - entry
        if risk <= 0:
            bump("skip_risk")
            continue
        cluster_hi = max(float(m99[i]), float(m120[i]))
        bump("taken")
        signals.append(
            Signal(
                symbol=symbol,
                bar_idx=i,
                timestamp=work.index[i].isoformat(),
                entry=entry,
                stop=stop,
                target=entry - RR * risk,
                ma7=float(m7[i]),
                ma14=float(m14[i]),
                ma25=float(m25[i]),
                ma99=float(m99[i]),
                ma120=float(m120[i]),
                break_pct=(cluster_hi - entry) / cluster_hi * 100.0,
                fan_pct=(float(m25[i]) / float(m7[i]) - 1.0) * 100.0,
                red=bool(c[i] < o[i]),
            )
        )
    return signals


def _fwd_short(close: np.ndarray, i: int, bars: int) -> float | None:
    j = i + bars
    if j >= len(close) or close[i] == 0:
        return None
    return (close[i] - close[j]) / close[i] * 100.0


def simulate(df: pd.DataFrame, signals: list[Signal]) -> list[Trade]:
    if df.empty or not signals:
        return []
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    open_ = df["open"].to_numpy(float)
    trades: list[Trade] = []
    busy_until = -1
    for sig in sorted(signals, key=lambda s: s.bar_idx):
        if sig.bar_idx <= busy_until:
            continue
        end = min(sig.bar_idx + MAX_HOLD, len(df) - 1)
        exit_idx = end
        exit_price = float(close[end])
        reason = "time_stop" if end == sig.bar_idx + MAX_HOLD else "eod"
        mae = 0.0
        mfe = 0.0
        for i in range(sig.bar_idx + 1, end + 1):
            adverse = (high[i] - sig.entry) / sig.entry * 100.0
            favor = (sig.entry - low[i]) / sig.entry * 100.0
            mae = max(mae, adverse)
            mfe = max(mfe, favor)
            hit_stop = high[i] >= sig.stop
            hit_tp = low[i] <= sig.target
            if hit_stop:
                exit_idx = i
                exit_price = float(open_[i]) if open_[i] > sig.stop else sig.stop
                reason = "stop_loss"
                break
            if hit_tp:
                exit_idx = i
                exit_price = float(open_[i]) if open_[i] < sig.target else sig.target
                reason = "take_profit"
                break
        busy_until = exit_idx
        pnl = (sig.entry - exit_price) / sig.entry * 100.0
        trades.append(
            Trade(
                signal=sig,
                exit_idx=exit_idx,
                exit_time=df.index[exit_idx].isoformat(),
                exit_price=float(exit_price),
                exit_reason=reason,
                pnl_pct=float(pnl),
                pnl_net_pct=float(pnl - FEE_PCT),
                fwd_1h=_fwd_short(close, sig.bar_idx, 4),
                fwd_4h=_fwd_short(close, sig.bar_idx, 16),
                fwd_8h=_fwd_short(close, sig.bar_idx, 32),
                fwd_24h=_fwd_short(close, sig.bar_idx, 96),
                mae_pct=float(mae),
                mfe_pct=float(mfe),
            )
        )
    return trades


def _fmt_px(x: float) -> str:
    if x >= 100:
        return f"{x:.2f}"
    if x >= 1:
        return f"{x:.4f}"
    return f"{x:.6f}"


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:+.2f}%"


def render_chart(df: pd.DataFrame, trade: Trade, path: Path) -> None:
    sig = trade.signal
    left = max(0, sig.bar_idx - 48)
    right = min(len(df) - 1, trade.exit_idx + 8)
    view = df.iloc[left : right + 1]
    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=110)
    fig.patch.set_facecolor("#0f1412")
    ax.set_facecolor("#0f1412")
    xs = np.arange(len(view))
    for i, (_, row) in enumerate(view.iterrows()):
        color = "#3dba7a" if row["close"] >= row["open"] else "#e35d5d"
        ax.vlines(i, row["low"], row["high"], color=color, linewidth=0.8)
        body_low = min(row["open"], row["close"])
        body_h = max(abs(row["close"] - row["open"]), (row["high"] - row["low"]) * 0.02)
        ax.add_patch(
            plt.Rectangle((i - 0.32, body_low), 0.64, body_h, facecolor=color, edgecolor=color, linewidth=0)
        )
    for n, color in MA_COLORS.items():
        col = f"ma{n}"
        if col in view.columns:
            ax.plot(xs, view[col].to_numpy(float), color=color, linewidth=1.1, label=f"MA{n}")
    entry_x = sig.bar_idx - left
    exit_x = trade.exit_idx - left
    ax.axvline(entry_x, color="#f0c14a", linewidth=0.8, alpha=0.8)
    ax.scatter([entry_x], [sig.entry], color="#f0c14a", s=28, zorder=5)
    ax.scatter([exit_x], [trade.exit_price], color="#79c0ff", s=28, zorder=5)
    ax.set_title(
        f"{sig.symbol}  15m 空  {sig.timestamp[5:16].replace('T', ' ')}  {_fmt_pct(trade.pnl_pct)}  {trade.exit_reason}",
        color="#e8f0ea",
        fontsize=11,
    )
    ax.tick_params(colors="#8aa193", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#2a3832")
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor="#c9d7cf", ncol=5)
    step = max(1, len(view) // 6)
    ticks = list(range(0, len(view), step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([view.index[i].strftime("%m-%d %H:%M") for i in ticks], rotation=0)
    ax.grid(color="#24302b", linewidth=0.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def summarize(trades: list[Trade]) -> dict[str, Any]:
    if not trades:
        return {
            "n": 0,
            "wins": 0,
            "win_rate": 0.0,
            "avg": 0.0,
            "median": 0.0,
            "sum": 0.0,
            "avg_net": 0.0,
            "sum_net": 0.0,
            "reasons": {},
        }
    pnls = [t.pnl_pct for t in trades]
    nets = [t.pnl_net_pct for t in trades]
    wins = sum(1 for p in pnls if p > 0)
    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

    def avg_fwd(attr: str) -> float | None:
        vals = [getattr(t, attr) for t in trades if getattr(t, attr) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "n": len(trades),
        "wins": wins,
        "win_rate": wins / len(trades) * 100.0,
        "avg": float(np.mean(pnls)),
        "median": float(np.median(pnls)),
        "sum": float(np.sum(pnls)),
        "avg_net": float(np.mean(nets)),
        "sum_net": float(np.sum(nets)),
        "best": float(np.max(pnls)),
        "worst": float(np.min(pnls)),
        "reasons": reasons,
        "fwd_1h": avg_fwd("fwd_1h"),
        "fwd_4h": avg_fwd("fwd_4h"),
        "fwd_8h": avg_fwd("fwd_8h"),
        "fwd_24h": avg_fwd("fwd_24h"),
        "symbols": len({t.signal.symbol for t in trades}),
    }


def write_html(
    path: Path,
    *,
    trades: list[Trade],
    stats: dict[str, Any],
    funnel: dict[str, int],
    meta: dict[str, Any],
    chart_rels: dict[int, str],
    clo_trades: list[Trade],
) -> None:
    rows = []
    for i, t in enumerate(trades, 1):
        cls = "up" if t.pnl_pct > 0 else "dn"
        rows.append(
            "<tr>"
            f"<td>{i}</td>"
            f"<td>{escape(t.signal.symbol)}</td>"
            f"<td>{escape(t.signal.timestamp[5:16].replace('T', ' '))}</td>"
            f"<td>{_fmt_px(t.signal.entry)}</td>"
            f"<td>{escape(t.exit_time[5:16].replace('T', ' '))}</td>"
            f"<td>{escape(t.exit_reason)}</td>"
            f"<td class='{cls}'>{_fmt_pct(t.pnl_pct)}</td>"
            f"<td>{_fmt_pct(t.fwd_8h)}</td>"
            "</tr>"
        )
    cards = []
    for i, t in enumerate(trades):
        rel = chart_rels.get(i)
        img = f"<img src='{escape(rel)}' alt='{escape(t.signal.symbol)}' />" if rel else ""
        cls = "up" if t.pnl_pct > 0 else "dn"
        cards.append(
            "<article class='card'>"
            f"<h3>{escape(t.signal.symbol)} <span class='{cls}'>{_fmt_pct(t.pnl_pct)}</span></h3>"
            f"<p>進場 {escape(t.signal.timestamp[5:16].replace('T', ' '))}　"
            f"{_fmt_px(t.signal.entry)}　停 {_fmt_px(t.signal.stop)}　目標 {_fmt_px(t.signal.target)}<br>"
            f"MA7 {_fmt_px(t.signal.ma7)}　MA14 {_fmt_px(t.signal.ma14)}　MA25 {_fmt_px(t.signal.ma25)}　"
            f"MA99 {_fmt_px(t.signal.ma99)}　MA120 {_fmt_px(t.signal.ma120)}<br>"
            f"跌破 {t.signal.break_pct:.2f}%　短均張開 {t.signal.fan_pct:.2f}%　"
            f"{'陰線' if t.signal.red else '陽線'}　出場 {escape(t.exit_reason)}　"
            f"8h {_fmt_pct(t.fwd_8h)}　24h {_fmt_pct(t.fwd_24h)}</p>"
            f"{img}</article>"
        )
    clo_note = "這一週 CLOUSDT 沒有同時跌破＋空頭排列。"
    if clo_trades:
        bits = [
            f"{t.signal.timestamp[5:16].replace('T', ' ')} {_fmt_pct(t.pnl_pct)} {t.exit_reason}"
            for t in clo_trades
        ]
        clo_note = "CLOUSDT：" + "；".join(bits)
    reasons = "、".join(f"{k} {v}" for k, v in stats.get("reasons", {}).items()) or "—"
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>幣安 15 分同時跌破 MA99/120 做空 · 一週</title>
<style>
:root {{ --bg:#0f1412; --ink:#e8f0ea; --muted:#8aa193; --line:#2a3832; --up:#3dba7a; --dn:#e35d5d; --accent:#f0c14a; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:"WenQuanYi Micro Hei",sans-serif; background:var(--bg); color:var(--ink); }}
.wrap {{ max-width:980px; margin:0 auto; padding:20px 14px 48px; }}
h1 {{ font-size:1.45rem; margin:0 0 8px; }}
p, li {{ color:var(--muted); line-height:1.55; }}
.stats {{ display:grid; grid-template-columns:repeat(2,1fr); gap:8px; margin:14px 0; }}
.stat {{ border:1px solid var(--line); padding:10px; }}
.stat b {{ display:block; color:var(--ink); font-size:1.15rem; margin-top:4px; }}
table {{ width:100%; border-collapse:collapse; font-size:.82rem; }}
th, td {{ border-bottom:1px solid var(--line); padding:6px 4px; text-align:left; }}
.up {{ color:var(--up); }} .dn {{ color:var(--dn); }}
.card {{ border:1px solid var(--line); padding:12px; margin:12px 0; }}
.card h3 {{ margin:0 0 6px; }}
.card p {{ margin:0 0 8px; font-size:.86rem; }}
img {{ width:100%; height:auto; background:#0b100e; }}
@media (min-width:720px) {{ .stats {{ grid-template-columns:repeat(4,1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
<h1>幣安 15 分 K：7/14/25 空頭排列，同時跌破 MA99 與 MA120 做空</h1>
<p>區間 {escape(meta['start'])} → {escape(meta['end'])}（台北）。宇宙 {meta['symbols']} 檔 USDT 永續，24h 成交額 ≥ 500 萬，並固定納入 CLOUSDT。只回測、不下單。</p>
<p>進場：該根 15 分收盤時 MA7 &lt; MA14 &lt; MA25，且前一根收盤仍在 MA99 與 MA120 之上，這一根收盤同時落到兩條之下。進場價＝訊號收盤。</p>
<p>出場（你沒指定，回測先用這組）：停損＝訊號 K 高點上方 0.1%；停利 2R；最多抱 32 根（8 小時）。同一根先碰到停損與停利時，先算停損。未實現的單用最後一根收盤估值。下面另列進場後 1h／4h／8h／24h 的價格報酬，方便看訊號本身有沒有延續。</p>
<div class="stats">
  <div class="stat">筆數<b>{stats['n']}</b></div>
  <div class="stat">勝率<b>{stats['win_rate']:.1f}%</b></div>
  <div class="stat">平均<b>{stats['avg']:+.2f}%</b></div>
  <div class="stat">加總<b>{stats['sum']:+.2f}%</b></div>
  <div class="stat">中位數<b>{stats['median']:+.2f}%</b></div>
  <div class="stat">扣費後平均<b>{stats['avg_net']:+.2f}%</b></div>
  <div class="stat">8h 後平均<b>{_fmt_pct(stats.get('fwd_8h'))}</b></div>
  <div class="stat">24h 後平均<b>{_fmt_pct(stats.get('fwd_24h'))}</b></div>
</div>
<p>出場：{escape(reasons)}。最好 {stats.get('best', 0):+.2f}%　最差 {stats.get('worst', 0):+.2f}%。扣來回 0.08% 後加總 {stats['sum_net']:+.2f}%。</p>
<p>漏斗：可判斷 {funnel.get('ready', 0)} → 空頭排列 {funnel.get('stack', 0)} → 同時跌破 99/120 {funnel.get('break', 0)} → 跌破但短均未排列 {funnel.get('skip_stack', 0)} → 進場 {funnel.get('taken', 0)}。同一檔持倉中不重複進。</p>
<p>{escape(clo_note)}</p>
<p>報酬是單筆價格百分比，各筆相加，不是帳戶淨值。未計資金費與滑價。僅供回測，不構成投資建議。</p>
<h2>全部成交</h2>
<table>
<thead><tr><th>#</th><th>標的</th><th>進場</th><th>價</th><th>出場</th><th>原因</th><th>損益</th><th>8h</th></tr></thead>
<tbody>
{''.join(rows) or '<tr><td colspan="8">這一週沒有訊號</td></tr>'}
</tbody>
</table>
<h2>K 線</h2>
{''.join(cards) or '<p>沒有可畫的訊號。</p>'}
</div>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def load_symbol(symbol: str) -> tuple[str, pd.DataFrame | None, str | None]:
    try:
        df = fetch_klines(symbol)
        if len(df) < WARMUP + 8:
            return symbol, None, "too_short"
        return symbol, add_mas(df), None
    except Exception as exc:  # noqa: BLE001
        return symbol, None, str(exc)[:160]


def run(days: int, symbols: list[str] | None, html_path: Path, pages: bool) -> dict[str, Any]:
    end = datetime.now(TPE)
    start = end - timedelta(days=days)
    eval_start = pd.Timestamp(start)
    syms = symbols or universe()
    print(f"universe {len(syms)}  window {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} TPE", flush=True)

    frames: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(load_symbol, s) for s in syms]
        done = 0
        for fut in as_completed(futs):
            sym, df, err = fut.result()
            done += 1
            if df is None:
                errors[sym] = err or "empty"
            else:
                frames[sym] = df
            if done % 40 == 0 or done == len(syms):
                print(f"  fetched {done}/{len(syms)} ok={len(frames)} err={len(errors)}", flush=True)

    funnel: dict[str, int] = {}
    trades: list[Trade] = []
    trade_frames: list[pd.DataFrame] = []
    for sym, df in frames.items():
        sigs = detect_signals(df, sym, eval_start=eval_start, funnel=funnel)
        sim = simulate(df, sigs)
        for t in sim:
            trades.append(t)
            trade_frames.append(df)
    order = sorted(range(len(trades)), key=lambda i: trades[i].signal.timestamp)
    trades = [trades[i] for i in order]
    trade_frames = [trade_frames[i] for i in order]
    stats = summarize(trades)
    clo_trades = [t for t in trades if t.signal.symbol == "CLOUSDT"]

    out_dir = html_path.parent
    img_dir = out_dir / "img"
    if pages or html_path:
        if img_dir.exists():
            for old in img_dir.glob("*.png"):
                old.unlink()
        chart_rels: dict[int, str] = {}
        # Prefer CLO, then larger absolute moves, capped.
        rank = sorted(
            range(len(trades)),
            key=lambda i: (
                0 if trades[i].signal.symbol == "CLOUSDT" else 1,
                -abs(trades[i].pnl_pct),
            ),
        )
        for n, i in enumerate(rank[:MAX_CHARTS], 1):
            t = trades[i]
            name = f"t{n:02d}_{t.signal.symbol}_{t.signal.timestamp[5:16].replace('-', '').replace('T', '_').replace(':', '')}.png"
            render_chart(trade_frames[i], t, img_dir / name)
            chart_rels[i] = f"img/{name}"
        meta = {
            "start": start.strftime("%Y-%m-%d %H:%M"),
            "end": end.strftime("%Y-%m-%d %H:%M"),
            "symbols": len(frames),
            "requested": len(syms),
            "errors": len(errors),
            "days": days,
        }
        write_html(
            html_path,
            trades=trades,
            stats=stats,
            funnel=funnel,
            meta=meta,
            chart_rels=chart_rels,
            clo_trades=clo_trades,
        )
        payload = {
            "meta": meta,
            "funnel": funnel,
            "stats": stats,
            "errors": errors,
            "trades": [
                {
                    **{k: v for k, v in asdict(t).items() if k != "signal"},
                    "signal": asdict(t.signal),
                }
                for t in trades
            ],
        }
        (out_dir / "hits.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"trades {stats['n']}  win {stats['win_rate']:.1f}%  avg {stats['avg']:+.2f}%  "
        f"sum {stats['sum']:+.2f}%  net_avg {stats['avg_net']:+.2f}%",
        flush=True,
    )
    print(f"funnel {funnel}", flush=True)
    print(f"reasons {stats.get('reasons')}", flush=True)
    print(
        f"fwd 1h {stats.get('fwd_1h')}  4h {stats.get('fwd_4h')}  "
        f"8h {stats.get('fwd_8h')}  24h {stats.get('fwd_24h')}",
        flush=True,
    )
    if clo_trades:
        for t in clo_trades:
            print(f"CLO {t.signal.timestamp} {t.pnl_pct:+.2f}% {t.exit_reason}", flush=True)
    else:
        print("CLO no signal", flush=True)
    if html_path:
        print(f"html {html_path}", flush=True)
    return {"stats": stats, "funnel": funnel, "trades": trades, "errors": errors}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--symbol", action="append", default=[])
    ap.add_argument("--pages", action="store_true")
    ap.add_argument("--html", type=Path, default=PAGES)
    args = ap.parse_args()
    symbols = [s.upper() for s in args.symbol] or None
    html = args.html
    if args.pages:
        html = PAGES
    run(args.days, symbols, html, pages=True)


if __name__ == "__main__":
    main()
