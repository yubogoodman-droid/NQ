#!/usr/bin/env python3
"""回測過濾後的一小時站上 MA60。只讀資料、算損益，不下單、不推 Telegram。

標的池跟監看同一套：每個交易日用前一個交易日的成交額前 400，
去掉金融股、股價 >700，留下 200 檔，1815 富喬必抓。
進場＝上一根收盤 ≤60MA、這根收盤站上，且 5MA>20MA>60MA，且昨收在日線 20MA 上。
出場＝停損 -2% 或停利 +3%；開盤跳空穿過就用開盤價。同一根兩邊都碰到，先算停損。
到樣本最後一根都沒碰到，就用那根收盤當期末平倉。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watch_tw_1h_ma60 import (  # noqa: E402
    TPE,
    UA,
    _chart_payload_to_df,
    _fmt_px,
    _setup_cjk_font,
    drop_close_print,
    fetch_listed_finance_codes,
    hour_bar_close,
    pair_stand_trades,
    pair_trend_bracket_trades,
    png_to_data_uri,
    select_universe,
    sma,
)
from scan_tw_ma_reclaim import fetch_top_turnover  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "tw-1h-ma60" / "backtest-20261125-20261224.html"
START = date(2026, 11, 25)
END = date(2026, 12, 24)
WARMUP = date(2026, 10, 6)
LIMIT = 200
POOL = 400
MAX_PRICE = 700.0


def _weekdays(a: date, b: date) -> list[date]:
    out = []
    cur = a
    while cur <= b:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def load_turnover(d: date) -> list[dict] | None:
    try:
        return fetch_top_turnover(_ymd(d), POOL)
    except Exception as exc:  # noqa: BLE001
        print(f"  非交易日或抓失敗 {_ymd(d)}: {exc}", flush=True)
        return None


def fetch_1h(row: dict) -> pd.DataFrame:
    p1 = int(datetime(WARMUP.year, WARMUP.month, WARMUP.day, 9, 0, tzinfo=TPE).timestamp())
    p2 = int(datetime(END.year, END.month, END.day, 14, 0, tzinfo=TPE).timestamp())
    code = str(row.get("code") or "")
    market = str(row.get("market") or "tse")
    symbol = str(row.get("symbol") or "")

    def one(sym: str) -> pd.DataFrame:
        url = (
            "https://query1.finance.yahoo.com/v8/finance/chart/"
            f"{sym}?interval=60m&period1={p1}&period2={p2}&includePrePost=false"
        )
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        last: Exception | None = None
        for i in range(3):
            try:
                with urllib.request.urlopen(req, timeout=40) as resp:
                    payload = json.loads(resp.read().decode())
                return drop_close_print(_chart_payload_to_df(payload))
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(0.6 * (i + 1))
        raise RuntimeError(str(last)[:80])

    df = one(symbol)
    if len(df) < 70:
        alt = f"{code}.TWO" if market == "tse" else f"{code}.TW"
        try:
            df2 = one(alt)
        except Exception:
            df2 = df
        if len(df2) > len(df):
            row["symbol"] = alt
            row["market"] = "otc" if alt.endswith(".TWO") else "tse"
            df = df2
    return df


def _ts_label(ts: pd.Timestamp) -> str:
    closed = hour_bar_close(pd.Timestamp(ts))
    return closed.strftime("%m-%d %H:%M")


def mark_to_market(trades: list[dict]) -> tuple[float, float]:
    """已實現加未實現。每筆 1 單位名目，報酬率直接相加。"""
    if not trades:
        return 0.0, 0.0
    times: set[pd.Timestamp] = set()
    closes: dict[str, pd.Series] = {}
    for t in trades:
        df = t["_df"]
        closes[t["code"]] = df["Close"]
        for ts in df.index:
            d = pd.Timestamp(ts).date()
            if START <= d <= END:
                times.add(pd.Timestamp(ts))
    by_exit: dict[pd.Timestamp, list[dict]] = {}
    for t in trades:
        exit_ts = pd.Timestamp(t["_df"].index[t["exit_idx"]])
        by_exit.setdefault(exit_ts, []).append(t)
    realized = 0.0
    peak = 0.0
    max_dd = 0.0
    for ts in sorted(times):
        for t in by_exit.get(ts, []):
            realized += t["ret"]
        unreal = 0.0
        for t in trades:
            entry_ts = pd.Timestamp(t["_df"].index[t["entry_idx"]])
            exit_ts = pd.Timestamp(t["_df"].index[t["exit_idx"]])
            if ts < entry_ts or ts >= exit_ts:
                continue
            series = closes[t["code"]]
            px = series.asof(ts) if hasattr(series, "asof") else None
            if px is None or pd.isna(px):
                continue
            unreal += float(px) / t["entry"] - 1.0
        eq = realized + unreal
        peak = max(peak, eq)
        max_dd = min(max_dd, eq - peak)
    return realized, max_dd


def summarize(trades: list[dict]) -> dict:
    rets = np.array([t["ret"] for t in trades], dtype=float)
    empty = {
        "n": 0,
        "win_rate": 0.0,
        "total": 0.0,
        "avg": 0.0,
        "worst": 0.0,
        "best": 0.0,
        "max_dd": 0.0,
        "wins": 0,
        "losses": 0,
        "flats": 0,
        "closed_n": 0,
        "closed_win_rate": 0.0,
        "closed_total": 0.0,
        "open_n": 0,
        "open_total": 0.0,
    }
    if len(rets) == 0:
        return empty
    _, max_dd = mark_to_market(trades)
    wins = int((rets > 1e-12).sum())
    losses = int((rets < -1e-12).sum())
    closed = [t for t in trades if not str(t["reason"]).startswith("期末")]
    still = [t for t in trades if t["reason"] == "期末平倉"]
    closed_wins = sum(1 for t in closed if t["ret"] > 1e-12)
    return {
        "n": int(len(rets)),
        "win_rate": wins / len(rets) * 100.0,
        "total": float(rets.sum() * 100.0),
        "avg": float(rets.mean() * 100.0),
        "worst": float(rets.min() * 100.0),
        "best": float(rets.max() * 100.0),
        "max_dd": float(max_dd * 100.0),
        "wins": wins,
        "losses": losses,
        "flats": int(len(rets) - wins - losses),
        "closed_n": len(closed),
        "closed_win_rate": (closed_wins / len(closed) * 100.0) if closed else 0.0,
        "closed_total": float(sum(t["ret"] for t in closed) * 100.0),
        "open_n": len(still),
        "open_total": float(sum(t["ret"] for t in still) * 100.0),
    }


def draw_symbol(df: pd.DataFrame, trades: list[dict], path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except Exception:
        return False
    _setup_cjk_font(plt)
    i0 = max(0, min(t["entry_idx"] for t in trades) - 16)
    i1 = min(len(df), max(t["exit_idx"] for t in trades) + 4)
    sl = df.iloc[i0:i1]
    close = sl["Close"].to_numpy(dtype=float)
    ma = sma(df["Close"].to_numpy(dtype=float), 60)[i0:i1]
    xs = np.arange(len(sl))
    o = sl["Open"].to_numpy(dtype=float)
    h = sl["High"].to_numpy(dtype=float)
    l = sl["Low"].to_numpy(dtype=float)
    c = close
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=72, facecolor="#0b0e11")
    ax.set_facecolor("#10141a")
    ax.tick_params(colors="#8b949e", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    for k in range(len(c)):
        up = c[k] >= o[k]
        col = "#3dba7a" if up else "#ff5c5c"
        ax.vlines(xs[k], l[k], h[k], color=col, lw=0.7)
        y0, y1 = min(o[k], c[k]), max(o[k], c[k])
        if y1 == y0:
            y1 = y0 + max(h[k] - l[k], 1e-9) * 0.02
        ax.add_patch(Rectangle((xs[k] - 0.32, y0), 0.64, y1 - y0, facecolor=col, edgecolor=col, lw=0.2))
    ax.plot(xs, ma, color="#c084fc", lw=1.6, label="60MA")
    for t in trades:
        e = t["entry_idx"] - i0
        x = t["exit_idx"] - i0
        if 0 <= e < len(c):
            ax.scatter([e], [c[e]], marker="^", s=36, color="#3dba7a", zorder=5)
        if 0 <= x < len(c):
            ax.scatter([x], [t["exit"]], marker="v", s=36, color="#ff5c5c", zorder=5)
    name = trades[0]["name"]
    code = trades[0]["code"]
    ax.set_title(f"{code} {name}  1小時  綠三角進場  紅三角出場", color="#e6edf3", fontsize=11)
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c9d1d9")
    fig.tight_layout(pad=0.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=72, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


def render_html(
    trades: list[dict],
    stats: dict,
    meta: dict,
    images: dict[str, str],
) -> str:
    rows = []
    for i, t in enumerate(sorted(trades, key=lambda x: (x["entry_key"], x["code"])), 1):
        pnl_cls = "win" if t["ret"] > 0 else "loss" if t["ret"] < 0 else ""
        rows.append(
            "<tr>"
            f"<td>{i}</td>"
            f"<td>{escape(t['entry_label'])}</td>"
            f"<td>{escape(t['exit_label'])}</td>"
            f"<td>{escape(t['code'])} {escape(t['name'])}</td>"
            "<td>做多</td>"
            f"<td>{_fmt_px(t['entry'])}</td>"
            f"<td>{_fmt_px(t['exit'])}</td>"
            f"<td class='{pnl_cls}'>{t['ret']*100:+.2f}%</td>"
            f"<td>{escape(t['reason'])}</td>"
            "</tr>"
        )
    charts = []
    for code in sorted(images):
        sample = next(t for t in trades if t["code"] == code)
        charts.append(
            f"<h2 id='c{escape(code)}'>{escape(code)} {escape(sample['name'])}</h2>"
            f"<img alt='{escape(code)}' src='{images[code]}'/>"
        )
    note = (
        f"資料 {escape(meta['data_from'])} → {escape(meta['data_to'])}。"
        f"要求區間 {START.isoformat()}～{END.isoformat()}。"
        f"交易日 {meta['sessions']} 天，成交額前 {LIMIT} 另加富喬。"
        f"抓不到或 K 棒不足 {meta['skipped']} 檔。"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>一小時站上60MA 回測 {START.isoformat()}～{END.isoformat()}</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,"Noto Sans TC",sans-serif}}
.page{{max-width:920px;margin:0 auto;padding:16px 12px 40px}}
h1{{font-size:20px}} h2{{font-size:16px;color:#c084fc;margin:22px 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.55}}
.cards{{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:10px 12px;min-width:108px}}
.card b{{display:block;font-size:18px;margin-top:4px}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{border-bottom:1px solid #21262d;padding:6px 4px;text-align:left;white-space:nowrap}}
th{{color:#8b949e;font-weight:600}}
.win{{color:#3dba7a}} .loss{{color:#ff5c5c}}
img{{width:100%;border-radius:12px;border:1px solid #30363d}}
.wrap{{overflow-x:auto}}
</style></head><body><div class="page">
<h1>一小時 K 收盤站上 60MA 回測</h1>
<p class="muted">{note}<br/>只回測、沒有下單。進場要 5MA&gt;20MA&gt;60MA，且昨收在日線 20MA 上。停損 -2%，停利 +3%。每筆 1 單位名目，總報酬是各筆報酬率相加，不是單一帳戶複利。R 以 2% 停損距離計。最大回撤是把未平倉用當根收盤盯市後的峰谷。</p>
<div class="cards">
<div class="card">筆數<b>{stats['n']}</b></div>
<div class="card">勝率<b>{stats['win_rate']:.1f}%</b></div>
<div class="card">總報酬<b>{stats['total']:+.1f}pct</b></div>
<div class="card">平均<b>{stats['avg']:+.2f}%</b></div>
<div class="card">最大單筆虧<b>{stats['worst']:+.2f}%</b></div>
<div class="card">最大回撤<b>{stats['max_dd']:.1f}pct</b></div>
<div class="card">總 R<b>{stats['total'] / 2.0:+.1f}</b></div>
</div>
<p class="muted">贏 {stats['wins']}、輸 {stats['losses']}、平 {stats['flats']}。
已碰到停損或停利 {stats['closed_n']} 筆、勝率 {stats['closed_win_rate']:.1f}%、合計 {stats['closed_total']:+.1f}pct。
期末仍未出場 {stats['open_n']} 筆、合計 {stats['open_total']:+.1f}pct。
綠三角是進場收盤，紅三角是出場價。</p>
<div class="wrap"><table>
<thead><tr><th>#</th><th>進場</th><th>出場</th><th>標的</th><th>方向</th><th>進場價</th><th>出場價</th><th>損益</th><th>原因</th></tr></thead>
<tbody>
{''.join(rows)}
</tbody></table></div>
{''.join(charts)}
</div></body></html>
"""


def main() -> int:
    print(f"backtest {START} → {END}  不下單", flush=True)
    probe_from = START - timedelta(days=14)
    sessions: list[date] = []
    books: dict[date, list[dict]] = {}
    for d in _weekdays(probe_from, END):
        rows = load_turnover(d)
        if not rows:
            continue
        sessions.append(d)
        books[d] = rows
        print(f"  交易日 {d.isoformat()} 成交額池 {len(rows)}", flush=True)
    signal_days = [d for d in sessions if START <= d <= END]
    if not signal_days:
        print("區間內沒有抓到交易日", file=sys.stderr)
        return 1
    membership: dict[date, set[str]] = {}
    catalog: dict[str, dict] = {}
    prevs = [d for d in sessions if d < signal_days[0]]
    if not prevs:
        print("沒有區間開始前的成交額名單，無法建標的池", file=sys.stderr)
        return 1
    for d in signal_days:
        prev = max(p for p in sessions if p < d)
        fin = fetch_listed_finance_codes(_ymd(prev))
        uni, _, _ = select_universe(
            books[prev], LIMIT, ["1815"], MAX_PRICE, True, fin
        )
        membership[d] = {r["code"] for r in uni}
        for r in uni:
            catalog[r["code"]] = r
        print(f"  {d.isoformat()} 用 {prev.isoformat()} 名單 {len(uni)} 檔", flush=True)

    print(f"抓 1 小時 K：{len(catalog)} 檔", flush=True)
    frames: dict[str, pd.DataFrame] = {}
    skipped: list[str] = []

    def job(code: str) -> tuple[str, pd.DataFrame | None, str]:
        row = catalog[code]
        try:
            df = fetch_1h(row)
        except Exception as exc:  # noqa: BLE001
            return code, None, str(exc)[:80]
        if len(df) < 65:
            return code, None, f"bars={len(df)}"
        return code, df, ""

    with ThreadPoolExecutor(6) as ex:
        futs = [ex.submit(job, code) for code in catalog]
        done = 0
        for fut in as_completed(futs):
            code, df, err = fut.result()
            done += 1
            if df is None:
                skipped.append(f"{code} {err}")
            else:
                frames[code] = df
            if done % 40 == 0 or done == len(catalog):
                print(f"  K線 {done}/{len(catalog)} ok={len(frames)} skip={len(skipped)}", flush=True)

    trades: list[dict] = []
    data_min = None
    data_max = None
    for code, df in frames.items():
        if len(df):
            data_min = df.index[0] if data_min is None else min(data_min, df.index[0])
            data_max = df.index[-1] if data_max is None else max(data_max, df.index[-1])
        row = catalog[code]
        for entry_i, exit_i, reason, exit_px in pair_trend_bracket_trades(df, START, END):
            day = pd.Timestamp(df.index[entry_i]).date()
            if code not in membership.get(day, set()):
                continue
            entry_px = float(df["Close"].iloc[entry_i])
            if entry_px <= 0:
                continue
            entry_ts = pd.Timestamp(df.index[entry_i])
            exit_ts = pd.Timestamp(df.index[exit_i])
            trades.append(
                {
                    "code": code,
                    "name": str(row.get("name") or code),
                    "entry_idx": entry_i,
                    "exit_idx": exit_i,
                    "entry": entry_px,
                    "exit": exit_px,
                    "ret": exit_px / entry_px - 1.0,
                    "reason": reason,
                    "entry_label": _ts_label(entry_ts),
                    "exit_label": _ts_label(exit_ts),
                    "entry_key": hour_bar_close(entry_ts).isoformat(),
                    "exit_key": hour_bar_close(exit_ts).isoformat(),
                    "_df": df,
                }
            )
    trades.sort(key=lambda t: (t["entry_key"], t["code"]))
    stats = summarize(trades)
    print(
        f"trades={stats['n']} win={stats['win_rate']:.1f}% total={stats['total']:+.2f}% "
        f"avg={stats['avg']:+.2f}% worst={stats['worst']:+.2f}% dd={stats['max_dd']:.2f}% "
        f"skipped={len(skipped)}",
        flush=True,
    )
    by_code: dict[str, list[dict]] = {}
    for t in trades:
        by_code.setdefault(t["code"], []).append(t)
    images: dict[str, str] = {}
    tmp = Path("/tmp/tw-1h-ma60-bt")
    tmp.mkdir(parents=True, exist_ok=True)
    for code, group in by_code.items():
        png = tmp / f"{code}.png"
        if draw_symbol(group[0]["_df"], group, png):
            images[code] = png_to_data_uri(png)
            png.unlink(missing_ok=True)
    meta = {
        "data_from": str(data_min) if data_min is not None else "無",
        "data_to": str(data_max) if data_max is not None else "無",
        "sessions": len(signal_days),
        "skipped": len(skipped),
    }
    if skipped:
        print("skipped " + "; ".join(skipped[:12]), flush=True)
    html = render_html(trades, stats, meta, images)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    summary = {
        "stats": stats,
        "meta": meta,
        "signal_days": [d.isoformat() for d in signal_days],
        "trades": [
            {k: v for k, v in t.items() if k != "_df"}
            for t in trades
        ],
    }
    summary_path = Path("/tmp") / f"tw-1h-ma60-{START.strftime('%Y%m%d')}-{END.strftime('%Y%m%d')}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    print(f"html={OUT} bytes={OUT.stat().st_size}", flush=True)
    print(f"json={summary_path}", flush=True)
    return 0


def _configure(argv: list[str] | None) -> None:
    global START, END, WARMUP, OUT
    p = argparse.ArgumentParser(description="回測一小時站上 60MA，不下單")
    p.add_argument("--start", default="2026-11-25")
    p.add_argument("--end", default="2026-12-24")
    args = p.parse_args(argv)
    START = date.fromisoformat(args.start)
    END = date.fromisoformat(args.end)
    WARMUP = START - timedelta(days=50)
    OUT = REPO / "docs" / "tw-1h-ma60" / f"backtest-{START.strftime('%Y%m%d')}-{END.strftime('%Y%m%d')}.html"


if __name__ == "__main__":
    _configure(None)
    raise SystemExit(main())
