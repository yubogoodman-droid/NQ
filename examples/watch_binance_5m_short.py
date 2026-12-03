#!/usr/bin/env python3
"""幣安 5m 空頭排列 Telegram 監看。

五分 K：MA7 < MA14 < MA25，且前一根收在 MA200 上、這一根收盤才跌破。
跌破時 MA14 離 MA200 不能太遠（預設 ≤3%，能抓到 COLLECT 09-05 20:30 那種離 14 約 2.5% 的；回測對照 1/2/3/4%）。
通知與圖會附**當下這根 15 分 K**（用已收盤的 5m 合成，不看這根 15m 之後）。
預設只掃 24h 成交額前 100 檔。同一根不重發。

    python3 examples/watch_binance_5m_short.py --test
    python3 examples/watch_binance_5m_short.py --once --dry-run
    python3 examples/watch_binance_5m_short.py
    python3 examples/watch_binance_5m_short.py --backtest --days 2 --pages
    python3 examples/watch_binance_5m_short.py --backtest --from-date 2026-11-03 --to-date 2026-12-02 --limit 100
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import numpy as np
import requests

TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""

TZ = timezone(timedelta(hours=8))
BASE = "https://www.binance.com"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0", "Clienttype": "web", "Accept": "application/json"})

ROOT = Path(__file__).resolve().parents[1]
SEEN_PATH = ROOT / "output" / "binance_5m_short_seen.json"
CONFIG_ENV = ROOT / "tg_config.env"
if not CONFIG_ENV.exists():
    CONFIG_ENV = Path(__file__).resolve().parent / "tg_config.env"

MS_5M = 5 * 60_000
MS_15M = 15 * 60_000
HORIZONS = (("15m", 3), ("30m", 6), ("60m", 12), ("120m", 24))
UNIVERSE_LIMIT = 100
PAGES = ROOT / "docs" / "binance-5m-short" / "index.html"
GAP_PCTS = (1.0, 2.0, 3.0, 4.0)
DEFAULT_GAP_PCT = 3.0
PIN_CHART_SYMBOLS: frozenset[str] = frozenset()


def load_dotenv(path: Path = CONFIG_ENV) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def apply_keys() -> None:
    load_dotenv()
    if TELEGRAM_BOT_TOKEN.strip():
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN.strip())
    if TELEGRAM_CHAT_ID.strip():
        os.environ.setdefault("TELEGRAM_CHAT_ID", TELEGRAM_CHAT_ID.strip())


def sma(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        out[n - 1 :] = np.convolve(a, np.ones(n) / n, mode="valid")
    return out


def parse_klines(raw: list) -> dict:
    return {
        "t": np.array([int(x[0]) for x in raw], np.int64),
        "o": np.array([float(x[1]) for x in raw]),
        "h": np.array([float(x[2]) for x in raw]),
        "l": np.array([float(x[3]) for x in raw]),
        "c": np.array([float(x[4]) for x in raw]),
        "v": np.array([float(x[5]) for x in raw]),
    }


def drop_unclosed(raw: list, interval_ms: int, now_ms: int | None = None) -> list:
    if not raw:
        return raw
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    if int(raw[-1][0]) + interval_ms > now_ms:
        return raw[:-1]
    return raw


def add_mas(d: dict, periods: tuple[int, ...] = (7, 14, 25, 200)) -> dict:
    out = dict(d)
    for n in periods:
        out[f"m{n}"] = sma(out["c"], n)
    return out


def short_align_ok(d: dict, i: int) -> bool:
    """MA7 < MA14 < MA25 空頭排列。"""
    if i < 0 or i >= len(d["c"]):
        return False
    vals = [d["m7"][i], d["m14"][i], d["m25"][i]]
    if np.isnan(vals).any():
        return False
    return vals[0] < vals[1] < vals[2]


def five_align_ok(d: dict, i: int) -> bool:
    if i < 0 or i >= len(d["c"]):
        return False
    m200 = d["m200"][i]
    if np.isnan(m200):
        return False
    return short_align_ok(d, i) and d["c"][i] < m200


def break_ma200(d: dict, i: int) -> bool:
    """前一根收在 MA200 上，這一根收盤跌破。"""
    if i < 1 or i >= len(d["c"]):
        return False
    prev, now = d["m200"][i - 1], d["m200"][i]
    if np.isnan([prev, now]).any():
        return False
    return d["c"][i - 1] > prev and d["c"][i] < now


def bar_open(t_ms: int, interval_ms: int) -> int:
    return int(t_ms) - int(t_ms) % interval_ms


def tf_index_at(d: dict, t_ms: int) -> int:
    if len(d["t"]) == 0:
        return -1
    return int(np.searchsorted(d["t"], t_ms, side="right") - 1)


def forming_15m_from_5m(d5: dict, i5: int) -> dict | None:
    """訊號當下這根 15 分 K：只疊到這根 5m，不看同一根 15m 後面的 5m。"""
    if i5 < 0 or i5 >= len(d5["c"]):
        return None
    t = int(d5["t"][i5])
    start = bar_open(t, MS_15M)
    i0 = int(np.searchsorted(d5["t"], start, side="left"))
    if i0 < 0 or i0 > i5:
        return None
    if int(d5["t"][i0]) < start:
        i0 += 1
    if i0 > i5:
        return None
    sl = slice(i0, i5 + 1)
    return {
        "t": start,
        "o": float(d5["o"][i0]),
        "h": float(np.max(d5["h"][sl])),
        "l": float(np.min(d5["l"][sl])),
        "c": float(d5["c"][i5]),
        "v": float(np.sum(d5["v"][sl])),
        "bars": int(i5 - i0 + 1),
    }


def with_forming_15m(d15: dict, candle: dict) -> dict | None:
    """把當下 15m 接到序列上，砍掉這根之後的 15m，避免用到後來的收盤。"""
    t0 = int(candle["t"])
    hi = tf_index_at(d15, t0)
    if hi < 0:
        return None
    replace = int(d15["t"][hi]) == t0

    def take(a: np.ndarray, extra) -> np.ndarray:
        if replace:
            out = np.array(a[: hi + 1], copy=True)
            out[-1] = extra
            return out
        return np.append(a[: hi + 1], extra)

    out = {
        "t": take(d15["t"], t0),
        "o": take(d15["o"], candle["o"]),
        "h": take(d15["h"], candle["h"]),
        "l": take(d15["l"], candle["l"]),
        "c": take(d15["c"], candle["c"]),
        "v": take(d15["v"], candle["v"]),
    }
    if len(out["c"]) < 200:
        return None
    return add_mas(out)


def attach_k15(d5: dict, i5: int, d15: dict | None) -> dict | None:
    if d15 is None:
        return None
    candle = forming_15m_from_5m(d5, i5)
    if candle is None:
        return None
    d15f = with_forming_15m(d15, candle)
    if d15f is None:
        return None
    i15 = len(d15f["c"]) - 1
    m200 = float(d15f["m200"][i15])
    if np.isnan([d15f["m7"][i15], d15f["m14"][i15], d15f["m25"][i15], m200]).any():
        return None
    return {
        "d15": d15f,
        "i15": i15,
        "k15_t": candle["t"],
        "k15_o": candle["o"],
        "k15_h": candle["h"],
        "k15_l": candle["l"],
        "k15_c": candle["c"],
        "k15_v": candle["v"],
        "k15_bars": candle["bars"],
        "k15_m7": float(d15f["m7"][i15]),
        "k15_m14": float(d15f["m14"][i15]),
        "k15_m25": float(d15f["m25"][i15]),
        "k15_m200": m200,
        "k15_align": bool(short_align_ok(d15f, i15)),
        "k15_below": bool(candle["c"] < m200),
    }


def merge_k15(sig: dict, k15: dict | None) -> dict:
    if not k15:
        return sig
    extra = {k: v for k, v in k15.items() if k != "d15"}
    return {**sig, **extra}


def ma14_ma200_gap_pct(d: dict, i: int) -> float | None:
    """|MA14 − MA200| / MA200，單位 %。"""
    if i < 0 or i >= len(d["c"]):
        return None
    m14, m200 = float(d["m14"][i]), float(d["m200"][i])
    if np.isnan([m14, m200]).any() or m200 == 0:
        return None
    return abs(m14 / m200 - 1.0) * 100.0


def filter_hits_by_gap(hits: list[dict], max_gap_pct: float | None) -> list[dict]:
    if max_gap_pct is None or max_gap_pct <= 0:
        return list(hits)
    return [h for h in hits if h.get("gap14") is not None and float(h["gap14"]) <= max_gap_pct]


def detect_new_short(d5: dict, i: int, max_gap_pct: float | None = None) -> dict | None:
    """5m 7<14<25，且這一根才從 MA200 上收盤跌破；MA14 離 MA200 不超過 max_gap_pct%。"""
    if not five_align_ok(d5, i) or not break_ma200(d5, i):
        return None
    gap = ma14_ma200_gap_pct(d5, i)
    if gap is None:
        return None
    if max_gap_pct is not None and max_gap_pct > 0 and gap > max_gap_pct:
        return None
    return {
        "i": i,
        "close": float(d5["c"][i]),
        "m7": float(d5["m7"][i]),
        "m14": float(d5["m14"][i]),
        "m25": float(d5["m25"][i]),
        "m200": float(d5["m200"][i]),
        "gap14": gap,
        "t": int(d5["t"][i]),
    }


def collect_signals(d5: dict, start_ms: int, end_ms: int, max_gap_pct: float | None = None) -> list[dict]:
    out = []
    for i in range(len(d5["c"])):
        t = int(d5["t"][i])
        if t < start_ms or t > end_ms:
            continue
        sig = detect_new_short(d5, i, max_gap_pct=max_gap_pct)
        if sig:
            out.append(sig)
    return out


def forward_pct(d5: dict, i: int, bars: int) -> float | None:
    """空頭報酬：進場後價格往下為正。"""
    j = i + bars
    if j >= len(d5["c"]) or d5["c"][i] == 0:
        return None
    entry = float(d5["c"][i])
    later = float(d5["c"][j])
    return (entry - later) / entry * 100


def attach_forwards(d5: dict, sig: dict) -> dict:
    row = dict(sig)
    for name, bars in HORIZONS:
        row[name] = forward_pct(d5, sig["i"], bars)
    return row


def summarize_hits(hits: list[dict]) -> dict:
    stats: dict = {
        "count": len(hits),
        "symbols": len({h["symbol"] for h in hits}),
    }
    k15 = [h for h in hits if h.get("k15_c") is not None]
    stats["k15"] = {
        "n": len(k15),
        "align": sum(1 for h in k15 if h.get("k15_align")),
        "below": sum(1 for h in k15 if h.get("k15_below")),
    }
    for name, _bars in HORIZONS:
        vals = [float(h[name]) for h in hits if h.get(name) is not None]
        n = len(vals)
        wins = sum(1 for v in vals if v > 0)
        stats[name] = {
            "n": n,
            "wins": wins,
            "win_rate": (100.0 * wins / n) if n else 0.0,
            "avg": float(np.mean(vals)) if vals else 0.0,
            "med": float(np.median(vals)) if vals else 0.0,
            "sum": float(np.sum(vals)) if vals else 0.0,
        }
    return stats


def get_json(path: str, params=None, retries: int = 8):
    last = None
    for i in range(retries):
        try:
            r = SESSION.get(BASE + path, params=params, timeout=25)
            if r.status_code in (418, 429):
                time.sleep(min(12.0, 0.8 * (2**i)))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(0.4 * (i + 1))
    raise last


def rank_universe(rows: list[tuple[str, float]], limit: int = UNIVERSE_LIMIT) -> list[str]:
    """依 24h 成交額由高到低取前 limit 檔。"""
    n = max(1, int(limit))
    ranked = sorted(rows, key=lambda x: x[1], reverse=True)
    return [sym for sym, _qv in ranked[:n]]


def universe(limit: int = UNIVERSE_LIMIT) -> list[str]:
    info = get_json("/fapi/v1/exchangeInfo")
    tickers = {t["symbol"]: t for t in get_json("/fapi/v1/ticker/24hr")}
    rows: list[tuple[str, float]] = []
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
        rows.append((sym, qv))
    return rank_universe(rows, limit)


def taipei_range_ms(start_day: str, end_day: str) -> tuple[int, int, str]:
    """台北日曆日，含起迄兩天。回傳的 end_ms 是迄日次日 00:00（不含）。"""
    start = datetime.strptime(start_day, "%Y-%m-%d").replace(tzinfo=TZ)
    end_day = datetime.strptime(end_day, "%Y-%m-%d").replace(tzinfo=TZ)
    if end_day < start:
        raise ValueError("to-date 早於 from-date")
    end = end_day + timedelta(days=1)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    label = f"{start.strftime('%Y-%m-%d')} → {end_day.strftime('%Y-%m-%d')}（台北，含兩端）"
    return start_ms, end_ms, label


def fetch_klines_range(sym: str, interval: str, interval_ms: int, start_ms: int, end_ms: int) -> list:
    """分頁抓 [start_ms, end_ms) 的 K 線。只讀幣安公開行情，不下單。"""
    rows_by_t: dict[int, list] = {}
    cursor = int(start_ms)
    end_ms = int(end_ms)
    for _ in range(80):
        if cursor >= end_ms:
            break
        batch = get_json(
            "/fapi/v1/klines",
            params={
                "symbol": sym,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms - 1,
                "limit": 1500,
            },
        )
        if not batch:
            break
        for row in batch:
            t = int(row[0])
            if start_ms <= t < end_ms:
                rows_by_t[t] = row
        last = int(batch[-1][0])
        nxt = last + interval_ms
        if nxt <= cursor:
            break
        cursor = nxt
        if len(batch) < 1500:
            break
    return [rows_by_t[t] for t in sorted(rows_by_t)]


def fetch_klines(sym: str, interval: str, limit: int, interval_ms: int, *, keep_forming: bool = False) -> dict | None:
    raw = get_json("/fapi/v1/klines", params={"symbol": sym, "interval": interval, "limit": limit})
    if not raw:
        return None
    if not keep_forming:
        raw = drop_unclosed(raw, interval_ms)
    if len(raw) < 210:
        return None
    return parse_klines(raw)


def hm(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%m-%d %H:%M")


def hm_full(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%Y-%m-%d %H:%M")


def px_fmt(v: float) -> str:
    a = abs(float(v))
    if a >= 100:
        return f"{v:.2f}"
    if a >= 1:
        return f"{v:.4f}"
    return f"{v:.6f}"


def trade_path_stats(vals: list[float]) -> dict:
    """各筆報酬依時間相加後的總和、最差一筆、以及這條加總曲線的最大回撤（百分點）。"""
    if not vals:
        return {"sum": 0.0, "avg": 0.0, "worst": None, "mdd": 0.0}
    arr = np.asarray(vals, dtype=float)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([np.zeros(1), eq]))[1:]
    return {
        "sum": float(arr.sum()),
        "avg": float(arr.mean()),
        "worst": float(arr.min()),
        "mdd": float((peak - eq).max()),
    }


def safe_name(sym: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in sym)


def load_seen() -> set[str]:
    if not SEEN_PATH.exists():
        return set()
    try:
        return set(json.loads(SEEN_PATH.read_text()))
    except Exception:
        return set()


def save_seen(seen: set[str]) -> None:
    SEEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEEN_PATH.write_text(json.dumps(sorted(seen)))


def telegram_send(text: str, photo: str | None = None) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    try:
        if photo and Path(photo).exists():
            with open(photo, "rb") as f:
                r = SESSION.post(
                    f"https://api.telegram.org/bot{token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": text[:1024], "parse_mode": "HTML"},
                    files={"photo": f},
                    timeout=25,
                )
            if r.ok:
                return True
        r = SESSION.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text[:3900],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        return bool(r.ok)
    except requests.RequestException:
        return False


def _paint_candles(ax, d: dict, a0: int, a1: int, mark: int | None, mark_color: str = "#e35d5d"):
    from matplotlib.patches import Rectangle

    sl = slice(a0, a1)
    xs = np.arange(a1 - a0)
    o, h, l, c = d["o"][sl], d["h"][sl], d["l"][sl], d["c"][sl]
    for k in range(len(c)):
        up = c[k] >= o[k]
        col = "#3dba7a" if up else "#e35d5d"
        ax.vlines(xs[k], l[k], h[k], color=col, lw=0.7)
        y0, y1 = min(o[k], c[k]), max(o[k], c[k])
        if y1 == y0:
            y1 = y0 + max(h[k] - l[k], 1e-12) * 0.02
        ax.add_patch(Rectangle((xs[k] - 0.35, y0), 0.7, y1 - y0, facecolor=col, edgecolor=col, lw=0.3))
    pal = {7: "#f0c14a", 14: "#ff8a4c", 25: "#d28cff", 200: "#ffffff"}
    for n, col in pal.items():
        ax.plot(xs, sma(d["c"], n)[sl], color=col, lw=1.1, label=f"MA{n}")
    if mark is not None:
        x = mark - a0
        if 0 <= x < len(c):
            ax.axvline(x, color=mark_color, ls="--", lw=0.9)
            ax.scatter([x], [c[x]], s=36, color=mark_color, zorder=5)
    return xs, d["v"][sl], [bool(c[k] >= o[k]) for k in range(len(c))]


def draw_chart(sym: str, d: dict, i: int, path: str, *, ahead: int = 4, d15: dict | None = None, i15: int | None = None) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("chart skip", sym, e, flush=True)
        return None
    has15 = d15 is not None and i15 is not None
    if has15:
        fig, axes = plt.subplots(
            3, 1, figsize=(10.6, 7.6), gridspec_kw={"height_ratios": [2.6, 1.9, 0.8]}, facecolor="#0c1210"
        )
        ax, ax15, axv = axes
    else:
        fig, axes = plt.subplots(
            2, 1, figsize=(10.6, 5.8), sharex=True, gridspec_kw={"height_ratios": [3.1, 1]}, facecolor="#0c1210"
        )
        ax, axv = axes
        ax15 = None
    for a in (ax, ax15, axv):
        if a is None:
            continue
        a.set_facecolor("#101814")
        a.tick_params(colors="#8aa193", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#2a3a33")
    a0 = max(0, i - 80)
    a1 = min(len(d["c"]), i + max(4, ahead))
    xs, vol, ups = _paint_candles(ax, d, a0, a1, i)
    axv.bar(xs, vol, width=0.8, color=["#3dba7a99" if u else "#e35d5d99" for u in ups], linewidth=0)
    ax.set_title(f"{sym}  5m short", color="#e8f0ea", fontsize=12)
    ax.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=4)
    if ax15 is not None and d15 is not None and i15 is not None:
        b0 = max(0, i15 - 48)
        b1 = min(len(d15["c"]), i15 + 4)
        _paint_candles(ax15, d15, b0, b1, i15)
        ax15.set_title("15m", color="#e8f0ea", fontsize=11)
        ax15.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=4)
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def scan_symbol(sym: str, max_gap_pct: float | None = None) -> list[dict]:
    raw5 = fetch_klines(sym, "5m", 260, MS_5M, keep_forming=False)
    if raw5 is None:
        return []
    d5 = add_mas(raw5)
    raw15 = fetch_klines(sym, "15m", 260, MS_15M, keep_forming=True)
    d15 = add_mas(raw15) if raw15 is not None else None
    last5 = len(d5["c"]) - 1
    events = []
    for closed in (last5, last5 - 1):
        sig = detect_new_short(d5, closed, max_gap_pct=max_gap_pct)
        if not sig:
            continue
        k15 = attach_k15(d5, closed, d15)
        sig = merge_k15(sig, k15)
        events.append(
            {
                "symbol": sym,
                "sig": sig,
                "d5": d5,
                "d15": None if k15 is None else k15["d15"],
                "i15": None if k15 is None else k15["i15"],
            }
        )
    return events


def format_k15_lines(sig: dict) -> str:
    if "k15_c" not in sig:
        return "15m 當下 資料不足"
    ext = (sig["k15_c"] / sig["k15_m200"] - 1) * 100 if sig["k15_m200"] else 0.0
    join = "&lt;" if sig["k15_align"] else "/"
    align = "空排" if sig["k15_align"] else "未空排"
    side = "在 MA200 下" if sig["k15_below"] else "在 MA200 上"
    return (
        f"15m 當下（{sig['k15_bars']}/3）開 {sig['k15_o']:g} 高 {sig['k15_h']:g} 低 {sig['k15_l']:g} 收 {sig['k15_c']:g}\n"
        f"15m MA7 {sig['k15_m7']:g} {join} MA14 {sig['k15_m14']:g} {join} MA25 {sig['k15_m25']:g}　{align}\n"
        f"15m 收盤{side} {sig['k15_m200']:g}（{ext:+.2f}%）"
    )


def format_alert(ev: dict) -> str:
    sig, sym = ev["sig"], ev["symbol"]
    ext = (sig["close"] / sig["m200"] - 1) * 100
    return (
        f"📉 <b>5m 空頭排列</b>  {sym}\n"
        f"時間 {hm(sig['t'])}\n"
        f"收盤 {sig['close']:g}\n"
        f"5m MA7 {sig['m7']:g} &lt; MA14 {sig['m14']:g} &lt; MA25 {sig['m25']:g}\n"
        f"前一根在 MA200 上，這根跌破 {sig['m200']:g}（{ext:+.2f}%）\n"
        f"MA14 離 MA200 {sig.get('gap14', 0):.2f}%\n"
        f"{format_k15_lines(sig)}"
    )


def key_of(ev: dict) -> str:
    return f"{ev['symbol']}:{ev['sig']['t']}"


def scan_all(symbols: list[str], max_gap_pct: float | None = None) -> list[dict]:
    events = []
    with ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(scan_symbol, s, max_gap_pct): s for s in symbols}
        for fut in as_completed(futs):
            try:
                events.extend(fut.result())
            except Exception as e:
                print("err", futs[fut], e, flush=True)
    events.sort(key=lambda e: e["symbol"])
    return events


def notify(ev: dict, *, dry_run: bool = False) -> None:
    text = format_alert(ev)
    plain = text.replace("<b>", "").replace("</b>", "").replace("&lt;", "<")
    print("\n" + plain, flush=True)
    if dry_run:
        print("  → dry-run，不送 Telegram", flush=True)
        return
    tmp = Path("/tmp") / f"short5m_{safe_name(ev['symbol'])}_{ev['sig']['t']}.png"
    photo = draw_chart(
        ev["symbol"],
        ev["d5"],
        ev["sig"]["i"],
        str(tmp),
        d15=ev.get("d15"),
        i15=ev.get("i15"),
    )
    ok = telegram_send(text, photo=photo)
    if ok:
        print("  → Telegram 已送", flush=True)
        return
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("  → 還沒填 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID，只印在這裡", flush=True)
    else:
        print("  → Telegram 送出失敗，檢查 token 與 chat id", flush=True)


def scan_history_symbol(sym: str, start_ms: int, end_ms: int, *, store_d15: bool = True) -> tuple[list[dict], dict]:
    meta = {"symbol": sym, "hits": 0, "error": ""}
    span = end_ms - start_ms
    # 一個月超過單次 1500 根，改分頁；短區間仍走同一條路，並多抓 MA200 暖機與 60 分鐘出場。
    if span > 4 * 24 * 60 * 60 * 1000:
        raw5_rows = fetch_klines_range(sym, "5m", MS_5M, start_ms - 220 * MS_5M, end_ms + 30 * MS_5M)
        raw5_rows = drop_unclosed(raw5_rows, MS_5M)
        raw5 = parse_klines(raw5_rows) if len(raw5_rows) >= 210 else None
        raw15_rows = fetch_klines_range(sym, "15m", MS_15M, start_ms - 220 * MS_15M, end_ms + 2 * MS_15M)
        raw15_rows = drop_unclosed(raw15_rows, MS_15M)
        raw15 = parse_klines(raw15_rows) if len(raw15_rows) >= 210 else None
    else:
        raw5 = fetch_klines(sym, "5m", 1500, MS_5M, keep_forming=False)
        raw15 = fetch_klines(sym, "15m", 500, MS_15M, keep_forming=True)
    if raw5 is None:
        meta["error"] = "too_few_bars"
        return [], meta
    d5 = add_mas(raw5)
    d15 = add_mas(raw15) if raw15 is not None else None
    meta["first"] = int(d5["t"][0])
    meta["last"] = int(d5["t"][-1])
    meta["ready"] = int(d5["t"][199]) if len(d5["t"]) > 199 else None
    hits = []
    for i in range(len(d5["c"])):
        t = int(d5["t"][i])
        if t < start_ms or t >= end_ms:
            continue
        sig = detect_new_short(d5, i)
        if not sig:
            continue
        k15 = attach_k15(d5, i, d15)
        row = attach_forwards(d5, merge_k15(sig, k15))
        row["symbol"] = sym
        row["d5"] = d5
        j = i + 12
        if j < len(d5["c"]):
            row["exit_i"] = j
            row["exit_t"] = int(d5["t"][j])
            row["exit"] = float(d5["c"][j])
        if store_d15 and k15:
            row["d15"] = k15["d15"]
            row["i15"] = k15["i15"]
        hits.append(row)
    meta["hits"] = len(hits)
    return hits, meta


def backtest_all(symbols: list[str], start_ms: int, end_ms: int, *, store_d15: bool = True) -> tuple[list[dict], dict]:
    hits: list[dict] = []
    funnel = {"symbols": len(symbols), "ok": 0, "hits": 0, "errors": 0, "names": list(symbols), "late": []}
    firsts: list[int] = []
    lasts: list[int] = []
    with ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(scan_history_symbol, s, start_ms, end_ms, store_d15=store_d15): s for s in symbols}
        done = 0
        for fut in as_completed(futs):
            done += 1
            sym = futs[fut]
            try:
                rows, meta = fut.result()
            except Exception as e:
                funnel["errors"] += 1
                print("err", sym, e, flush=True)
                continue
            if meta.get("error"):
                funnel["errors"] += 1
                print("err", sym, meta["error"], flush=True)
                continue
            funnel["ok"] += 1
            funnel["hits"] += meta["hits"]
            if meta.get("first") is not None:
                firsts.append(int(meta["first"]))
                lasts.append(int(meta["last"]))
            ready = meta.get("ready")
            if ready is not None and int(ready) > start_ms:
                funnel["late"].append(sym)
            hits.extend(rows)
            if done % 20 == 0 or done == len(symbols):
                print(f"  回測進度 {done}/{len(symbols)}　已中 {funnel['hits']}", flush=True)
    hits.sort(key=lambda h: (h["t"], h["symbol"]))
    if firsts:
        funnel["data_from"] = min(firsts)
        funnel["data_to"] = max(lasts)
        funnel["data_to_min"] = min(lasts)
    return hits, funnel


def _git_branch() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip() or "main"
    except Exception:
        return "main"


def _fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:+.2f}%"


def _pnl_cls(v: float | None) -> str:
    if v is None or v == 0:
        return "pnl-flat"
    return "pnl-win" if v > 0 else "pnl-loss"


def _equity_svg(pcts: list[float], width: int = 720, height: int = 160) -> str:
    if not pcts:
        return ""
    eq = np.cumsum(pcts)
    lo, hi = float(min(0.0, eq.min())), float(max(0.0, eq.max()))
    span = hi - lo or 1.0
    pad = 8
    ys = [pad + (1 - (v - lo) / span) * (height - 2 * pad) for v in eq]
    xs = [i * width / max(1, len(eq) - 1) for i in range(len(eq))]
    zero_y = pad + (1 - (0 - lo) / span) * (height - 2 * pad)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    color = "#16a34a" if eq[-1] >= 0 else "#e35d5d"
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#0d1117;border-radius:8px">'
        f'<line x1="0" y1="{zero_y:.1f}" x2="{width}" y2="{zero_y:.1f}" stroke="#334155" stroke-dasharray="4 4"/>'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>'
        f"</svg>"
    )


def trade_svg(d: dict, i: int, exit_i: int | None, *, left: int = 18, right: int = 6, width: int = 520, height: int = 132) -> str:
    """進場到 60 分鐘出場附近的 5m K，標進出。座標取整，方便一次放很多張。"""
    if i < 0 or i >= len(d["c"]):
        return ""
    if exit_i is None or exit_i >= len(d["c"]):
        exit_i = i
    a0 = max(0, min(i, exit_i) - left)
    a1 = min(len(d["c"]), max(i, exit_i) + right + 1)
    if a1 - a0 < 2:
        return ""
    o, h, l, c = d["o"][a0:a1], d["h"][a0:a1], d["l"][a0:a1], d["c"][a0:a1]
    n = len(c)
    lo = float(np.min(l))
    hi = float(np.max(h))
    m200 = d["m200"][a0:a1]
    finite = m200[np.isfinite(m200)]
    if len(finite):
        lo = min(lo, float(finite.min()))
        hi = max(hi, float(finite.max()))
    span = hi - lo or 1.0
    pad = 14
    plot_h = height - 2 * pad

    def y(v: float) -> int:
        return int(round(pad + (1.0 - (v - lo) / span) * plot_h))

    def x(k: int) -> int:
        return int(round((k + 0.5) * width / n))

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" style="background:#101814;border-radius:8px">']
    for key, col in (("m7", "#f0c14a"), ("m14", "#ff8a4c"), ("m25", "#d28cff"), ("m200", "#fff")):
        sl = d[key][a0:a1]
        pts = [f"{x(k)},{y(float(v))}" for k, v in enumerate(sl) if np.isfinite(v)]
        if len(pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1" points="{" ".join(pts)}"/>')
    cw = max(2, int(width / n * 0.55))
    for k in range(n):
        col = "#3dba7a" if c[k] >= o[k] else "#e35d5d"
        xk = x(k)
        parts.append(f'<line x1="{xk}" y1="{y(float(l[k]))}" x2="{xk}" y2="{y(float(h[k]))}" stroke="{col}"/>')
        top = y(float(max(o[k], c[k])))
        bot = y(float(min(o[k], c[k])))
        parts.append(f'<rect x="{xk - cw // 2}" y="{top}" width="{cw}" height="{max(1, bot - top)}" fill="{col}"/>')

    def mark(idx: int, label: str, color: str) -> None:
        k = idx - a0
        if not 0 <= k < n:
            return
        xk = x(k)
        parts.append(f'<line x1="{xk}" y1="{pad}" x2="{xk}" y2="{height - pad}" stroke="{color}" stroke-dasharray="3 3"/>')
        parts.append(f'<circle cx="{xk}" cy="{y(float(c[k]))}" r="3" fill="{color}"/>')
        anchor = "start" if k < n * 0.72 else "end"
        dx = 4 if anchor == "start" else -4
        parts.append(f'<text x="{xk + dx}" y="12" fill="{color}" font-size="12" text-anchor="{anchor}">{label}</text>')

    mark(i, "進", "#ffb4b4")
    if exit_i != i:
        short_win = float(d["c"][exit_i]) < float(d["c"][i])
        mark(exit_i, "出", "#86efac" if short_win else "#fca5a5")
    parts.append("</svg>")
    return "".join(parts)


def pin_chart_hits(hits_all: list[dict], symbols: frozenset[str] | None = None) -> list[dict]:
    """可選：把指定標的從尚未套距離上限的命中裡抓出來出圖。"""
    want = {s.upper() for s in (symbols or PIN_CHART_SYMBOLS)}
    pinned = [h for h in hits_all if str(h.get("symbol", "")).upper() in want and h.get("60m") is not None]
    pinned.sort(key=lambda h: float(h["60m"]), reverse=True)
    return pinned


def pick_chart_hits(hits: list[dict], limit: int, extra: list[dict] | None = None) -> list[dict]:
    limit = max(0, int(limit))
    chosen: list[dict] = []
    seen: set[tuple] = set()

    def add(h: dict) -> bool:
        if limit <= 0 or h.get("60m") is None:
            return False
        key = (h["symbol"], h["t"])
        if key in seen or len(chosen) >= limit:
            return False
        chosen.append(h)
        seen.add(key)
        return True

    for h in extra or []:
        add(h)
        if len(chosen) >= limit:
            return chosen

    scored = [h for h in hits if h.get("60m") is not None]
    scored.sort(key=lambda h: float(h["60m"]), reverse=True)
    remaining = limit - len(chosen)
    if remaining <= 0:
        return chosen
    if len(scored) <= remaining:
        for h in scored:
            add(h)
        return chosen
    half = max(1, remaining // 2)
    for h in scored[:half]:
        add(h)
    for h in reversed(scored):
        if len(chosen) >= limit:
            break
        add(h)
    if len(chosen) < limit:
        for h in reversed(hits):
            if len(chosen) >= limit:
                break
            add(h)
    return chosen


def write_report(
    path: Path,
    hits: list[dict],
    stats: dict,
    funnel: dict,
    period: str,
    chart_limit: int,
    *,
    ablation: dict | None = None,
    gap_pct: float | None = None,
    pin_hits: list[dict] | None = None,
) -> Path:
    img_dir = path.parent / "img"
    if img_dir.exists():
        for old in img_dir.glob("*.png"):
            old.unlink()
    img_dir.mkdir(parents=True, exist_ok=True)
    chart_hits = pick_chart_hits(hits, chart_limit, extra=pin_hits)
    cards = []
    for n, h in enumerate(chart_hits, 1):
        img_name = f"t{n:02d}_{safe_name(h['symbol'])}_{hm(h['t']).replace(' ', '_').replace(':', '')}.png"
        drawn = draw_chart(
            h["symbol"],
            h["d5"],
            h["i"],
            str(img_dir / img_name),
            ahead=24,
            d15=h.get("d15"),
            i15=h.get("i15"),
        )
        ext = (h["close"] / h["m200"] - 1) * 100
        k15_txt = format_k15_lines(h).replace("&lt;", "<")
        k15_tag = ""
        if "k15_c" in h:
            k15_tag = (
                f"<span class='tag'>{'15m空排' if h['k15_align'] else '15m未空排'} · "
                f"{'年線下' if h['k15_below'] else '年線上'}</span>"
            )
        if gap_pct and h.get("gap14") is not None and float(h["gap14"]) > float(gap_pct):
            k15_tag += "<span class='tag'>超過上限 · 固定顯示</span>"
        elif PIN_CHART_SYMBOLS and str(h.get("symbol", "")).upper() in PIN_CHART_SYMBOLS:
            k15_tag += "<span class='tag'>固定顯示</span>"
        img_html = (
            f"<div class='mini-chart'><img src='img/{escape(img_name)}' alt='{escape(h['symbol'])}' "
            "style='width:100%;display:block;border-radius:10px'/></div>"
            if drawn
            else ""
        )
        cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div class='card-title'><span class='trade-no'>#{n} · {escape(h['symbol'])}</span>"
            f"<span class='trade-time'>{escape(hm(h['t']))}</span></div>"
            f"<div class='card-pnl {_pnl_cls(h.get('60m'))}'>60m {_fmt(h.get('60m'))}</div>"
            "</header>"
            "<div class='tags'>"
            f"<span class='tag'>15m {_fmt(h.get('15m'))}</span>"
            f"<span class='tag'>30m {_fmt(h.get('30m'))}</span>"
            f"<span class='tag'>120m {_fmt(h.get('120m'))}</span>"
            f"{k15_tag}</div>"
            "<pre class='trade-detail'>"
            f"收盤 {h['close']:g}  MA7 {h['m7']:g} < MA14 {h['m14']:g} < MA25 {h['m25']:g}\n"
            f"前一根在 MA200 上，這根跌破 {h['m200']:g}（{ext:+.2f}%）\n"
            f"MA14 離 MA200 {float(h.get('gap14') or 0):.2f}%\n"
            f"{k15_txt}"
            "</pre>"
            f"{img_html}"
            "</article>"
        )

    rows = []
    for i, h in enumerate(hits, 1):
        rows.append(
            "<tr>"
            f"<td>{i}</td><td>{escape(h['symbol'])}</td><td>{escape(hm(h['t']))}</td>"
            f"<td>{float(h.get('gap14') or 0):.2f}%</td>"
            f"<td class='{_pnl_cls(h.get('15m'))}'>{_fmt(h.get('15m'))}</td>"
            f"<td class='{_pnl_cls(h.get('30m'))}'>{_fmt(h.get('30m'))}</td>"
            f"<td class='{_pnl_cls(h.get('60m'))}'>{_fmt(h.get('60m'))}</td>"
            f"<td class='{_pnl_cls(h.get('120m'))}'>{_fmt(h.get('120m'))}</td>"
            "</tr>"
        )

    s60 = stats["60m"]
    eq = _equity_svg([float(h["60m"]) for h in hits if h.get("60m") is not None])
    gap_label = "不限" if not gap_pct else f"≤{gap_pct:g}%"
    ab_rows = []
    if ablation:
        order = [("all", "不限")] + [(str(int(g)), f"≤{int(g)}%") for g in GAP_PCTS]
        for key, label in order:
            st = ablation.get(key)
            if not st:
                continue
            mark = " ←圖卡" if label == gap_label else ""
            ab_rows.append(
                "<tr>"
                f"<td>{escape(label)}{escape(mark)}</td><td>{st['count']}</td>"
                f"<td class='{_pnl_cls(st['15m']['avg'])}'>{st['15m']['win_rate']:.1f}% {_fmt(st['15m']['avg'])}</td>"
                f"<td class='{_pnl_cls(st['30m']['avg'])}'>{st['30m']['win_rate']:.1f}% {_fmt(st['30m']['avg'])}</td>"
                f"<td class='{_pnl_cls(st['60m']['avg'])}'>{st['60m']['win_rate']:.1f}% {_fmt(st['60m']['avg'])}</td>"
                f"<td class='{_pnl_cls(st['120m']['avg'])}'>{st['120m']['win_rate']:.1f}% {_fmt(st['120m']['avg'])}</td>"
                "</tr>"
            )
    ab_html = (
        "<h1>MA14 離 MA200</h1>"
        "<p class='muted'>跌破時 |MA14−MA200| / MA200。1／2／3／4% 對照；圖卡是 "
        f"{escape(gap_label)}。</p>"
        "<table><thead><tr><th>上限</th><th>筆數</th><th>15m</th><th>30m</th><th>60m</th><th>120m</th></tr></thead>"
        f"<tbody>{''.join(ab_rows)}</tbody></table>"
        if ab_rows
        else ""
    )
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>幣安 5m 空頭排列 · {escape(period)}</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,sans-serif}}
.page{{max-width:560px;margin:0 auto;padding:14px 12px 32px}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
h1{{font-size:18px;margin:0 0 6px}} .muted{{color:#8b949e;font-size:13px;line-height:1.55}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:20px;margin-top:4px}}
.equity{{margin:8px 0 4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px;margin-bottom:14px}}
.card-header{{display:flex;justify-content:space-between;gap:10px}}
.trade-no{{font-weight:700}} .trade-time{{font-size:12px;color:#8b949e}}
.card-pnl{{font-weight:700}} .pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.tags{{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}}
.tag{{font-size:11px;padding:3px 8px;border-radius:999px;border:1px solid #30363d;color:#ffa198}}
.trade-detail{{background:#0d1117;padding:10px;border-radius:10px;font-size:12px;white-space:pre-wrap}}
table{{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}}
th,td{{padding:6px 4px;border-bottom:1px solid #21262d;text-align:right}}
th:nth-child(2),td:nth-child(2),th:nth-child(3),td:nth-child(3){{text-align:left}}
.empty{{text-align:center;color:#8b949e;padding:40px 12px;border:1px solid #30363d;border-radius:14px}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>幣安 5m 空頭排列 · {escape(period)}</h1>
<p class="muted">USDT 永續成交額前 {funnel.get('symbols', 0)} 檔。
5m <b>MA7&lt;MA14&lt;MA25</b>，且前一根收在 MA200 上、這一根收盤才跌破。
跌破時 <b>MA14 離 MA200</b> 圖卡上限 {escape(gap_label)}。已在 MA200 下只是短均排好的不算。圖卡附<strong>當下這根 15 分 K</strong>（用 5m 合成，不是過濾）。
報酬是空頭：從訊號收盤算到之後 15/30/60/120 分鐘，價格往下為正。不是進出場建議。</p>
<p class="muted">訊號 {stats['count']} 筆 / 未限制 {funnel.get('hits_all', funnel.get('hits', 0))} · 讀檔失敗 {funnel.get('errors', 0)}
· 當下 15m 空排 {stats.get('k15', {}).get('align', 0)}/{stats.get('k15', {}).get('n', 0)}
· 15m 收在年線下 {stats.get('k15', {}).get('below', 0)}/{stats.get('k15', {}).get('n', 0)}</p>
<p class="muted">15m 勝率 {stats['15m']['win_rate']:.1f}% 均 {_fmt(stats['15m']['avg'])}
· 30m {stats['30m']['win_rate']:.1f}% 均 {_fmt(stats['30m']['avg'])}
· 60m {stats['60m']['win_rate']:.1f}% 均 {_fmt(stats['60m']['avg'])}
· 120m {stats['120m']['win_rate']:.1f}% 均 {_fmt(stats['120m']['avg'])}</p>
<div class="cards">
<div class="card">筆數<b>{stats['count']}</b></div>
<div class="card">標的<b>{stats['symbols']}</b></div>
<div class="card">60m 勝率<b>{s60['win_rate']:.1f}%</b></div>
<div class="card">60m 平均<b class="{_pnl_cls(s60['avg'])}">{_fmt(s60['avg'])}</b></div>
</div>
<div class="equity">{eq}</div>
<p class="muted">下圖累積的是各筆 60 分鐘空頭報酬相加，不是組合複利。圖卡放 60m 最好/最差各一部分。</p>
{ab_html}
</section>
{''.join(cards) or "<div class='empty'>這兩天沒有符合的訊號</div>"}
<section class="summary">
<h1>全部訊號</h1>
<table>
<thead><tr><th>#</th><th>標的</th><th>時間</th><th>離14</th><th>15m</th><th>30m</th><th>60m</th><th>120m</th></tr></thead>
<tbody>
{''.join(rows) or "<tr><td colspan='8'>無</td></tr>"}
</tbody>
</table>
</section>
</div></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def write_view_html(src: Path) -> Path:
    rel = src.parent.relative_to(ROOT).as_posix()
    base = f"https://raw.githubusercontent.com/yubogoodman-droid/NQ/{_git_branch()}/{rel}/"
    text = src.read_text(encoding="utf-8").replace("src='img/", f"src='{base}img/")
    out = src.with_name("view.html")
    out.write_text(text, encoding="utf-8")
    return out


def dump_hits_json(
    path: Path,
    hits: list[dict],
    stats: dict,
    funnel: dict,
    period: str,
    *,
    ablation: dict | None = None,
    gap_pct: float | None = None,
) -> Path:
    slim = []
    for h in hits:
        slim.append(
            {
                "symbol": h["symbol"],
                "t": h["t"],
                "time": hm(h["t"]),
                "close": h["close"],
                "m7": h["m7"],
                "m14": h["m14"],
                "m25": h["m25"],
                "m200": h["m200"],
                "gap14": h.get("gap14"),
                "k15_t": h.get("k15_t"),
                "k15_o": h.get("k15_o"),
                "k15_h": h.get("k15_h"),
                "k15_l": h.get("k15_l"),
                "k15_c": h.get("k15_c"),
                "k15_bars": h.get("k15_bars"),
                "k15_m7": h.get("k15_m7"),
                "k15_m14": h.get("k15_m14"),
                "k15_m25": h.get("k15_m25"),
                "k15_m200": h.get("k15_m200"),
                "k15_align": h.get("k15_align"),
                "k15_below": h.get("k15_below"),
                "15m": h.get("15m"),
                "30m": h.get("30m"),
                "60m": h.get("60m"),
                "120m": h.get("120m"),
                "exit": h.get("exit"),
                "exit_t": h.get("exit_t"),
            }
        )
    payload = {"period": period, "gap_pct": gap_pct, "stats": stats, "funnel": funnel, "ablation": ablation or {}, "hits": slim}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_month_report(
    path: Path,
    hits: list[dict],
    stats: dict,
    funnel: dict,
    period: str,
    *,
    ablation: dict | None = None,
    gap_pct: float | None = None,
) -> Path:
    """一個月回測：規則、60 分鐘出場的逐筆清單，每筆一張標進出的 5m 圖。不下單。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    gap_label = "不限" if not gap_pct else f"≤{gap_pct:g}%"
    closed = [h for h in hits if h.get("60m") is not None and h.get("exit") is not None]
    path60 = trade_path_stats([float(h["60m"]) for h in closed])
    horizons_txt = []
    for name, _bars in HORIZONS:
        st = stats[name]
        extra = trade_path_stats([float(h[name]) for h in hits if h.get(name) is not None])
        horizons_txt.append(
            f"{name}　勝率 {st['win_rate']:.1f}%　均 {st['avg']:+.2f}%　"
            f"加總 {extra['sum']:+.2f} 個百分點　最大回撤 {extra['mdd']:.2f}　"
            f"最差一筆 {extra['worst'] if extra['worst'] is not None else 0:+.2f}%"
        )
    ab_rows = []
    if ablation:
        order = [("all", "不限")] + [(str(int(g)), f"≤{int(g)}%") for g in GAP_PCTS]
        for key, label in order:
            st = ablation.get(key)
            if not st:
                continue
            mark = " ←這次" if label == gap_label else ""
            ab_rows.append(
                "<tr>"
                f"<td>{escape(label)}{escape(mark)}</td><td>{st['count']}</td>"
                f"<td>{st['60m']['win_rate']:.1f}%</td>"
                f"<td class='{_pnl_cls(st['60m']['avg'])}'>{_fmt(st['60m']['avg'])}</td>"
                f"<td class='{_pnl_cls(st['60m']['sum'])}'>{st['60m']['sum']:+.1f}</td>"
                "</tr>"
            )
    rows = []
    cards = []
    for n, h in enumerate(closed, 1):
        pnl = h.get("60m")
        rows.append(
            "<tr>"
            f"<td>{n}</td><td>{escape(h['symbol'])}</td><td>空</td>"
            f"<td>{escape(hm_full(h['t']))}</td><td>{px_fmt(h['close'])}</td>"
            f"<td>{escape(hm_full(h['exit_t']))}</td><td>{px_fmt(h['exit'])}</td>"
            f"<td class='{_pnl_cls(pnl)}'>{_fmt(pnl)}</td>"
            f"<td class='{_pnl_cls(h.get('15m'))}'>{_fmt(h.get('15m'))}</td>"
            f"<td class='{_pnl_cls(h.get('30m'))}'>{_fmt(h.get('30m'))}</td>"
            f"<td class='{_pnl_cls(h.get('120m'))}'>{_fmt(h.get('120m'))}</td>"
            f"<td>{float(h.get('gap14') or 0):.2f}%</td>"
            "</tr>"
        )
        svg = trade_svg(h["d5"], h["i"], h.get("exit_i")) if h.get("d5") is not None else ""
        cards.append(
            "<article class='trade-card'>"
            f"<header class='card-header'><div><b>#{n} {escape(h['symbol'])}</b> 空 "
            f"<span class='trade-time'>{escape(hm_full(h['t']))} 收 {px_fmt(h['close'])}"
            f" → {escape(hm_full(h['exit_t']))} 收 {px_fmt(h['exit'])}</span></div>"
            f"<div class='card-pnl {_pnl_cls(pnl)}'>{_fmt(pnl)}</div></header>"
            f"{svg}"
            "</article>"
        )
    data_note = "K 線區間見下方。"
    if funnel.get("data_from") and funnel.get("data_to"):
        data_note = (
            f"實際抓到的 5m（含 MA200 暖機與出場）"
            f"{hm_full(int(funnel['data_from']))} → {hm_full(int(funnel['data_to']))}。"
        )
        if funnel.get("data_to_min"):
            data_note += f"各檔最晚一根裡最早的是 {hm_full(int(funnel['data_to_min']))}。"
    late = funnel.get("late") or []
    late_txt = "、".join(late[:30]) + ("…" if len(late) > 30 else "") if late else "無"
    eq = _equity_svg([float(h["60m"]) for h in closed])
    worst = path60["worst"]
    worst_txt = "—" if worst is None else f"{worst:+.2f}%"
    page_size = 400
    link_items = []
    for page_no in range(1, (len(cards) + page_size - 1) // page_size + 1):
        first = (page_no - 1) * page_size + 1
        last = min(page_no * page_size, len(cards))
        link_items.append(f'<li><a href="charts-{page_no:02d}.html">#{first}–#{last}</a></li>')
    chart_links = "\n".join(link_items) or "<li>沒有走完 60 分鐘的交易</li>"
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>幣安 5m 空頭 · {escape(period)}</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,sans-serif}}
.page{{max-width:980px;margin:0 auto;padding:14px 12px 40px}}
h1{{font-size:20px;margin:0 0 8px}} h2{{font-size:16px;margin:18px 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.6}}
.summary,.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin:12px 0}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:108px;border:1px solid #21262d}}
.card b{{display:block;font-size:18px;margin-top:4px}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{padding:5px 4px;border-bottom:1px solid #21262d;text-align:right;white-space:nowrap}}
th:nth-child(2),td:nth-child(2),th:nth-child(4),td:nth-child(4),th:nth-child(6),td:nth-child(6){{text-align:left}}
.card-header{{display:flex;justify-content:space-between;gap:8px;margin-bottom:8px}}
.trade-time{{display:block;color:#8b949e;font-weight:400;font-size:12px}}
.pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.card-pnl{{font-weight:700}}
ol{{margin:6px 0 0;padding-left:18px}} li{{margin:4px 0}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>幣安 5m 空頭排列 · {escape(period)}</h1>
<p class="muted">只回測公開 K 線，沒有下單、沒有送委託。</p>
<h2>觸發規則</h2>
<ol class="muted">
<li>時間框架：5 分鐘。對照用的 15 分 K 只畫在通知裡，這次出場不看它。</li>
<li>標的：幣安 USDT 永續，回測當下 24h 成交額前 {funnel.get('symbols', 0)} 檔（現在的排名，不是每天重排）。加密貨幣 24 小時都算，沒有台股 09:00–13:30。</li>
<li>進場：MA7 &lt; MA14 &lt; MA25，而且前一根收在 MA200 之上、這一根收盤才跌到 MA200 之下。進場價＝這根 5m 收盤。做空。</li>
<li>距離：跌破當下 |MA14−MA200| / MA200 {escape(gap_label)}。已在 MA200 下、只是短均排好的不算。沒有小時濾網。</li>
<li>停損：沒有。</li>
<li>停利：沒有。</li>
<li>時間出場：進場那根收盤之後 60 分鐘的那根 5m 收盤價平倉。15／30／120 分鐘是同一套訊號的對照，不另外進出。</li>
</ol>
<p class="muted">{escape(data_note)} 讀檔失敗 {funnel.get('errors', 0)} 檔。MA200 在區間起點還沒滿 200 根的有 {len(late)} 檔：{escape(late_txt)}。</p>
<h2>結果（60 分鐘出場）</h2>
<div class="cards">
<div class="card">筆數<b>{len(closed)}</b></div>
<div class="card">勝率<b>{stats['60m']['win_rate']:.1f}%</b></div>
<div class="card">總報酬<b class="{_pnl_cls(path60['sum'])}">{path60['sum']:+.2f}</b></div>
<div class="card">平均<b class="{_pnl_cls(path60['avg'])}">{path60['avg']:+.2f}%</b></div>
<div class="card">最大單筆虧<b class="pnl-loss">{worst_txt}</b></div>
<div class="card">最大回撤<b>{path60['mdd']:.2f}</b></div>
<div class="card">總 R<b>—</b></div>
</div>
<p class="muted">總報酬是每筆 60 分鐘空頭報酬直接相加（單位：百分點），每筆名目相同，可以同時持有很多筆，不是複利，也不是單一帳戶淨值。沒有停損，所以沒有 R。最大回撤是這條相加曲線從高點回落的百分點。</p>
<p class="muted">{'<br/>'.join(escape(s) for s in horizons_txt)}</p>
<div class="equity">{eq}</div>
<p class="muted">上圖是各筆 60 分鐘損益依時間相加。</p>
{"<table><thead><tr><th>MA14 離 MA200</th><th>筆數</th><th>60m 勝率</th><th>60m 均</th><th>60m 加總</th></tr></thead><tbody>" + "".join(ab_rows) + "</tbody></table>" if ab_rows else ""}
</section>
<section class="summary">
<h2>逐筆（進場 → 60 分鐘出場）</h2>
<table>
<thead><tr><th>#</th><th>標的</th><th>方向</th><th>進場</th><th>進場價</th><th>出場</th><th>出場價</th><th>損益</th><th>15m</th><th>30m</th><th>120m</th><th>離14</th></tr></thead>
<tbody>
{''.join(rows) or "<tr><td colspan='12'>無</td></tr>"}
</tbody></table>
</section>
<h2>K 線</h2>
<p class="muted">每一筆一張 5m 圖，虛線標進場和 60 分鐘出場。黃 MA7、橘 MA14、紫 MA25、白 MA200。圖太多，拆成多頁。</p>
<ul class="muted">
{chart_links}
</ul>
</div></body></html>
"""
    path.write_text(html, encoding="utf-8")
    for old in path.parent.glob("charts-*.html"):
        old.unlink()
    for page_i in range(0, len(cards), page_size):
        chunk = cards[page_i : page_i + page_size]
        page_no = page_i // page_size + 1
        name = f"charts-{page_no:02d}.html"
        first, last = page_i + 1, page_i + len(chunk)
        page_html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>K 線 {first}–{last}</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,sans-serif}}
.page{{max-width:720px;margin:0 auto;padding:14px 12px 32px}}
a{{color:#79c0ff}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px;margin:12px 0}}
.card-header{{display:flex;justify-content:space-between;gap:8px;margin-bottom:8px}}
.trade-time{{display:block;color:#8b949e;font-weight:400;font-size:12px}}
.pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.card-pnl{{font-weight:700}}
.muted{{color:#8b949e;font-size:13px}}
</style></head><body>
<div class="page">
<p class="muted"><a href="index.html">回總表</a> · 第 {page_no} 頁 · #{first}–#{last}</p>
<p class="muted">虛線「進」是做空進場收盤，「出」是 60 分鐘後那根收盤。白線是 MA200。</p>
{''.join(chunk)}
</div></body></html>
"""
        (path.parent / name).write_text(page_html, encoding="utf-8")
    csv_path = path.with_name("trades.csv")
    lines = ["#,symbol,side,entry_time,entry,exit_time,exit,pnl_60m_pct,pnl_15m_pct,pnl_30m_pct,pnl_120m_pct,gap14_pct"]
    for n, h in enumerate(closed, 1):
        lines.append(
            ",".join(
                [
                    str(n),
                    h["symbol"],
                    "short",
                    hm_full(h["t"]),
                    f"{h['close']:.10g}",
                    hm_full(h["exit_t"]),
                    f"{h['exit']:.10g}",
                    "" if h.get("60m") is None else f"{h['60m']:.6f}",
                    "" if h.get("15m") is None else f"{h['15m']:.6f}",
                    "" if h.get("30m") is None else f"{h['30m']:.6f}",
                    "" if h.get("120m") is None else f"{h['120m']:.6f}",
                    f"{float(h.get('gap14') or 0):.6f}",
                ]
            )
        )
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def cmd_backtest(args) -> int:
    dated = bool(getattr(args, "from_date", "") or getattr(args, "to_date", ""))
    if dated:
        if not args.from_date or not args.to_date:
            print("要同時給 --from-date 和 --to-date，例如 --from-date 2026-11-03 --to-date 2026-12-02", flush=True)
            return 2
        start_ms, end_ms, period = taipei_range_ms(args.from_date, args.to_date)
    else:
        days = max(1, int(args.days))
        now = datetime.now(TZ)
        end_ms = int(now.timestamp() * 1000)
        start_ms = end_ms - days * 24 * 60 * 60 * 1000
        period = f"{datetime.fromtimestamp(start_ms / 1000, TZ).strftime('%Y-%m-%d %H:%M')} → {now.strftime('%Y-%m-%d %H:%M')} ({days}d)"
    print("只回測，不下單。", flush=True)
    if args.symbol:
        symbols = [s.strip().upper() for s in args.symbol]
        print(f"回測指定 {len(symbols)} 個：{', '.join(symbols)}", flush=True)
    else:
        print("載入標的…", flush=True)
        symbols = universe(args.limit)
        print(f"回測成交額前 {len(symbols)} 檔 · {period}", flush=True)
    t0 = time.time()
    hits_all, funnel = backtest_all(symbols, start_ms, end_ms, store_d15=not dated)
    funnel["hits_all"] = len(hits_all)
    ablation = {"all": summarize_hits(hits_all)}
    for g in GAP_PCTS:
        ablation[str(int(g))] = summarize_hits(filter_hits_by_gap(hits_all, g))
    gap_pct = None if args.gap <= 0 else float(args.gap)
    hits = filter_hits_by_gap(hits_all, gap_pct)
    funnel["hits"] = len(hits)
    stats = summarize_hits(hits)
    print(f"完成 {time.time()-t0:.1f}s　未限制 {len(hits_all)} → ≤{gap_pct:g}% {stats['count']} / {stats['symbols']} 檔" if gap_pct else f"完成 {time.time()-t0:.1f}s　訊號 {stats['count']} / {stats['symbols']} 檔", flush=True)
    for g in GAP_PCTS:
        st = ablation[str(int(g))]
        print(
            f"  MA14離MA200 ≤{int(g)}%　{st['count']} 筆　"
            f"15m {st['15m']['win_rate']:.1f}% 均 {st['15m']['avg']:+.2f}%　"
            f"60m {st['60m']['win_rate']:.1f}% 均 {st['60m']['avg']:+.2f}%",
            flush=True,
        )
    pin_hits = pin_chart_hits(hits_all) if PIN_CHART_SYMBOLS else []
    pin_txt = f"固定 {', '.join(sorted(PIN_CHART_SYMBOLS))} {len(pin_hits)} 筆　" if pin_hits else ""
    print(
        f"圖卡 {('≤'+format(gap_pct, 'g')+'%') if gap_pct else '不限'}　"
        f"{pin_txt}"
        f"當下15m空排 {stats['k15']['align']}/{stats['k15']['n']}　年線下 {stats['k15']['below']}/{stats['k15']['n']}\n"
        f"15m {stats['15m']['win_rate']:.1f}% 均 {stats['15m']['avg']:+.2f}%　"
        f"30m {stats['30m']['win_rate']:.1f}% 均 {stats['30m']['avg']:+.2f}%　"
        f"60m {stats['60m']['win_rate']:.1f}% 均 {stats['60m']['avg']:+.2f}%　"
        f"120m {stats['120m']['win_rate']:.1f}% 均 {stats['120m']['avg']:+.2f}%",
        flush=True,
    )
    if args.html:
        html_path = Path(args.html)
        if not html_path.is_absolute():
            html_path = ROOT / html_path
    elif dated:
        html_path = ROOT / "docs" / "binance-5m-short-month" / "index.html"
    elif args.pages:
        html_path = PAGES
    else:
        html_path = ROOT / "output" / "binance_5m_short.html"
    if dated:
        closed = [h for h in hits if h.get("60m") is not None]
        path60 = trade_path_stats([float(h["60m"]) for h in closed])
        worst = path60["worst"]
        print(
            f"60m 出場 {len(closed)} 筆　勝率 {stats['60m']['win_rate']:.1f}%　"
            f"加總 {path60['sum']:+.2f}　均 {path60['avg']:+.2f}%　"
            f"最差 {worst if worst is not None else 0:+.2f}%　回撤 {path60['mdd']:.2f}",
            flush=True,
        )
        if funnel.get("data_from"):
            print(
                f"5m 覆蓋 {hm_full(int(funnel['data_from']))} → {hm_full(int(funnel['data_to']))}"
                f"　暖機不足 {len(funnel.get('late') or [])} 檔",
                flush=True,
            )
        write_month_report(html_path, hits, stats, funnel, period, ablation=ablation, gap_pct=gap_pct)
    else:
        write_report(
            html_path,
            hits,
            stats,
            funnel,
            period,
            chart_limit=args.chart_limit,
            ablation=ablation,
            gap_pct=gap_pct,
            pin_hits=pin_hits,
        )
    dump_hits_json(html_path.parent / "hits.json", hits, stats, funnel, period, ablation=ablation, gap_pct=gap_pct)
    try:
        under_repo = html_path.resolve().is_relative_to(ROOT.resolve())
    except Exception:
        under_repo = False
    if under_repo and (args.pages or html_path.parent == PAGES.parent or dated):
        write_view_html(html_path)
    print(f"報告 {html_path}", flush=True)
    return 0


def wait_next_5m_close() -> None:
    now = time.time()
    nxt = (int(now) // 300 + 1) * 300 + 2
    time.sleep(max(1, nxt - now))


def test_telegram() -> int:
    apply_keys()
    ok = telegram_send("5m 空頭排列監看測試\n如果你看到這則，Telegram 已通。")
    print("Telegram 測試", "成功" if ok else "失敗（檢查 token / chat id）")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description="幣安 5m 空頭排列 Telegram 監看")
    p.add_argument("--once", action="store_true", help="只掃剛收盤的五分 K，然後結束")
    p.add_argument("--test", action="store_true", help="只測 Telegram 通不通")
    p.add_argument("--dry-run", action="store_true", help="有訊號只印、不送 Telegram")
    p.add_argument("--symbol", action="append", default=[], help="只掃這些合約，可重複")
    p.add_argument("--backtest", action="store_true", help="回測近 N 天並出報告")
    p.add_argument("--days", type=int, default=2, help="回測天數（預設 2；有起迄日時忽略）")
    p.add_argument("--from-date", default="", help="回測起日 YYYY-MM-DD 台北，含當天")
    p.add_argument("--to-date", default="", help="回測迄日 YYYY-MM-DD 台北，含當天")
    p.add_argument("--pages", action="store_true", help="寫入 docs/binance-5m-short/")
    p.add_argument("--html", default="", help="回測 HTML 路徑")
    p.add_argument("--chart-limit", type=int, default=30, help="報告圖卡最多幾張")
    p.add_argument("--limit", type=int, default=UNIVERSE_LIMIT, help="只掃 24h 成交額前 N 檔（預設 100）")
    p.add_argument(
        "--gap",
        type=float,
        default=DEFAULT_GAP_PCT,
        help="跌破時 MA14 離 MA200 最大％（1/2/3/4；0＝不限；預設 3）",
    )
    args = p.parse_args()
    apply_keys()
    if args.test:
        return test_telegram()
    if args.backtest:
        return cmd_backtest(args)

    seen = load_seen()
    if args.symbol:
        symbols = [s.strip().upper() for s in args.symbol]
        print(f"監看指定 {len(symbols)} 個：{', '.join(symbols)}", flush=True)
    else:
        print("載入標的…", flush=True)
        symbols = universe(args.limit)
        print(
            f"監看成交額前 {len(symbols)} 檔。5m 7<14<25 跌破 MA200，MA14 離 MA200 ≤{args.gap:g}% 才推；圖附當下 15m K。",
            flush=True,
        )
    uni_ts = time.time()

    def round_once() -> None:
        nonlocal symbols, uni_ts
        if not args.symbol and time.time() - uni_ts > 1800:
            symbols = universe(args.limit)
            uni_ts = time.time()
            print(f"更新標的 {len(symbols)}", flush=True)
        t0 = time.time()
        events = scan_all(symbols, max_gap_pct=None if args.gap <= 0 else args.gap)
        new = [e for e in events if key_of(e) not in seen]
        print(
            f"[{datetime.now(TZ).strftime('%H:%M:%S')}] "
            f"掃完 {len(symbols)} 用 {time.time()-t0:.1f}s　新訊號 {len(new)}",
            flush=True,
        )
        for ev in new:
            seen.add(key_of(ev))
            notify(ev, dry_run=args.dry_run)
        if new:
            save_seen(seen)

    round_once()
    if args.once:
        return 0
    print("watch 中，每根 5m 收盤掃一次（Ctrl+C 停）", flush=True)
    try:
        while True:
            wait_next_5m_close()
            round_once()
    except KeyboardInterrupt:
        print("\n已停止。")
        save_seen(seen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
