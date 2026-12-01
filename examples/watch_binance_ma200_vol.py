#!/usr/bin/env python3
"""幣安 1h：收盤站上 MA200，且這根成交量至少是前一根的 2 倍。

TRUMPUSDC 2026-12-01 21:00（台北）就是這條：收 0.826 站上 MA200 0.815，
量 113 萬是前一根 52 萬的 2.2 倍。22:00 以後已經在均線上，不再重報。

    python3 examples/watch_binance_ma200_vol.py --symbol TRUMPUSDC --backtest 14
    python3 examples/watch_binance_ma200_vol.py --once
    python3 examples/watch_binance_ma200_vol.py
    python3 examples/watch_binance_ma200_vol.py --test

Telegram 填在下面，或用環境變數 TELEGRAM_BOT_TOKEN、TELEGRAM_CHAT_ID。沒填就只印在終端。
同一根 K 不重發。監看的是剛收盤的那一根，歷史用 --backtest。
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

# —— 填這裡 ——
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""

TZ = timezone(timedelta(hours=8))
BASE = "https://www.binance.com"
SEEN_PATH = Path(__file__).resolve().parents[1] / "output" / "binance_ma200_vol_seen.json"
INTERVAL_MS = 3_600_000
VOL_MULT = 2.0

_TLS = threading.local()
_RATE_LOCK = threading.Lock()
_PAUSE_UNTIL = 0.0


def get_session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0", "Clienttype": "web", "Accept": "application/json"})
        _TLS.session = s
    return s


def apply_keys() -> None:
    if TELEGRAM_BOT_TOKEN.strip():
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN.strip())
    if TELEGRAM_CHAT_ID.strip():
        os.environ.setdefault("TELEGRAM_CHAT_ID", TELEGRAM_CHAT_ID.strip())


def telegram_ready() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())


def sma(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        cs = np.cumsum(np.insert(np.asarray(a, dtype=np.float64), 0, 0.0))
        out[n - 1 :] = (cs[n:] - cs[:-n]) / n
    return out


def get_json(path: str, params=None, retries: int = 6):
    global _PAUSE_UNTIL
    last: BaseException = RuntimeError(f"request failed: {path}")
    for i in range(retries):
        wait = _PAUSE_UNTIL - time.time()
        if wait > 0:
            time.sleep(wait)
        try:
            r = get_session().get(BASE + path, params=params, timeout=20)
            used = int(r.headers.get("x-mbx-used-weight-1m") or 0)
            if used > 1800:
                with _RATE_LOCK:
                    nxt = (int(time.time()) // 60 + 1) * 60 + 1.2
                    _PAUSE_UNTIL = max(_PAUSE_UNTIL, nxt)
            if r.status_code in (429, 418):
                ra = float(r.headers.get("Retry-After") or (1.6 * (i + 1)))
                with _RATE_LOCK:
                    _PAUSE_UNTIL = max(_PAUSE_UNTIL, time.time() + ra)
                last = RuntimeError(f"HTTP {r.status_code} on {path}")
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(0.45 * (i + 1))
    raise last


def bars_to_dict(bars: list) -> dict:
    """bars: kline rows, or [open_ms, open, high, low, close, volume]."""
    if not bars:
        return {
            "t": np.array([], np.int64),
            "o": np.array([], np.float64),
            "h": np.array([], np.float64),
            "l": np.array([], np.float64),
            "c": np.array([], np.float64),
            "v": np.array([], np.float64),
        }
    rows = [(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])) for x in bars]
    return {
        "t": np.array([r[0] for r in rows], np.int64),
        "o": np.array([r[1] for r in rows], np.float64),
        "h": np.array([r[2] for r in rows], np.float64),
        "l": np.array([r[3] for r in rows], np.float64),
        "c": np.array([r[4] for r in rows], np.float64),
        "v": np.array([r[5] for r in rows], np.float64),
    }


def with_ma200(d: dict) -> dict:
    out = dict(d)
    out["m200"] = sma(out["c"], 200)
    return out


def signal_at(d: dict, i: int, vol_mult: float = VOL_MULT) -> dict | None:
    """收盤由 MA200 下（或剛好在線上）收到線上，且量能 >= 前一根的 vol_mult 倍。"""
    c, v, m = d["c"], d["v"], d["m200"]
    if i < 200 or i >= len(c):
        return None
    if not np.isfinite(m[i]) or not np.isfinite(m[i - 1]):
        return None
    if not (c[i - 1] <= m[i - 1] and c[i] > m[i]):
        return None
    prev = float(v[i - 1])
    if prev <= 0:
        return None
    ratio = float(v[i] / prev)
    if ratio < vol_mult:
        return None
    return {
        "i": i,
        "t": int(d["t"][i]),
        "o": float(d["o"][i]),
        "h": float(d["h"][i]),
        "l": float(d["l"][i]),
        "c": float(c[i]),
        "ma200": float(m[i]),
        "vol": float(v[i]),
        "prev_vol": prev,
        "vol_ratio": ratio,
    }


def find_signals(d: dict, vol_mult: float = VOL_MULT, since_ms: int = 0) -> list[dict]:
    d = with_ma200(d)
    out = []
    for i in range(200, len(d["c"])):
        if int(d["t"][i]) < since_ms:
            continue
        hit = signal_at(d, i, vol_mult)
        if hit is not None:
            out.append(hit)
    return out


def hm(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%m-%d %H:%M")


def px(x: float) -> str:
    if abs(x) >= 100:
        return f"{x:.2f}"
    return f"{x:.4f}".rstrip("0").rstrip(".")


def vol_txt(x: float) -> str:
    if x >= 100_000:
        return f"{x / 1_000_000:.2f}M"
    if x >= 1_000:
        return f"{x / 1_000:.1f}K"
    return f"{x:.0f}"


def format_alert(symbol: str, ev: dict) -> str:
    return (
        f"{symbol} 1h 收盤站上 MA200\n"
        f"{hm(ev['t'])}\n"
        f"收 {px(ev['c'])}  MA200 {px(ev['ma200'])}\n"
        f"量 {vol_txt(ev['vol'])} = 前一根 {vol_txt(ev['prev_vol'])} 的 {ev['vol_ratio']:.2f} 倍\n"
        f"這根低點 {px(ev['l'])}。收盤跌回 MA200 下，或跌破這根低點，這次不算。"
    )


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


def key_of(symbol: str, ev: dict) -> str:
    return f"{symbol}:{ev['t']}"


def telegram_send(text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    try:
        r = get_session().post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text[:3900],
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        return bool(r.ok)
    except requests.RequestException:
        return False


def notify(symbol: str, ev: dict) -> None:
    text = format_alert(symbol, ev)
    print(text, flush=True)
    print("", flush=True)
    if telegram_ready() and not telegram_send(text):
        print("  Telegram 發送失敗", flush=True)


def clean_symbol(s: str) -> str:
    s = s.strip().upper()
    if not s.isalnum():
        raise SystemExit(f"代號不合法: {s}")
    return s


def universe(min_quote: float) -> list[str]:
    info = get_json("/fapi/v1/exchangeInfo")
    tickers = {t["symbol"]: t for t in get_json("/fapi/v1/ticker/24hr")}
    out = []
    for s in info["symbols"]:
        if s.get("quoteAsset") not in ("USDT", "USDC"):
            continue
        if s.get("status") != "TRADING":
            continue
        if s.get("contractType") not in ("PERPETUAL", "TRADIFI_PERPETUAL"):
            continue
        if s.get("underlyingType") == "INDEX":
            continue
        sym = s["symbol"]
        qv = float((tickers.get(sym) or {}).get("quoteVolume") or 0)
        if qv < min_quote:
            continue
        out.append(sym)
    return sorted(set(out))


def fetch_klines(symbol: str, limit: int = 260, end_ms: int | None = None, drop_forming: bool = True) -> dict | None:
    params: dict = {"symbol": symbol, "interval": "1h", "limit": int(limit)}
    if end_ms is not None:
        params["endTime"] = int(end_ms)
    raw = get_json("/fapi/v1/klines", params=params)
    if not raw:
        return None
    if drop_forming:
        now_ms = int(time.time() * 1000)
        if int(raw[-1][0]) + INTERVAL_MS > now_ms:
            raw = raw[:-1]
    if len(raw) < 201:
        return None
    return bars_to_dict(raw)


def scan_symbol(
    symbol: str,
    vol_mult: float,
    since_ms: int = 0,
    limit: int = 260,
    last_bar_only: bool = False,
) -> list[dict]:
    d = fetch_klines(symbol, limit=limit)
    if d is None:
        return []
    hits = find_signals(d, vol_mult=vol_mult, since_ms=since_ms)
    if last_bar_only and len(d["t"]):
        last_t = int(d["t"][-1])
        hits = [h for h in hits if h["t"] == last_t]
    for h in hits:
        h["symbol"] = symbol
    return hits


def scan_all(symbols: list[str], vol_mult: float, since_ms: int, limit: int, last_bar_only: bool) -> list[dict]:
    found: list[dict] = []
    workers = 8 if len(symbols) > 1 else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(scan_symbol, sym, vol_mult, since_ms, limit, last_bar_only) for sym in symbols
        ]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                hits = fut.result()
            except Exception as e:
                print(f"  err: {e}", flush=True)
                hits = []
            found.extend(hits)
            if done % 80 == 0 or done == len(symbols):
                print(f"  進度 {done}/{len(symbols)} 訊號 {len(found)}", flush=True)
    found.sort(key=lambda h: (h["t"], h.get("symbol", "")))
    return found


def wait_next_close() -> None:
    now = time.time()
    nxt = (int(now) // 3600 + 1) * 3600 + 3
    time.sleep(max(1.0, nxt - now))


def test_telegram() -> int:
    apply_keys()
    ok = telegram_send("MA200 放量站上測試\n如果看到這則，Telegram 已通。")
    print("Telegram 測試", "成功" if ok else "失敗（檢查 token / chat id）")
    return 0 if ok else 1


def run_backtest(symbols: list[str], days: int, vol_mult: float) -> int:
    since_ms = int((time.time() - days * 86400) * 1000)
    limit = min(1500, days * 24 + 220)
    print(f"回測近 {days} 天、{len(symbols)} 個合約，量能 >= 前一根的 {vol_mult:g} 倍", flush=True)
    hits = scan_all(symbols, vol_mult, since_ms, limit, last_bar_only=False)
    print(f"\n共 {len(hits)} 根", flush=True)
    for h in hits:
        print(format_alert(h["symbol"], h), flush=True)
        print("", flush=True)
    return 0


def resolve_symbols(names: list[str], min_quote: float) -> list[str]:
    if names:
        return [clean_symbol(s) for s in names]
    print("載入標的…", flush=True)
    symbols = universe(min_quote)
    print(f"流動永續 {len(symbols)} 個（24h 成交額 >= {min_quote:,.0f}）", flush=True)
    return symbols


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description="幣安 1h 收盤站上 MA200 且量能 >= 前一根 2 倍")
    p.add_argument("--once", action="store_true", help="只掃剛收盤的那一根，然後結束")
    p.add_argument("--test", action="store_true", help="只測 Telegram 通不通")
    p.add_argument("--backtest", type=int, default=0, metavar="DAYS", help="回看近 DAYS 天的收盤訊號")
    p.add_argument("--symbol", action="append", default=[], help="只看這個合約，可重複。例如 TRUMPUSDC")
    p.add_argument("--vol-mult", type=float, default=VOL_MULT, help="這根量至少是前一根的幾倍（預設 2）")
    p.add_argument("--min-quote", type=float, default=1_000_000, help="24h 成交額下限，--symbol 時不用")
    args = p.parse_args()
    apply_keys()
    if args.test:
        return test_telegram()
    if args.vol_mult <= 0:
        raise SystemExit("--vol-mult 要大於 0")

    symbols = resolve_symbols(args.symbol, args.min_quote)
    if not telegram_ready():
        print("Telegram 未填，訊號只印在終端。", flush=True)
    if args.backtest > 0:
        return run_backtest(symbols, args.backtest, args.vol_mult)

    seen = load_seen()
    print(f"監看 {len(symbols)} 個｜1h 收盤站上 MA200 且量 >= 前一根 {args.vol_mult:g} 倍", flush=True)

    def round_once() -> None:
        since_ms = int((time.time() - 3 * 3600) * 1000)
        t0 = time.time()
        hits = scan_all(symbols, args.vol_mult, since_ms, limit=260, last_bar_only=True)
        new = [h for h in hits if key_of(h["symbol"], h) not in seen]
        print(
            f"[{datetime.now(TZ).strftime('%m-%d %H:%M:%S')}] 掃完 {len(symbols)} 用 {time.time() - t0:.1f}s　新訊號 {len(new)}",
            flush=True,
        )
        for h in new:
            seen.add(key_of(h["symbol"], h))
            notify(h["symbol"], h)
        if new:
            save_seen(seen)

    round_once()
    if args.once:
        return 0
    print("每根 1h 收盤掃一次（Ctrl+C 停）", flush=True)
    try:
        while True:
            wait_next_close()
            round_once()
    except KeyboardInterrupt:
        print("\n已停止。")
        save_seen(seen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
