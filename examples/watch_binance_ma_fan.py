#!/usr/bin/env python3
"""幣安永續合約 (USDT-M) 7/14/25/60/99/120 多空微發散站上/跌破 MA200 即時監控。

只在 K 線收盤後判斷（進行中的那根不看），所以訊號不會重繪。
預設是回測用的 V4 標準實戰檔 balanced，可改 V5 高勝率狙擊檔 sniper。
純 Python 3 標準函式庫，不需 pip install。只發通知，不會下單。

    python3 examples/watch_binance_ma_fan.py                 # 監看預設 SOXSUSDT 5m
    python3 examples/watch_binance_ma_fan.py --once          # 只看最新已收盤 K
    python3 examples/watch_binance_ma_fan.py --preset sniper --symbols BTCUSDT ETHUSDT
    python3 examples/watch_binance_ma_fan.py --long-only
    python3 examples/watch_binance_ma_fan.py --test          # 測 Telegram / Discord
    python3 examples/watch_binance_ma_fan.py --verify-csv bars.csv

Telegram 讀 tg_config.env 的 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
（也接受 TG_BOT_TOKEN / TG_CHAT_ID）。Discord 讀 DISCORD_WEBHOOK。
沒填憑證就只印在終端機。同一根 K、以及同方向冷卻期內，重開程式也不會重發。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ======================== 使用者設定區 ========================
SYMBOLS = ["SOXSUSDT"]  # 幣安 USDT-M 永續，例如 ["SOXSUSDT", "BTCUSDT"]
INTERVAL = "5m"
PRESET = "balanced"  # "balanced" = V4 標準實戰檔；"sniper" = V5 高勝率狙擊檔
ENABLE_SHORT = True  # False = 只通知多頭
POLL_SECONDS = 10

# 留空則改看環境變數或專案根 tg_config.env
TG_BOT_TOKEN = ""
TG_CHAT_ID = ""
DISCORD_WEBHOOK = ""
# ============================================================

PRESETS = {
    "balanced": {
        "min_spread": 1.0,  # 最小總帶寬 %（防糾結）
        "max_spread": 4.0,  # 最大總帶寬 %（防過熱）
        "fresh_bars": 60,  # 近 N 根內曾觸及 MA200（抓第一波）
        "max_ext200": 3.0,  # 距 MA200 最大乖離 %（防追高／追空）
        "min_vol_ratio": 1.0,  # 近 3 根最大量 >= N 倍 20 均量
        "min_atr_pct": 0.30,  # ATR14/Close %（過濾無量盤）
        "cooldown_bars": 15,  # 同方向冷卻 K 棒數
    },
    "sniper": {
        "min_spread": 1.2,
        "max_spread": 3.5,
        "fresh_bars": 36,
        "max_ext200": 2.5,
        "min_vol_ratio": 1.1,
        "min_atr_pct": 0.30,
        "cooldown_bars": 15,
    },
}

# fapi.binance.com 在部分網路會回 451；www.binance.com 是同一組永續 K 線，黏帶監看也走這條。
API_HOSTS = (
    "https://fapi.binance.com",
    "https://www.binance.com",
)
_api_host = API_HOSTS[0]
_announced_fallback = False
FETCH_LIMIT = 300
MIN_BARS = 270  # balanced 至少要 266 根已收盤 K（MA200 + 60 根新鮮度）
TZ = timezone(timedelta(hours=8))
REPO = Path(__file__).resolve().parents[1]
STATE_PATH = REPO / "output" / "binance_ma_fan_state.json"
_DOTENV_DONE = False


def interval_ms(interval: str) -> int:
    known = {
        "1m": 60_000,
        "3m": 180_000,
        "5m": 300_000,
        "15m": 900_000,
        "30m": 1_800_000,
        "1h": 3_600_000,
        "2h": 7_200_000,
        "4h": 14_400_000,
        "1d": 86_400_000,
    }
    if interval in known:
        return known[interval]
    unit = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    if len(interval) >= 2 and interval[-1] in unit and interval[:-1].isdigit():
        return int(interval[:-1]) * unit[interval[-1]]
    return known["5m"]


def rolling_sma(arr, period: int):
    out = [None] * len(arr)
    acc = 0.0
    for i, val in enumerate(arr):
        acc += val
        if i >= period:
            acc -= arr[i - period]
        if i >= period - 1:
            out[i] = acc / period
    return out


def compute_atr14(candles):
    tr = [candles[0]["h"] - candles[0]["l"]]
    for i in range(1, len(candles)):
        h, l, pc = candles[i]["h"], candles[i]["l"], candles[i - 1]["c"]
        tr.append(max(h - l, abs(h - pc), abs(l - pc)))
    return rolling_sma(tr, 14)


def prepare_series(candles) -> dict:
    closes = [x["c"] for x in candles]
    return {
        "closes": closes,
        "highs": [x["h"] for x in candles],
        "lows": [x["l"] for x in candles],
        "vols": [x["v"] for x in candles],
        "ma": {p: rolling_sma(closes, p) for p in (7, 14, 25, 60, 99, 120, 200)},
        "vma20": rolling_sma([x["v"] for x in candles], 20),
        "atr14": compute_atr14(candles),
    }


def eval_bar(series: dict, candles, i: int, cfg: dict, preset_name: str, enable_short: bool):
    """單根判斷。series 必須由同一份 candles 先算好，且只用到 i 與更早的值。"""
    closes, highs, lows, vols = series["closes"], series["highs"], series["lows"], series["vols"]
    ma, vma20, atr14 = series["ma"], series["vma20"], series["atr14"]
    if closes[i] <= 0:
        return None
    needed = (
        ma[7][i], ma[14][i], ma[25][i], ma[60][i], ma[99][i], ma[120][i], ma[200][i],
        ma[7][i - 3], ma[120][i - 3], vma20[i], atr14[i],
    )
    if any(v is None or v <= 0 for v in needed):
        return None

    def is_bull6(k):
        return ma[7][k] > ma[14][k] > ma[25][k] > ma[60][k] > ma[99][k] > ma[120][k]

    def is_bear6(k):
        return ma[7][k] < ma[14][k] < ma[25][k] < ma[60][k] < ma[99][k] < ma[120][k]

    vol_ratio = max(vols[i - 2 : i + 1]) / max(1e-9, vma20[i])
    atr_pct = atr14[i] / closes[i] * 100.0
    if vol_ratio < cfg["min_vol_ratio"] or atr_pct < cfg["min_atr_pct"]:
        return None

    # --- 多頭：六線多頭排列，收盤剛站上 MA200，帶寬正在張開 ---
    if is_bull6(i) and closes[i] > ma[200][i]:
        just_started = not all(is_bull6(k) and closes[k] > ma[200][k] for k in range(i - 4, i))
        spr = (ma[7][i] - ma[120][i]) / ma[120][i] * 100.0
        spr_prev = (ma[7][i - 3] - ma[120][i - 3]) / ma[120][i - 3] * 100.0
        min_gap = min(
            (ma[7][i] - ma[14][i]) / ma[14][i] * 100.0,
            (ma[14][i] - ma[25][i]) / ma[25][i] * 100.0,
            (ma[25][i] - ma[60][i]) / ma[60][i] * 100.0,
            (ma[60][i] - ma[99][i]) / ma[99][i] * 100.0,
            (ma[99][i] - ma[120][i]) / ma[120][i] * 100.0,
        )
        slopes_ok = all(ma[p][i] > ma[p][i - 1] for p in (7, 14, 25, 60))
        fresh_ok = any(lows[k] <= ma[200][k] * 1.003 for k in range(i - cfg["fresh_bars"], i + 1))
        ext200 = (closes[i] - ma[200][i]) / ma[200][i] * 100.0

        if (
            just_started
            and cfg["min_spread"] <= spr <= cfg["max_spread"]
            and spr > spr_prev + 0.10
            and min_gap >= 0.03
            and slopes_ok
            and fresh_ok
            and ext200 <= cfg["max_ext200"]
        ):
            risk = max(closes[i] * 0.008, min(closes[i] * 0.025, 2.0 * atr14[i]))
            return {
                "side": "LONG",
                "ts": candles[i]["ts"],
                "price": closes[i],
                "ma200": ma[200][i],
                "spread": spr,
                "ext200": ext200,
                "vol_ratio": vol_ratio,
                "atr_pct": atr_pct,
                "sl": closes[i] - risk,
                "be_trigger": closes[i] + 1.5 * risk,
                "trail_ma": "MA14" if preset_name == "balanced" else "MA25",
            }

    # --- 空頭：六線空頭排列，收盤剛跌破 MA200 ---
    if enable_short and is_bear6(i) and closes[i] < ma[200][i]:
        just_started = not all(is_bear6(k) and closes[k] < ma[200][k] for k in range(i - 4, i))
        spr = (ma[120][i] - ma[7][i]) / ma[120][i] * 100.0
        spr_prev = (ma[120][i - 3] - ma[7][i - 3]) / ma[120][i - 3] * 100.0
        min_gap = min(
            (ma[14][i] - ma[7][i]) / ma[14][i] * 100.0,
            (ma[25][i] - ma[14][i]) / ma[25][i] * 100.0,
            (ma[60][i] - ma[25][i]) / ma[60][i] * 100.0,
            (ma[99][i] - ma[60][i]) / ma[99][i] * 100.0,
            (ma[120][i] - ma[99][i]) / ma[120][i] * 100.0,
        )
        slopes_ok = all(ma[p][i] < ma[p][i - 1] for p in (7, 14, 25, 60))
        fresh_ok = any(highs[k] >= ma[200][k] * 0.997 for k in range(i - cfg["fresh_bars"], i + 1))
        ext200 = (ma[200][i] - closes[i]) / ma[200][i] * 100.0

        if (
            just_started
            and cfg["min_spread"] <= spr <= cfg["max_spread"]
            and spr > spr_prev + 0.10
            and min_gap >= 0.03
            and slopes_ok
            and fresh_ok
            and ext200 <= cfg["max_ext200"]
        ):
            risk = max(closes[i] * 0.008, min(closes[i] * 0.025, 2.0 * atr14[i]))
            return {
                "side": "SHORT",
                "ts": candles[i]["ts"],
                "price": closes[i],
                "ma200": ma[200][i],
                "spread": spr,
                "ext200": ext200,
                "vol_ratio": vol_ratio,
                "atr_pct": atr_pct,
                "sl": closes[i] + risk,
                "be_trigger": closes[i] - 1.5 * risk,
                "trail_ma": "MA14" if preset_name == "balanced" else "MA25",
            }

    return None


def check_signal(candles, preset_name: str = "balanced", enable_short: bool = True, idx: int = -1):
    """檢查指定已收盤 K（預設最後一根）是否為多／空微發散站上／跌破 MA200。

    前 4 根並非每一根都已同時滿足「六線發散 + 站上／跌破 MA200」才算剛啟動。
    只用到這一根以前的資料，後面的 K 不會改寫這一根的判斷。
    """
    n = len(candles)
    i = n + idx if idx < 0 else idx
    cfg = PRESETS[preset_name]
    if i < 0 or i >= n or i < 205 + cfg["fresh_bars"]:
        return None
    return eval_bar(prepare_series(candles), candles, i, cfg, preset_name, enable_short)


def iter_signals(candles, preset_name: str = "balanced", enable_short: bool = True, interval: str = "5m"):
    """每根已收盤 K 都用同一組均線判斷。alert=True 代表通過同方向冷卻、即時監控會推。"""
    cfg = PRESETS[preset_name]
    series = prepare_series(candles)
    start = 205 + cfg["fresh_bars"]
    cooldown_ms = cfg["cooldown_bars"] * interval_ms(interval)
    last_ts: dict[str, int] = {}
    found = []
    for i in range(start, len(candles)):
        sig = eval_bar(series, candles, i, cfg, preset_name, enable_short)
        if not sig:
            continue
        alert = sig["ts"] - last_ts.get(sig["side"], 0) > cooldown_ms
        if alert:
            last_ts[sig["side"]] = sig["ts"]
        found.append({**sig, "idx": i, "alert": alert})
    return series, found


def simulate_trade(candles, series: dict, entry_idx: int, sig: dict) -> dict:
    """收盤價進場。下一根起：跳空或刺到停損先出；否則收盤跌破／站回移動均線才出。

    移動停利要先有一根收在均線獲利的那一側，才把之後的跌破／站回當出場。
    +1.5R 那根若沒停損，下一根起停損改掛進場價。同一根先看進場當下已經生效的停損。
    """
    side = sig["side"]
    entry = float(sig["price"])
    stop = float(sig["sl"])
    be = float(sig["be_trigger"])
    trail_n = 14 if sig["trail_ma"] == "MA14" else 25
    trail = series["ma"][trail_n]
    armed = False
    ma0 = trail[entry_idx]
    if ma0 is None:
        seen_trail = False
    elif side == "LONG":
        seen_trail = entry >= ma0
    else:
        seen_trail = entry <= ma0
    exit_i = len(candles) - 1
    exit_px = float(candles[-1]["c"])
    reason = "open"
    for j in range(entry_idx + 1, len(candles)):
        o, h, l, c = candles[j]["o"], candles[j]["h"], candles[j]["l"], candles[j]["c"]
        ma = trail[j]
        if side == "LONG":
            if o <= stop:
                exit_i, exit_px, reason = j, o, "be" if armed else "stop"
                break
            if l <= stop:
                exit_i, exit_px, reason = j, stop, "be" if armed else "stop"
                break
            if seen_trail and ma is not None and c < ma:
                exit_i, exit_px, reason = j, c, "trail"
                break
            if ma is not None and c >= ma:
                seen_trail = True
            if not armed and h >= be:
                armed = True
                stop = entry
        else:
            if o >= stop:
                exit_i, exit_px, reason = j, o, "be" if armed else "stop"
                break
            if h >= stop:
                exit_i, exit_px, reason = j, stop, "be" if armed else "stop"
                break
            if seen_trail and ma is not None and c > ma:
                exit_i, exit_px, reason = j, c, "trail"
                break
            if ma is not None and c <= ma:
                seen_trail = True
            if not armed and l <= be:
                armed = True
                stop = entry
    risk_pct = abs(entry - float(sig["sl"])) / entry * 100.0
    pnl = (exit_px - entry) / entry * 100.0
    if side == "SHORT":
        pnl = -pnl
    return {
        "exit_idx": exit_i,
        "exit_ts": candles[exit_i]["ts"],
        "exit_px": exit_px,
        "reason": reason,
        "pnl_pct": pnl,
        "r_mult": pnl / risk_pct if risk_pct else 0.0,
        "bars": exit_i - entry_idx,
    }


def parse_klines(raw, now_ms: int) -> list[dict]:
    """幣安 K 線陣列轉成已收盤 dict。close_time 還在未來的那根（進行中）直接丟掉。"""
    if isinstance(raw, dict):
        raise RuntimeError(str(raw.get("msg") or raw))
    candles = []
    for k in raw:
        close_time = int(k[6])
        if close_time > now_ms:
            continue
        candles.append({
            "ts": int(k[0]),
            "close_ts": close_time,
            "o": float(k[1]),
            "h": float(k[2]),
            "l": float(k[3]),
            "c": float(k[4]),
            "v": float(k[5]),
        })
    return candles


def fetch_klines(symbol: str, interval: str = "5m", limit: int = FETCH_LIMIT, now_ms: int | None = None):
    global _api_host, _announced_fallback
    params = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "limit": limit})
    hosts = [_api_host] + [h for h in API_HOSTS if h != _api_host]
    last_error: urllib.error.HTTPError | None = None
    for host in hosts:
        req = urllib.request.Request(
            f"{host}/fapi/v1/klines?{params}",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_error = e
            # 451/403 是地區或節點封鎖，換備援網域；400 這類標的錯誤不要藏起來。
            if e.code in (403, 451) and host != hosts[-1]:
                continue
            raise
        if host != API_HOSTS[0] and not _announced_fallback:
            code = last_error.code if last_error is not None else 451
            print(f"[行情] fapi.binance.com 回 HTTP {code}，改走 {host}", flush=True)
            _announced_fallback = True
        _api_host = host
        if now_ms is None:
            now_ms = int(time.time() * 1000)
        return parse_klines(raw, now_ms)
    assert last_error is not None
    raise last_error


def _get_klines_raw(params: dict):
    """沿用 fetch_klines 的網域切換，回傳幣安原始陣列。"""
    global _api_host, _announced_fallback
    query = urllib.parse.urlencode(params)
    hosts = [_api_host] + [h for h in API_HOSTS if h != _api_host]
    last_error: urllib.error.HTTPError | None = None
    for host in hosts:
        req = urllib.request.Request(
            f"{host}/fapi/v1/klines?{query}",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code in (403, 451) and host != hosts[-1]:
                continue
            raise
        if isinstance(raw, dict):
            raise RuntimeError(str(raw.get("msg") or raw))
        if host != API_HOSTS[0] and not _announced_fallback:
            code = last_error.code if last_error is not None else 451
            print(f"[行情] fapi.binance.com 回 HTTP {code}，改走 {host}", flush=True)
            _announced_fallback = True
        _api_host = host
        return raw
    assert last_error is not None
    raise last_error


def fetch_klines_range(symbol: str, interval: str, start_ms: int, end_ms: int | None = None) -> list[dict]:
    """由 start_ms 拉到 end_ms 的已收盤 K，含頭不含未收盤的最後一根。"""
    step = interval_ms(interval)
    if end_ms is None:
        end_ms = int(time.time() * 1000)
    candles: list[dict] = []
    seen: set[int] = set()
    cursor = start_ms
    while cursor < end_ms:
        raw = _get_klines_raw({
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": 1500,
        })
        if not raw:
            break
        for k in raw:
            ts = int(k[0])
            close_time = int(k[6])
            if ts in seen or close_time > end_ms:
                continue
            seen.add(ts)
            candles.append({
                "ts": ts,
                "close_ts": close_time,
                "o": float(k[1]),
                "h": float(k[2]),
                "l": float(k[3]),
                "c": float(k[4]),
                "v": float(k[5]),
            })
        nxt = int(raw[-1][0]) + step
        if nxt <= cursor:
            break
        cursor = nxt
        if len(raw) < 1500:
            break
        time.sleep(0.05)
    candles.sort(key=lambda x: x["ts"])
    return candles


def maybe_alert(symbol, candles, preset_name, enable_short, last_bar_ts, last_alert_ts, bar_ms):
    """決定這根新收盤 K 要不要通知。回傳新的狀態，不改到傳入的 dict。"""
    last_bar_ts = dict(last_bar_ts)
    last_alert_ts = dict(last_alert_ts)
    if len(candles) < MIN_BARS:
        return None, last_bar_ts, last_alert_ts, "short_history"
    latest_ts = int(candles[-1]["ts"])
    if last_bar_ts.get(symbol) == latest_ts:
        return None, last_bar_ts, last_alert_ts, "same_bar"
    last_bar_ts[symbol] = latest_ts
    sig = check_signal(candles, preset_name=preset_name, enable_short=enable_short, idx=-1)
    if not sig:
        return None, last_bar_ts, last_alert_ts, "no_signal"
    key = f"{symbol}|{sig['side']}"
    cooldown_ms = PRESETS[preset_name]["cooldown_bars"] * bar_ms
    if latest_ts - int(last_alert_ts.get(key, 0)) > cooldown_ms:
        last_alert_ts[key] = latest_ts
        return sig, last_bar_ts, last_alert_ts, "alert"
    return None, last_bar_ts, last_alert_ts, "cooldown"


def load_csv_candles(csv_path: str) -> list[dict]:
    candles = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = {"open_time", "open", "high", "low", "close", "volume"} - fields
        if missing:
            raise SystemExit(f"CSV 缺少欄位: {', '.join(sorted(missing))}")
        for r in reader:
            candles.append({
                "ts": int(float(r["open_time"])),
                "o": float(r["open"]),
                "h": float(r["high"]),
                "l": float(r["low"]),
                "c": float(r["close"]),
                "v": float(r["volume"]),
            })
    return candles


def scan_csv(candles, preset_name: str, interval: str = "5m") -> list[dict]:
    """用跟即時相同的 300 根視窗掃歷史，並套同方向冷卻。"""
    start = max(MIN_BARS, len(candles) - 1500)
    hits = []
    last_ts: dict[str, int] = {}
    cooldown_ms = PRESETS[preset_name]["cooldown_bars"] * interval_ms(interval)
    for idx in range(start, len(candles)):
        window = candles[max(0, idx - (FETCH_LIMIT - 1)) : idx + 1]
        sig = check_signal(window, preset_name=preset_name, enable_short=True, idx=-1)
        if sig and sig["ts"] - last_ts.get(sig["side"], 0) > cooldown_ms:
            last_ts[sig["side"]] = sig["ts"]
            hits.append(sig)
    return hits


def fmt_px(price: float) -> str:
    ax = abs(price)
    if ax >= 1000:
        return f"{price:.2f}"
    if ax >= 1:
        return f"{price:.4f}"
    if ax >= 0.01:
        return f"{price:.6f}"
    return f"{price:.8f}"


def format_alert(symbol: str, interval: str, sig: dict, preset_name: str) -> str:
    dt_tw = datetime.fromtimestamp(sig["ts"] / 1000, TZ).strftime("%Y-%m-%d %H:%M")
    emoji = "🟢 做多" if sig["side"] == "LONG" else "🔴 做空"
    trail = "跌破" if sig["side"] == "LONG" else "站回"
    return (
        f"{emoji} | {symbol} ({interval}) [{preset_name.upper()}]\n"
        f"時間(UTC+8): {dt_tw}\n"
        f"收盤價: {fmt_px(sig['price'])} | MA200: {fmt_px(sig['ma200'])} (乖離 {sig['ext200']:.2f}%)\n"
        f"均線帶寬: {sig['spread']:.2f}% | 量比: {sig['vol_ratio']:.2f}x | ATR%: {sig['atr_pct']:.2f}%\n"
        f"建議停損: {fmt_px(sig['sl'])} | +1.5R保本位: {fmt_px(sig['be_trigger'])} | "
        f"移動停利: {trail} {sig['trail_ma']}"
    )


def load_dotenv() -> None:
    global _DOTENV_DONE
    if _DOTENV_DONE:
        return
    _DOTENV_DONE = True
    for path in (REPO / "tg_config.env", Path(__file__).resolve().parent / "tg_config.env"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    if TG_BOT_TOKEN.strip():
        os.environ.setdefault("TG_BOT_TOKEN", TG_BOT_TOKEN.strip())
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", TG_BOT_TOKEN.strip())
    if TG_CHAT_ID.strip():
        os.environ.setdefault("TG_CHAT_ID", TG_CHAT_ID.strip())
        os.environ.setdefault("TELEGRAM_CHAT_ID", TG_CHAT_ID.strip())
    if DISCORD_WEBHOOK.strip():
        os.environ.setdefault("DISCORD_WEBHOOK", DISCORD_WEBHOOK.strip())


def credentials() -> tuple[str, str, str]:
    load_dotenv()
    token = (os.environ.get("TG_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TG_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    hook = (os.environ.get("DISCORD_WEBHOOK") or "").strip()
    return token, chat_id, hook


def _post(url: str, data: bytes, headers: dict | None = None) -> None:
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=8) as resp:
        resp.read()


def deliver(msg: str, dry_run: bool = False) -> bool:
    """把文字送到已設定的通道。沒設通道視同成功（終端機已經印過）。"""
    if dry_run:
        return True
    token, chat_id, hook = credentials()
    ok = True
    if token and chat_id:
        try:
            payload = urllib.parse.urlencode({"chat_id": chat_id, "text": msg}).encode()
            _post(f"https://api.telegram.org/bot{token}/sendMessage", payload)
        except urllib.error.HTTPError as e:
            ok = False
            print(f"[Telegram 傳送失敗] HTTP {e.code}", flush=True)
        except Exception as e:
            ok = False
            print(f"[Telegram 傳送失敗] {type(e).__name__}", flush=True)
    if hook:
        try:
            body = json.dumps({"content": f"```\n{msg}\n```"}).encode()
            _post(hook, body, {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
        except urllib.error.HTTPError as e:
            ok = False
            print(f"[Discord 傳送失敗] HTTP {e.code}", flush=True)
        except Exception as e:
            ok = False
            print(f"[Discord 傳送失敗] {type(e).__name__}", flush=True)
    return ok


def send_alert(symbol: str, interval: str, sig: dict, preset_name: str, dry_run: bool = False) -> bool:
    msg = format_alert(symbol, interval, sig, preset_name)
    print("\n" + "=" * 56 + "\n" + msg + "\n" + "=" * 56, flush=True)
    return deliver(msg, dry_run=dry_run)


def load_state(path: Path) -> tuple[dict, dict]:
    if not path.exists():
        return {}, {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        bars = {str(k): int(v) for k, v in dict(raw.get("last_bar_ts") or {}).items()}
        alerts = {str(k): int(v) for k, v in dict(raw.get("last_alert_ts") or {}).items()}
    except (OSError, json.JSONDecodeError, TypeError, ValueError, AttributeError):
        print(f"[狀態檔讀取失敗，這次當成沒提醒過] {path}", flush=True)
        return {}, {}
    return bars, alerts


def save_state(path: Path, last_bar_ts: dict, last_alert_ts: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_bar_ts": {str(k): int(v) for k, v in last_bar_ts.items()},
        "last_alert_ts": {str(k): int(v) for k, v in last_alert_ts.items()},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _bar_clock(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, TZ).strftime("%Y-%m-%d %H:%M")


def run_live(symbols, interval, preset_name, enable_short, poll_sec, once=False, dry_run=False, state_path: Path = STATE_PATH) -> int:
    last_bar_ts, last_alert_ts = load_state(state_path)
    bar_ms = interval_ms(interval)
    side_txt = "多空" if enable_short else "只做多"
    print(
        f"啟動即時監控: {list(symbols)} | 週期={interval} | 檔位={preset_name} | {side_txt} | 每 {poll_sec}s 掃描一次",
        flush=True,
    )
    if dry_run:
        print("dry-run：只印在終端機，不送 Telegram / Discord", flush=True)
    warned: set[str] = set()

    while True:
        for sym in symbols:
            try:
                candles = fetch_klines(sym, interval, limit=FETCH_LIMIT)
                sig, last_bar_ts, last_alert_ts, reason = maybe_alert(
                    sym, candles, preset_name, enable_short, last_bar_ts, last_alert_ts, bar_ms
                )
                if reason == "same_bar":
                    if once and candles:
                        print(f"[{sym}] {interval} {_bar_clock(int(candles[-1]['ts']))} 這根已檢查過", flush=True)
                    continue
                if reason == "short_history":
                    if sym not in warned:
                        print(f"[{sym}] 已收盤 K 只有 {len(candles)} 根，少於 {MIN_BARS}，先跳過", flush=True)
                        warned.add(sym)
                    continue
                save_state(state_path, last_bar_ts, last_alert_ts)
                bar = _bar_clock(int(candles[-1]["ts"]))
                now = datetime.now(TZ).strftime("%H:%M:%S")
                if reason == "alert" and sig is not None:
                    send_alert(sym, interval, sig, preset_name, dry_run=dry_run)
                elif reason == "cooldown":
                    print(f"[{now}] {sym} {interval} {bar} 同方向冷卻中，略過", flush=True)
                else:
                    print(f"[{now}] {sym} {interval} {bar} 無訊號", flush=True)
            except urllib.error.HTTPError as e:
                print(f"[{sym}] HTTP 錯誤 {e.code}", flush=True)
            except Exception as e:
                print(f"[{sym}] 掃描異常: {type(e).__name__}: {e}", flush=True)
        if once:
            return 0
        time.sleep(poll_sec)


def run_csv_verify(csv_path: str, preset_name: str, symbol: str, interval: str, dry_run: bool = False) -> int:
    candles = load_csv_candles(csv_path)
    hits = scan_csv(candles, preset_name, interval=interval)
    start = max(MIN_BARS, len(candles) - 1500)
    print(
        f"離線驗證完成（最後 {max(0, len(candles) - start)} 根 {interval} K 線，檔位={preset_name}），共觸發 {len(hits)} 次：",
        flush=True,
    )
    for sig in hits:
        send_alert(symbol, interval, sig, preset_name, dry_run=dry_run)
    return 0


def test_channels() -> int:
    token, chat_id, hook = credentials()
    if not ((token and chat_id) or hook):
        print("還沒設定 Telegram（tg_config.env 或 TG_BOT_TOKEN/TG_CHAT_ID）或 DISCORD_WEBHOOK", flush=True)
        return 1
    msg = "均線微發散監看測試\n如果你看到這則，通知通道已通。"
    print(msg, flush=True)
    ok = deliver(msg, dry_run=False)
    print("通知測試", "成功" if ok else "失敗", flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="7/14/25/60/99/120 多空微發散站上/跌破 MA200 監控")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=PRESET)
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS)
    parser.add_argument("--interval", default=INTERVAL)
    parser.add_argument("--poll", type=float, default=POLL_SECONDS, help="掃描間隔秒數")
    parser.add_argument("--long-only", action="store_true", help="只通知多頭")
    parser.add_argument("--once", action="store_true", help="只檢查最新已收盤 K，然後結束")
    parser.add_argument("--dry-run", action="store_true", help="只印在終端機，不送出通知")
    parser.add_argument("--test", action="store_true", help="送一則測試通知後結束")
    parser.add_argument("--verify-csv", default="", help="用本地 CSV 離線驗證（欄位 open_time,open,high,low,close,volume）")
    parser.add_argument("--state", default=str(STATE_PATH), help="提醒狀態檔，避免重開後同一根 K 再發一次")
    args = parser.parse_args(argv)

    symbols = [s.upper() for s in args.symbols]
    if args.test:
        return test_channels()
    if args.verify_csv:
        symbol = symbols[0] if symbols else "CSV"
        return run_csv_verify(args.verify_csv, args.preset, symbol, args.interval, dry_run=args.dry_run)
    try:
        return run_live(
            symbols,
            args.interval,
            args.preset,
            ENABLE_SHORT and not args.long_only,
            args.poll,
            once=args.once,
            dry_run=args.dry_run,
            state_path=Path(args.state),
        )
    except KeyboardInterrupt:
        print("\n已停止。", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
