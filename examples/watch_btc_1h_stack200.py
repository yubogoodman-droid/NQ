#!/usr/bin/env python3
"""BTC 現貨 1 小時：多頭排列站上 MA200 的那根收盤，跳 Telegram。

條件與 btc_1h_stack200.entry_bar 相同：
  前一根收盤 ≤ MA200，當根收盤 > MA200，
  同時 MA7 > MA14 > MA25，收盤 > MA7。
只通知這根。下一根還在均線上不重發，也不跟出場。

憑證放專案根 tg_config.env（已 gitignore），或環境變數
TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID。

    python3 examples/watch_btc_1h_stack200.py --test
    python3 examples/watch_btc_1h_stack200.py --once
    python3 examples/watch_btc_1h_stack200.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from btc_1h_stack200 import alert_indexes, four_h_blurb, prepare  # noqa: E402

TPE = ZoneInfo("Asia/Taipei")
REPO = Path(__file__).resolve().parents[1]
CONFIG_ENV = REPO / "tg_config.env"
SEEN_PATH = REPO / "output" / "btc_1h_stack200_seen.json"
SPOT = "https://api.binance.com/api/v3/klines"
SYMBOL = "BTCUSDT"


def load_dotenv(path: Path = CONFIG_ENV) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def tg_send(text: str) -> bool:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        print("[tg] 還沒填 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID（看 tg_config.env）")
        print(text)
        return False
    body = json.dumps(
        {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
    ).encode()
    req = Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=30) as resp:
        return 200 <= resp.status < 300


def load_seen() -> set[str]:
    if not SEEN_PATH.exists():
        return set()
    try:
        data = json.loads(SEEN_PATH.read_text(encoding="utf-8"))
        return set(data if isinstance(data, list) else [])
    except Exception:
        return set()


def save_seen(keys: set[str]) -> None:
    SEEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEEN_PATH.write_text(json.dumps(sorted(keys), ensure_ascii=False, indent=2), encoding="utf-8")


def bar_key(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M")


def format_alert(ts: datetime, close: float, ma7: float, ma14: float, ma25: float, ma200: float) -> str:
    return (
        "BTC 1h 多頭排列站上 MA200\n"
        f"時間 {ts:%m-%d %H:%M} 台北\n"
        f"收盤 {close:,.2f}\n"
        f"MA7 {ma7:,.2f}\n"
        f"MA14 {ma14:,.2f}\n"
        f"MA25 {ma25:,.2f}\n"
        f"MA200 {ma200:,.2f}"
    )


def fetch_closed_1h(symbol: str = SYMBOL, limit: int = 260) -> pd.DataFrame:
    """現貨 1h。最後一根若還沒收完就丟掉，避免半根跳通知。"""
    url = f"{SPOT}?symbol={symbol}&interval=1h&limit={limit}"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=20) as resp:
        raw = json.loads(resp.read().decode())
    now = datetime.now(TPE)
    rows = []
    for k in raw:
        ot = datetime.fromtimestamp(int(k[0]) / 1000, TPE)
        if ot + timedelta(hours=1) > now:
            continue
        rows.append((ot, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])))
    if len(rows) < 210:
        raise RuntimeError(f"{symbol} 已收 1h 只有 {len(rows)} 根，不夠算 MA200")
    frame = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    return frame.drop_duplicates("time").sort_values("time").set_index("time")


def pending_alerts(
    df: pd.DataFrame,
    seen: set[str],
    *,
    lookback_bars: int,
) -> list[str]:
    """回傳要發的訊息。只看最近 lookback_bars 根裡、還沒發過的站上那根。"""
    close, ma7, ma14, ma25, ma200 = prepare(df)
    hits = alert_indexes(close, ma7, ma14, ma25, ma200)
    start = max(0, len(df) - lookback_bars)
    texts = []
    for i in hits:
        if i < start:
            continue
        ts = df.index[i].to_pydatetime()
        key = bar_key(ts)
        if key in seen:
            continue
        seen.add(key)
        texts.append(
            format_alert(ts, float(close[i]), float(ma7[i]), float(ma14[i]), float(ma25[i]), float(ma200[i]))
            + "\n"
            + four_h_blurb(df, i)
        )
    return texts


def seed_history(df: pd.DataFrame, seen: set[str]) -> int:
    """第一次只把已經走完的站上記下來，不補推。"""
    close, ma7, ma14, ma25, ma200 = prepare(df)
    n = 0
    for i in alert_indexes(close, ma7, ma14, ma25, ma200):
        key = bar_key(df.index[i].to_pydatetime())
        if key not in seen:
            seen.add(key)
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BTC 1h 多頭排列站上 MA200 → Telegram")
    parser.add_argument("--test", action="store_true", help="只測 Telegram")
    parser.add_argument("--once", action="store_true", help="掃一輪就停")
    parser.add_argument("--lookback-bars", type=int, default=6)
    parser.add_argument("--poll", type=int, default=60)
    args = parser.parse_args(argv)
    load_dotenv()

    if args.test:
        ok = tg_send(f"BTC 1h 多頭排列站上 MA200 測試 {datetime.now(TPE):%Y-%m-%d %H:%M} 台北")
        print("Telegram 測試", "成功" if ok else "失敗")
        return 0 if ok else 1

    first = not SEEN_PATH.exists()
    seen = load_seen()
    print(f"看 {SYMBOL} 1h 收盤。站上那根才通知。Ctrl+C 停。", flush=True)
    while True:
        try:
            df = fetch_closed_1h()
            if first:
                n = seed_history(df, seen)
                save_seen(seen)
                print(f"第一次只記現況 {n} 根，不補推歷史。", flush=True)
                tg_send(f"BTC 1h 多頭排列站上 MA200 監控已開 {datetime.now(TPE):%m-%d %H:%M} 台北")
                first = False
            else:
                texts = pending_alerts(df, seen, lookback_bars=args.lookback_bars)
                if texts:
                    save_seen(seen)
                for text in texts:
                    print(text, flush=True)
                    tg_send(text)
        except KeyboardInterrupt:
            print("stopped")
            return 0
        except Exception as exc:
            print(f"[error] {exc}", file=sys.stderr)
        if args.once:
            return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
