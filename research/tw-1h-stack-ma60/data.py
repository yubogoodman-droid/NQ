#!/usr/bin/env python3
"""下載並快取台股 1h K、加權指數與每月成交額股票池。純資料層，不含下單。"""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd

TPE = ZoneInfo("Asia/Taipei")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
UNIVERSE_DIR = CACHE / "universe"
BARS_DIR = CACHE / "bars"


def _get_json(url: str, retries: int = 5) -> dict | list:
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Accept": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.2 * (i + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def _num(value: object) -> int:
    return int(str(value).replace(",", "").replace('"', "").strip() or 0)


def _price(value: object) -> float | None:
    text = str(value).replace(",", "").replace('"', "").strip()
    if not text or text in {"--", "-"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def is_stock_code(code: str) -> bool:
    return code.isdigit() and len(code) == 4 and not code.startswith("00")


def yahoo_symbol(code: str, market: str) -> str:
    return f"{code}.TW" if market == "tse" else f"{code}.TWO"


def session_mask(index: pd.DatetimeIndex) -> pd.Series:
    minutes = index.hour * 60 + index.minute
    return (minutes >= 9 * 60) & (minutes <= 13 * 60 + 30)


def resolve_twse_date(date: str) -> str:
    cur = datetime.strptime(date, "%Y%m%d").date()
    last_err = "no date"
    for _ in range(10):
        ymd = cur.strftime("%Y%m%d")
        payload = _get_json(
            f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={ymd}&type=ALLBUT0999&response=json"
        )
        if isinstance(payload, dict) and payload.get("stat") == "OK":
            return ymd
        last_err = str(payload.get("stat") if isinstance(payload, dict) else payload)
        cur -= timedelta(days=1)
        while cur.weekday() >= 5:
            cur -= timedelta(days=1)
    raise RuntimeError(f"TWSE no session near {date}: {last_err}")


def fetch_top_turnover(date: str, limit: int) -> list[dict]:
    twse = _get_json(
        f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={date}&type=ALLBUT0999&response=json"
    )
    if not isinstance(twse, dict) or twse.get("stat") != "OK":
        raise RuntimeError(f"TWSE stat={None if not isinstance(twse, dict) else twse.get('stat')}")
    items: list[tuple[int, str, str, str, float | None]] = []
    for table in twse.get("tables") or []:
        fields = [str(x) for x in (table.get("fields") or [])]
        rows = table.get("data") or []
        if not rows or len(rows[0]) < 9:
            continue
        if not fields or "證券代號" not in fields[0]:
            continue
        for rec in rows:
            code, name = str(rec[0]).strip(), str(rec[1]).strip()
            if not is_stock_code(code):
                continue
            amt = _num(rec[4])
            if amt > 0:
                items.append((amt, code, name, "tse", _price(rec[8])))
        break

    tpex_n = 0
    ymd = f"{date[:4]}/{date[4:6]}/{date[6:]}"
    payload = _get_json(
        "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
        f"?date={ymd}&id=&response=json"
    )
    if str(payload.get("date")) != date:
        raise RuntimeError(f"tpex date={payload.get('date')} expected {date}")
    for table in payload.get("tables") or []:
        for rec in table.get("data") or []:
            if not rec or len(rec) < 10:
                continue
            code, name = str(rec[0]).strip(), str(rec[1]).strip()
            if not is_stock_code(code):
                continue
            amt = _num(rec[9])
            if amt > 0:
                items.append((amt, code, name, "otc", _price(rec[2])))
                tpex_n += 1
        break
    if tpex_n == 0:
        raise RuntimeError(f"tpex {date} empty")

    best: dict[str, tuple[int, str, str, str, float | None]] = {}
    for amt, code, name, mkt, close in items:
        prev = best.get(code)
        if prev is None or amt > prev[0]:
            best[code] = (amt, code, name, mkt, close)
    ranked = sorted(best.values(), reverse=True)
    if limit and limit > 0:
        ranked = ranked[:limit]
    return [
        {
            "rank": i,
            "code": code,
            "name": name,
            "market": mkt,
            "amount": amt,
            "close": close,
            "symbol": yahoo_symbol(code, mkt),
        }
        for i, (amt, code, name, mkt, close) in enumerate(ranked, 1)
    ]


def filter_by_max_price(rows: list[dict], max_price: float | None, limit: int) -> list[dict]:
    unlimited = limit is None or limit <= 0
    kept: list[dict] = []
    for row in rows:
        px = row.get("close")
        if max_price is not None and (px is None or float(px) >= max_price):
            continue
        kept.append(dict(row))
        if not unlimited and len(kept) >= limit:
            break
    for i, row in enumerate(kept, 1):
        row["rank"] = i
    return kept


def month_starts(start: str, end: str) -> list[str]:
    cur = datetime.strptime(start[:7] + "-01", "%Y-%m-%d").date()
    last = datetime.strptime(end[:7] + "-01", "%Y-%m-%d").date()
    out = []
    while cur <= last:
        out.append(cur.strftime("%Y%m%d"))
        if cur.month == 12:
            cur = cur.replace(year=cur.year + 1, month=1)
        else:
            cur = cur.replace(month=cur.month + 1)
    return out


def load_or_fetch_universe(asof: str, pool: int = 400, limit: int = 200, max_price: float = 1000) -> dict:
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    path = UNIVERSE_DIR / f"{asof}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ymd = resolve_twse_date(asof)
    raw = fetch_top_turnover(ymd, pool)
    kept = filter_by_max_price(raw, max_price, limit)
    payload = {
        "asof_request": asof,
        "asof": ymd,
        "pool": pool,
        "limit": limit,
        "max_price": max_price,
        "n": len(kept),
        "cutoff_amount": kept[-1]["amount"] if kept else 0,
        "rows": kept,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    time.sleep(0.35)
    return payload


def build_monthly_universes(start: str, end: str) -> list[dict]:
    out = []
    for month in month_starts(start, end):
        # 用該月開始前一個交易日的成交額排名，避免用到當月未來資訊。
        prev = (datetime.strptime(month, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
        uni = load_or_fetch_universe(prev)
        print(f"universe {uni['asof']} n={uni['n']} cutoff={uni['cutoff_amount']/1e8:.1f}億", flush=True)
        out.append(uni)
    return out


def _chart_payload_to_df(payload: dict) -> pd.DataFrame:
    result = (payload.get("chart") or {}).get("result")
    if not result:
        return pd.DataFrame()
    ts = result[0].get("timestamp") or []
    quote = result[0]["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        },
        index=pd.to_datetime(ts, unit="s", utc=True).tz_convert(TPE),
    )
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if df.empty:
        return df
    return df.loc[session_mask(df.index)].copy()


def fetch_yahoo_1h(symbol: str, range_: str = "2y") -> pd.DataFrame:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=60m&range={range_}&includePrePost=false"
    )
    return _chart_payload_to_df(_get_json(url))


def load_or_fetch_bars(symbol: str, range_: str = "2y") -> pd.DataFrame:
    BARS_DIR.mkdir(parents=True, exist_ok=True)
    path = BARS_DIR / f"{symbol.replace('^', 'IDX_')}.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["Datetime"])
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True).dt.tz_convert(TPE)
        return df.set_index("Datetime").sort_index()
    df = fetch_yahoo_1h(symbol, range_)
    if df.empty:
        return df
    out = df.reset_index().rename(columns={"index": "Datetime"})
    if "Datetime" not in out.columns:
        out = df.copy()
        out.index.name = "Datetime"
        out = out.reset_index()
    out.to_csv(path, index=False)
    return df


def download_bars(symbols: Iterable[str], workers: int = 6) -> dict[str, int]:
    symbols = list(dict.fromkeys(symbols))
    stats = {"ok": 0, "empty": 0, "error": 0}
    total = len(symbols)

    def _one(sym: str) -> tuple[str, int, str]:
        try:
            df = load_or_fetch_bars(sym)
            if df.empty or len(df) < 61:
                return sym, 0, "empty"
            return sym, len(df), ""
        except Exception as exc:  # noqa: BLE001
            return sym, 0, str(exc)[:80]

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_one, s): s for s in symbols}
        for fut in as_completed(futs):
            done += 1
            sym, n, err = fut.result()
            if err == "empty" or n == 0:
                stats["empty"] += 1
                print(f"[{done:3d}/{total}] {sym} empty {err}", flush=True)
            elif err:
                stats["error"] += 1
                print(f"[{done:3d}/{total}] {sym} err {err}", flush=True)
            else:
                stats["ok"] += 1
                if done % 20 == 0 or done == total:
                    print(f"[{done:3d}/{total}] {sym} bars={n}", flush=True)
    return stats
