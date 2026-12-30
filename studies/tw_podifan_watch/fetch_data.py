#!/usr/bin/env python3
"""下載台股破底翻回測所需資料。可重跑、會快取，不編造行情。

資料來源：
  - 交易日曆、個股日線：FinMind TaiwanStockTradingDate / TaiwanStockPrice
  - 每月股票池：證交所 MI_INDEX + 櫃買中心 dailyQuotes 的官方成交金額
  - 60 分 K、加權指數：Yahoo Finance（^TWII、XXXX.TW / XXXX.TWO）

股票池規則（避免未來函數）：
  訊號發生日若落在月份 M，使用 M 月前一個月最後交易日的上市+上櫃
  四位普通股成交金額合計排名前 200。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "tw_podifan_watch"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
FINMIND = "https://api.finmindtrade.com/api/v4/data"


def _get_json(url: str, retries: int = 5, timeout: int = 50):
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.2 * (i + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def _num(value: object) -> int:
    text = str(value).replace(",", "").replace('"', "").strip()
    if not text or text in {"--", "-"}:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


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


def ensure_dirs() -> None:
    for p in (
        DATA,
        DATA / "universe",
        DATA / "daily",
        DATA / "hourly",
        DATA / "index",
    ):
        p.mkdir(parents=True, exist_ok=True)


def fetch_trading_dates(start: str, end: str) -> list[str]:
    cache = DATA / "trading_dates.json"
    if cache.exists():
        dates = json.loads(cache.read_text())
    else:
        payload = _get_json(f"{FINMIND}?dataset=TaiwanStockTradingDate")
        if payload.get("status") != 200:
            raise RuntimeError(f"FinMind trading dates: {payload.get('msg')}")
        dates = [row["date"] for row in payload.get("data") or []]
        cache.write_text(json.dumps(dates, ensure_ascii=False))
    return [d for d in dates if start <= d <= end]


def month_end_dates(dates: list[str]) -> list[str]:
    by_month: dict[str, str] = {}
    for d in dates:
        by_month[d[:7]] = d
    return [by_month[k] for k in sorted(by_month)]


def fetch_top_turnover(date_ymd: str, limit: int = 200) -> list[dict]:
    """date_ymd: YYYY-MM-DD or YYYYMMDD."""
    ymd = date_ymd.replace("-", "")
    cache = DATA / "universe" / f"{ymd}.json"
    if cache.exists():
        return json.loads(cache.read_text())

    twse = _get_json(
        f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={ymd}&type=ALLBUT0999&response=json"
    )
    if twse.get("stat") != "OK":
        raise RuntimeError(f"TWSE {ymd} stat={twse.get('stat')}")
    items: list[tuple[int, str, str, str, float | None]] = []
    for table in twse.get("tables") or []:
        fields = [str(x) for x in (table.get("fields") or [])]
        rows = table.get("data") or []
        if not rows or not fields or "證券代號" not in fields[0]:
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
    ymd_slash = f"{ymd[:4]}/{ymd[4:6]}/{ymd[6:]}"
    payload = _get_json(
        "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
        f"?date={ymd_slash}&id=&response=json"
    )
    if str(payload.get("date")) != ymd:
        raise RuntimeError(f"TPEx date mismatch {ymd}: {payload.get('date')}")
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
        raise RuntimeError(f"TPEx {ymd} returned 0 ordinary stocks")

    best: dict[str, tuple[int, str, str, str, float | None]] = {}
    for amt, code, name, mkt, close in items:
        prev = best.get(code)
        if prev is None or amt > prev[0]:
            best[code] = (amt, code, name, mkt, close)
    ranked = sorted(best.values(), reverse=True)[:limit]
    rows = [
        {
            "rank": i,
            "code": code,
            "name": name,
            "market": mkt,
            "amount": amt,
            "close": close,
            "symbol": yahoo_symbol(code, mkt),
            "asof": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}",
        }
        for i, (amt, code, name, mkt, close) in enumerate(ranked, 1)
    ]
    cache.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"[universe] {ymd} n={len(rows)} cutoff={rows[-1]['amount']:,} tpex={tpex_n}", flush=True)
    return rows


def fetch_finmind_daily(code: str, start: str, end: str) -> pd.DataFrame:
    cache = DATA / "daily" / f"{code}.csv"
    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["date"])
        return df
    url = f"{FINMIND}?dataset=TaiwanStockPrice&data_id={code}&start_date={start}&end_date={end}"
    payload = _get_json(url, timeout=60)
    if payload.get("status") != 200:
        raise RuntimeError(f"FinMind {code}: {payload.get('msg')}")
    rows = payload.get("data") or []
    if not rows:
        df = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])
        df.to_csv(cache, index=False)
        return df
    df = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["date"]),
            "open": pd.to_numeric(df["open"], errors="coerce"),
            "high": pd.to_numeric(df["max"], errors="coerce"),
            "low": pd.to_numeric(df["min"], errors="coerce"),
            "close": pd.to_numeric(df["close"], errors="coerce"),
            "volume": pd.to_numeric(df["Trading_Volume"], errors="coerce"),
            "amount": pd.to_numeric(df["Trading_money"], errors="coerce"),
        }
    ).dropna(subset=["open", "high", "low", "close"])
    out = out[(out["open"] > 0) & (out["close"] > 0)].sort_values("date")
    out.to_csv(cache, index=False)
    return out


def _yahoo_chart_60m(symbol: str) -> pd.DataFrame:
    """yfinance 對少數新股會誤判 730 天界線；改走 chart API 近 729 天。"""
    from datetime import datetime, timedelta, timezone

    end = int(datetime.now(timezone.utc).timestamp())
    start = int((datetime.now(timezone.utc) - timedelta(days=729)).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=60m&period1={start}&period2={end}&includePrePost=false"
    )
    try:
        payload = _get_json(url, retries=3, timeout=40)
    except Exception:
        return pd.DataFrame()
    result = (payload.get("chart") or {}).get("result")
    if not result:
        return pd.DataFrame()
    ts = result[0].get("timestamp") or []
    quote = result[0]["indicators"]["quote"][0]
    if not ts:
        return pd.DataFrame()
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Taipei")
    df = pd.DataFrame(
        {
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        },
        index=idx,
    )
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def _yahoo_history(symbol: str, interval: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    # Yahoo 60 分 K 只能抓最近 730 天；用 start 早於該界線會直接回空。
    if interval in {"60m", "1h"}:
        df = ticker.history(period="730d", interval="60m", auto_adjust=False, actions=False)
        if df is None or df.empty:
            df = _yahoo_chart_60m(symbol)
    else:
        end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        df = ticker.history(start=start, end=end_excl, interval=interval, auto_adjust=False, actions=False)
    if df is None or df.empty:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
    df = df.rename(columns=str.lower)
    idx = df.index
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Taipei")
    else:
        idx = pd.DatetimeIndex(idx).tz_localize("Asia/Taipei")
    out = pd.DataFrame(
        {
            "datetime": idx.tz_localize(None),
            "open": pd.to_numeric(df["open"], errors="coerce"),
            "high": pd.to_numeric(df["high"], errors="coerce"),
            "low": pd.to_numeric(df["low"], errors="coerce"),
            "close": pd.to_numeric(df["close"], errors="coerce"),
            "volume": pd.to_numeric(df["volume"], errors="coerce"),
        }
    ).dropna(subset=["open", "high", "low", "close"])
    return out[(out["open"] > 0) & (out["close"] > 0)].reset_index(drop=True)


def fetch_hourly(symbol: str, start: str, end: str) -> pd.DataFrame:
    cache = DATA / "hourly" / f"{symbol.replace('.', '_')}.csv"
    if cache.exists():
        cached = pd.read_csv(cache, parse_dates=["datetime"])
        if len(cached):
            return cached
    last_err = None
    for i in range(4):
        try:
            df = _yahoo_history(symbol, "60m", start, end)
            if df.empty:
                alt = symbol.replace(".TWO", ".TW") if symbol.endswith(".TWO") else symbol.replace(".TW", ".TWO")
                df = _yahoo_history(alt, "60m", start, end)
            df.to_csv(cache, index=False)
            return df
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"Yahoo 60m {symbol}: {last_err}")


def fetch_index(start_daily: str, start_hourly: str, end: str) -> None:
    daily_path = DATA / "index" / "TWII_daily.csv"
    hourly_path = DATA / "index" / "TWII_60m.csv"
    if not daily_path.exists():
        df = _yahoo_history("^TWII", "1d", start_daily, end)
        df.to_csv(daily_path, index=False)
        print(f"[index] daily n={len(df)}", flush=True)
    if (not hourly_path.exists()) or hourly_path.stat().st_size < 50:
        df = _yahoo_history("^TWII", "60m", start_hourly, end)
        df.to_csv(hourly_path, index=False)
        print(f"[index] 60m n={len(df)}", flush=True)
        if df.empty:
            raise RuntimeError("Yahoo ^TWII 60m download returned empty")


def build_universe(dates: list[str], limit: int = 200) -> dict[str, list[dict]]:
    ends = month_end_dates(dates)
    out = {}
    for d in ends:
        ymd = d.replace("-", "")
        try:
            out[d] = fetch_top_turnover(ymd, limit=limit)
        except Exception as exc:  # noqa: BLE001
            print(f"[universe] FAIL {d}: {exc}", file=sys.stderr, flush=True)
            time.sleep(2)
            out[d] = fetch_top_turnover(ymd, limit=limit)
        time.sleep(0.35)
    (DATA / "universe_index.json").write_text(
        json.dumps({k: [r["code"] for r in v] for k, v in out.items()}, ensure_ascii=False, indent=2)
    )
    return out


def union_members(universe: dict[str, list[dict]]) -> list[dict]:
    best: dict[str, dict] = {}
    for rows in universe.values():
        for row in rows:
            best[row["code"]] = row
    return [best[k] for k in sorted(best)]


def download_daily(members: list[dict], start: str, end: str, workers: int = 4) -> dict:
    ok, empty, fail = [], [], []

    def job(row: dict):
        code = row["code"]
        df = fetch_finmind_daily(code, start, end)
        return code, len(df)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, row): row["code"] for row in members}
        for i, fut in enumerate(as_completed(futs), 1):
            code = futs[fut]
            try:
                code, n = fut.result()
                (ok if n else empty).append(code)
            except Exception as exc:  # noqa: BLE001
                fail.append({"code": code, "error": str(exc)})
                print(f"[daily] FAIL {code}: {exc}", file=sys.stderr, flush=True)
            if i % 25 == 0 or i == len(futs):
                print(f"[daily] {i}/{len(futs)} ok={len(ok)} empty={len(empty)} fail={len(fail)}", flush=True)
    return {"ok": ok, "empty": empty, "fail": fail}


def download_hourly(members: list[dict], start: str, end: str, workers: int = 6) -> dict:
    ok, empty, fail = [], [], []

    def job(row: dict):
        df = fetch_hourly(row["symbol"], start, end)
        return row["code"], row["symbol"], len(df)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, row): row for row in members}
        for i, fut in enumerate(as_completed(futs), 1):
            row = futs[fut]
            try:
                code, symbol, n = fut.result()
                (ok if n else empty).append(code)
            except Exception as exc:  # noqa: BLE001
                fail.append({"code": row["code"], "symbol": row["symbol"], "error": str(exc)})
                print(f"[hourly] FAIL {row['symbol']}: {exc}", file=sys.stderr, flush=True)
            if i % 25 == 0 or i == len(futs):
                print(f"[hourly] {i}/{len(futs)} ok={len(ok)} empty={len(empty)} fail={len(fail)}", flush=True)
    return {"ok": ok, "empty": empty, "fail": fail}


def main() -> None:
    p = argparse.ArgumentParser(description="下載台股破底翻回測資料")
    p.add_argument("--end", default="2026-12-18")
    p.add_argument("--daily-start", default="2018-01-01")
    p.add_argument("--hourly-start", default="2023-12-01")
    p.add_argument("--universe-start", default="2018-01-01")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--skip-hourly", action="store_true")
    p.add_argument("--skip-daily", action="store_true")
    args = p.parse_args()

    ensure_dirs()
    dates = fetch_trading_dates(args.universe_start, args.end)
    print(f"[calendar] {dates[0]} .. {dates[-1]} n={len(dates)}", flush=True)
    universe = build_universe(dates, limit=args.limit)
    members = union_members(universe)
    print(f"[universe] months={len(universe)} unique={len(members)}", flush=True)
    fetch_index(args.daily_start, args.hourly_start, args.end)

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "end": args.end,
        "daily_start": args.daily_start,
        "hourly_start": args.hourly_start,
        "universe_start": args.universe_start,
        "limit": args.limit,
        "trading_days": len(dates),
        "universe_months": len(universe),
        "unique_codes": [m["code"] for m in members],
        "unique_n": len(members),
        "sources": {
            "daily": "FinMind TaiwanStockPrice",
            "hourly": "Yahoo Finance 60m",
            "universe": "TWSE MI_INDEX + TPEx dailyQuotes month-end turnover",
            "index": "Yahoo Finance ^TWII",
        },
    }

    if not args.skip_daily:
        meta["daily"] = download_daily(members, args.daily_start, args.end)
    if not args.skip_hourly:
        # 60 分 K 只需涵蓋 60 分樣本期間曾進前 200 的股票
        hourly_months = {k: v for k, v in universe.items() if k >= "2023-11-01"}
        hourly_members = union_members(hourly_months)
        meta["hourly_unique_n"] = len(hourly_members)
        meta["hourly"] = download_hourly(hourly_members, args.hourly_start, args.end)

    (DATA / "download_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print("[done] wrote", DATA / "download_meta.json", flush=True)


if __name__ == "__main__":
    main()
