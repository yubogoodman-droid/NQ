"""下載並快取台股 5 分 K、成交額股票池。只讀公開資料，不含下單。"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

PKG = Path(__file__).resolve().parent
CACHE = PKG / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
TZ = "Asia/Taipei"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
STATS = {"req": 0, "429": 0, "err": 0}
_lock = threading.Lock()
_next_slot = [0.0]


def pace(min_gap: float) -> None:
    with _lock:
        now = time.monotonic()
        t = max(now, _next_slot[0])
        _next_slot[0] = t + min_gap
    if t > now:
        time.sleep(t - now)


def _get(url: str, params: dict | None = None, timeout: int = 30, retries: int = 5, gap: float = 0.12):
    last = None
    for a in range(retries):
        pace(gap)
        try:
            with _lock:
                STATS["req"] += 1
            r = requests.get(url, params=params, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=timeout)
            if r.status_code == 429:
                with _lock:
                    STATS["429"] += 1
                time.sleep(8 * (a + 1))
                continue
            r.raise_for_status()
            return r
        except Exception as exc:  # noqa: BLE001
            last = exc
            with _lock:
                STATS["err"] += 1
            time.sleep(1.5 * (a + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def _get_json(url: str, params: dict | None = None, timeout: int = 40, retries: int = 5, gap: float = 0.25):
    r = _get(url, params=params, timeout=timeout, retries=retries, gap=gap)
    return r.json()


def is_common_stock(code: str) -> bool:
    return code.isdigit() and len(code) == 4 and not code.startswith("00")


def yahoo_symbol(code: str, market: str) -> str:
    return f"{code}.TW" if market == "tse" else f"{code}.TWO"


def load_stock_info() -> pd.DataFrame:
    path = CACHE / "finmind_taiwan_stock_info.json"
    if path.exists():
        rows = json.loads(path.read_text())
    else:
        payload = _get_json(
            "https://api.finmindtrade.com/api/v4/data",
            params={"dataset": "TaiwanStockInfo"},
            gap=0.4,
        )
        rows = payload.get("data") or []
        path.write_text(json.dumps(rows, ensure_ascii=False))
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("FinMind TaiwanStockInfo empty")
    df = df.sort_values("date").drop_duplicates("stock_id", keep="last")
    return df


def financial_codes(info: pd.DataFrame | None = None) -> set[str]:
    info = load_stock_info() if info is None else info
    mask = info["industry_category"].astype(str).str.contains("金融", na=False)
    return set(info.loc[mask, "stock_id"].astype(str))


def fetch_yahoo_5m(symbol: str, gap: float = 0.12) -> pd.DataFrame | None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    try:
        r = _get(url, params=dict(interval="5m", range="60d", includePrePost="false"), gap=gap, timeout=30)
        payload = r.json()
        result = (payload.get("chart") or {}).get("result") or []
        if not result:
            return None
        res = result[0]
        ts = res.get("timestamp") or []
        quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
        if not ts:
            return None
        df = pd.DataFrame(
            {k: quote.get(k) for k in ("open", "high", "low", "close", "volume")},
            index=pd.to_datetime(ts, unit="s", utc=True).tz_convert(TZ),
        )
        df = df.dropna(subset=["close"])
        minutes = df.index.hour * 60 + df.index.minute
        # 正規盤 09:00–13:30；Yahoo 起始時間標籤。試搓 08:30–09:00 不會進來。
        df = df[(minutes >= 540) & (minutes <= 810)]
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df
    except Exception:
        return None


def cache_bar_path(symbol: str) -> Path:
    return CACHE / "bars" / f"{symbol.replace('.', '_')}.pkl"


def load_or_fetch_bars(symbol: str, gap: float = 0.12, refresh: bool = False) -> pd.DataFrame | None:
    path = cache_bar_path(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not refresh and path.stat().st_size > 200:
        try:
            df = pd.read_pickle(path)
            if df is not None and len(df):
                return df
        except Exception:
            pass
    df = fetch_yahoo_5m(symbol, gap=gap)
    if df is not None and len(df):
        df.to_pickle(path)
    return df


def _num(value: object) -> int:
    text = str(value).replace(",", "").replace('"', "").strip()
    if not text or text in {"--", "-", "None"}:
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


def fetch_twse_day(ymd: str) -> list[dict]:
    path = CACHE / "rank" / f"twse_{ymd}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        payload = json.loads(path.read_text())
    else:
        payload = _get_json(
            "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX",
            params={"date": ymd, "type": "ALLBUT0999", "response": "json"},
            gap=0.35,
        )
        path.write_text(json.dumps(payload, ensure_ascii=False))
    if str(payload.get("stat", "")).upper() != "OK":
        return []
    items = []
    for table in payload.get("tables") or []:
        fields = [str(x) for x in (table.get("fields") or [])]
        rows = table.get("data") or []
        if not rows or not fields or "證券代號" not in fields[0]:
            continue
        for rec in rows:
            code, name = str(rec[0]).strip(), str(rec[1]).strip()
            if not is_common_stock(code):
                continue
            amt = _num(rec[4])
            if amt > 0:
                items.append(
                    dict(code=code, name=name, market="tse", turnover=amt, close=_price(rec[8]), rank_date=ymd)
                )
        break
    return items


def fetch_tpex_day(ymd: str) -> list[dict]:
    path = CACHE / "rank" / f"tpex_{ymd}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        payload = json.loads(path.read_text())
    else:
        dashed = f"{ymd[:4]}/{ymd[4:6]}/{ymd[6:]}"
        payload = _get_json(
            "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes",
            params={"date": dashed, "id": "", "response": "json"},
            gap=0.35,
        )
        path.write_text(json.dumps(payload, ensure_ascii=False))
    if str(payload.get("date")) != ymd:
        return []
    items = []
    for table in payload.get("tables") or []:
        for rec in table.get("data") or []:
            if not rec or len(rec) < 10:
                continue
            code, name = str(rec[0]).strip(), str(rec[1]).strip()
            if not is_common_stock(code):
                continue
            amt = _num(rec[9])
            if amt > 0:
                items.append(
                    dict(code=code, name=name, market="otc", turnover=amt, close=_price(rec[2]), rank_date=ymd)
                )
        break
    return items


def previous_session(day: date, sessions: list[date]) -> date | None:
    prev = [d for d in sessions if d < day]
    return prev[-1] if prev else None


def ranking_for_session(session: date, fin: set[str]) -> tuple[list[dict], str]:
    ymd = session.strftime("%Y%m%d")
    items = fetch_twse_day(ymd) + fetch_tpex_day(ymd)
    best: dict[str, dict] = {}
    for row in items:
        if row["code"] in fin:
            continue
        prev = best.get(row["code"])
        if prev is None or row["turnover"] > prev["turnover"]:
            best[row["code"]] = row
    ranked = sorted(best.values(), key=lambda r: r["turnover"], reverse=True)
    for i, row in enumerate(ranked, 1):
        row["rank"] = i
        row["symbol"] = yahoo_symbol(row["code"], row["market"])
    label = f"{session.isoformat()} TWSE+TPEx 4碼普通股、排除 ETF/金融，依成交額排序 n={len(ranked)}"
    return ranked, label


def universe_from_ranking(ranked: list[dict], top: int = 500, min_turnover: float = 1e8) -> list[dict]:
    out = []
    for row in ranked:
        if row["rank"] <= top or row["turnover"] >= min_turnover:
            out.append(row)
    return out


def yahoo_session_days(symbol: str = "2330.TW") -> list[date]:
    df = load_or_fetch_bars(symbol)
    if df is None or df.empty:
        raise RuntimeError("cannot fetch 2330.TW 5m to build calendar")
    days = []
    for day, g in df.groupby(df.index.date):
        if g["close"].notna().sum() >= 20:
            days.append(day)
    return days


def fetch_universe_and_bars(
    top: int = 500,
    min_turnover: float = 1e8,
    workers: int = 6,
    gap: float = 0.12,
) -> dict:
    t0 = time.time()
    info = load_stock_info()
    fin = financial_codes(info)
    sessions = yahoo_session_days()
    print(f"sessions {len(sessions)} {sessions[0]} .. {sessions[-1]} financials={len(fin)}", flush=True)

    # 每個交易日用「前一個有成交的交易日」排名，避免用到當日成交額。
    rank_dates = []
    first_prev = sessions[0] - timedelta(days=1)
    while first_prev.weekday() >= 5:
        first_prev -= timedelta(days=1)
    # 若該日休市，往前找到最近有上市成交額的交易日。
    for _ in range(10):
        probe, _ = ranking_for_session(first_prev, fin)
        if probe:
            break
        first_prev -= timedelta(days=1)
        while first_prev.weekday() >= 5:
            first_prev -= timedelta(days=1)
    rank_dates.append(first_prev)
    rank_dates.extend(sessions[:-1])
    rank_dates = sorted(set(rank_dates))

    rankings = {}
    for d in rank_dates:
        ranked, label = ranking_for_session(d, fin)
        rankings[d] = (ranked, label)
        print(f"  rank {d}: {len(ranked)} {label}", flush=True)

    universes = {}
    for d in sessions:
        prev = previous_session(d, sessions)
        if prev is None:
            # 第一天沒有 Yahoo 內的前一日，改抓日曆上一個平日；若失敗則跳過該日訊號。
            prev = first_prev
        ranked, label = rankings.get(prev, ([], f"missing rank {prev}"))
        uni = universe_from_ranking(ranked, top=top, min_turnover=min_turnover)
        universes[d] = {"rank_date": str(prev), "label": label, "stocks": uni, "n": len(uni)}
        print(f"  universe {d} from {prev}: {len(uni)}", flush=True)

    symbols = sorted({s["symbol"] for u in universes.values() for s in u["stocks"]})
    symbols.append("^TWII")
    print(f"unique symbols {len(symbols)}", flush=True)

    data: dict[str, pd.DataFrame] = {}
    fail = []

    def job(sym: str):
        return sym, load_or_fetch_bars(sym, gap=gap)

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(job, s) for s in symbols]
        done = 0
        for fut in as_completed(futs):
            sym, df = fut.result()
            done += 1
            if df is None or len(df) < 50:
                fail.append(sym)
            else:
                data[sym] = df
            if done % 50 == 0 or done == len(symbols):
                print(
                    f"  bars {done}/{len(symbols)} ok={len(data)} fail={len(fail)} 429={STATS['429']}",
                    flush=True,
                )

    meta = {
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "source": "Yahoo Finance chart API interval=5m range=60d",
        "sessions": [d.isoformat() for d in sessions],
        "n_sessions": len(sessions),
        "first_session": sessions[0].isoformat(),
        "last_session": sessions[-1].isoformat(),
        "unique_symbols": len(symbols),
        "usable_symbols": len(data),
        "failed_symbols": fail,
        "financials_excluded": len(fin),
        "stats": dict(STATS),
        "elapsed_s": round(time.time() - t0, 1),
        "universes": {
            d.isoformat(): {
                "rank_date": universes[d]["rank_date"],
                "label": universes[d]["label"],
                "n": universes[d]["n"],
                "codes": [s["code"] for s in universes[d]["stocks"]],
            }
            for d in sessions
        },
    }
    (CACHE / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    uni_rows = []
    for d in sessions:
        for s in universes[d]["stocks"]:
            uni_rows.append({"date": d.isoformat(), **{k: s[k] for k in ("rank", "code", "name", "market", "symbol", "turnover", "close")}})
    pd.DataFrame(uni_rows).to_csv(CACHE / "universe_daily.csv", index=False)
    print(json.dumps({k: meta[k] for k in meta if k != "universes"}, ensure_ascii=False), flush=True)
    return {"meta": meta, "universes": universes, "data": data, "info": info}


def load_cached() -> dict:
    meta_path = CACHE / "meta.json"
    uni_path = CACHE / "universe_daily.csv"
    if not meta_path.exists() or not uni_path.exists():
        raise FileNotFoundError("cache missing; run data.py first")
    meta = json.loads(meta_path.read_text())
    uni_df = pd.read_csv(uni_path, dtype={"code": str})
    universes: dict = {}
    for day, g in uni_df.groupby("date"):
        stocks = g.sort_values("rank").to_dict("records")
        info = meta["universes"][day]
        universes[day] = {"rank_date": info["rank_date"], "label": info["label"], "stocks": stocks, "n": len(stocks)}
    data = {}
    symbols = sorted({s["symbol"] for u in universes.values() for s in u["stocks"]}) + ["^TWII"]
    missing = []
    for sym in symbols:
        path = cache_bar_path(sym)
        if not path.exists():
            missing.append(sym)
            continue
        df = pd.read_pickle(path)
        if df is not None and len(df):
            data[sym] = df
        else:
            missing.append(sym)
    return {"meta": meta, "universes": universes, "data": data, "missing": missing}


if __name__ == "__main__":
    fetch_universe_and_bars()
