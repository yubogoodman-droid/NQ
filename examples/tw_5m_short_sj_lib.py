#!/usr/bin/env python3
"""台股 5 分 K 放空（tw-5m-short-sj）回測共用函式。

只做歷史訊號與績效計算，不含任何下單、券商 API 或自動交易。
原版規則對齊 docs/tw-5m-short-sj/watch_tw_5m_fade.py。
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

TPE = ZoneInfo("Asia/Taipei")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "tw-5m-short-sj"
CACHE = DOC / "cache"
DATA = DOC / "data"

# 原版參數（watch_tw_5m_fade.py）
DEFAULT_MA_N = 60
MIN_BREAK_PCT = 0.007
MIN_PRIOR_OVER_PCT = 0.005
MAX_BREAK_PCT = 0.03
PRIOR_LOOKBACK = 12
PRIOR_MIN_BARS = 8
SESSION_OPEN_MIN = 9 * 60
SESSION_CLOSE_MIN = 13 * 60 + 30
LAST_BAR_START_MIN = SESSION_CLOSE_MIN - 5

# 成本：現股當沖先賣後買。手續費牌告未打折（保守）；證交稅當沖減半 0.15%。
COMMISSION_RATE = 0.001425
COMMISSION_DISCOUNT = 1.0  # 1.0 = 無折讓
DAYTRADE_TAX = 0.0015
SLIPPAGE_EACH_SIDE = 0.0005  # 5 bps
STOP_EXTRA_SLIPPAGE = 0.0010  # 停損追價
LIMIT_LOCK_EXTRA_SLIPPAGE = 0.0050  # 漲停附近回補困難


def sma(arr: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(arr, dtype=float).rolling(n, min_periods=n).mean().to_numpy(float)


def _finite(*vals: float) -> bool:
    return all(v is not None and not np.isnan(v) for v in vals)


def tw_tick(price: float) -> float:
    px = abs(float(price))
    if px < 10:
        return 0.01
    if px < 50:
        return 0.05
    if px < 100:
        return 0.1
    if px < 500:
        return 0.5
    if px < 1000:
        return 1.0
    return 5.0


def round_to_tick(price: float, mode: str = "down") -> float:
    tick = tw_tick(price)
    n = float(price) / tick
    if mode == "up":
        k = math.ceil(n - 1e-12)
    elif mode == "nearest":
        k = round(n)
    else:
        k = math.floor(n + 1e-12)
    return round(k * tick, 4)


def limit_up_price(prev_close: float) -> float:
    raw = float(prev_close) * 1.10
    return round_to_tick(raw, mode="down")


def _get_json(url: str, retries: int = 4) -> dict | list:
    last: Exception | None = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=40) as resp:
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


def _is_stock_code(code: str) -> bool:
    return code.isdigit() and len(code) == 4 and not code.startswith("00")


def yahoo_symbol(code: str, market: str) -> str:
    return f"{code}.TW" if market == "tse" else f"{code}.TWO"


def last_tw_session_yyyymmdd(now: datetime | None = None) -> str:
    cur = (now or datetime.now(TPE)).date()
    if cur.weekday() < 5 and (now or datetime.now(TPE)).hour < 15:
        cur -= timedelta(days=1)
    while cur.weekday() >= 5:
        cur -= timedelta(days=1)
    return cur.strftime("%Y%m%d")


def resolve_twse_date(date: str) -> str:
    cur = datetime.strptime(date, "%Y%m%d").date()
    last_err = "no date"
    for _ in range(10):
        ymd = cur.strftime("%Y%m%d")
        payload = _get_json(
            f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={ymd}&type=ALLBUT0999&response=json"
        )
        if payload.get("stat") == "OK":
            return ymd
        last_err = str(payload.get("stat"))
        cur -= timedelta(days=1)
        while cur.weekday() >= 5:
            cur -= timedelta(days=1)
    raise RuntimeError(f"TWSE no session near {date}: {last_err}")


def fetch_top_turnover(date: str, limit: int) -> list[dict]:
    twse = _get_json(
        f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={date}&type=ALLBUT0999&response=json"
    )
    if twse.get("stat") != "OK":
        raise RuntimeError(f"TWSE stat={twse.get('stat')}")
    tables = twse.get("tables") or []
    items: list[tuple[int, str, str, str, float | None]] = []
    for table in tables:
        fields = [str(x) for x in (table.get("fields") or [])]
        rows = table.get("data") or []
        if not rows or len(rows[0]) < 9:
            continue
        if not fields or "證券代號" not in fields[0]:
            continue
        for rec in rows:
            code, name = str(rec[0]).strip(), str(rec[1]).strip()
            if not _is_stock_code(code):
                continue
            amt = _num(rec[4])
            if amt > 0:
                items.append((amt, code, name, "tse", _price(rec[8])))
        break

    roc = f"{int(date[:4]) - 1911}{date[4:]}"
    tpex_n = 0
    try:
        tpex = _get_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes")
        for rec in tpex:
            if rec.get("Date") not in {roc, date}:
                continue
            code = str(rec["SecuritiesCompanyCode"]).strip()
            name = str(rec["CompanyName"]).strip()
            if not _is_stock_code(code):
                continue
            amt = _num(rec.get("TransactionAmount") or 0)
            if amt > 0:
                items.append((amt, code, name, "otc", _price(rec.get("Close"))))
                tpex_n += 1
    except Exception as exc:  # noqa: BLE001
        print(f"[tpex] skip live: {exc}")
    if tpex_n == 0:
        ymd = f"{date[:4]}/{date[4:6]}/{date[6:]}"
        payload = _get_json(
            "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
            f"?date={ymd}&id=&response=json"
        )
        if str(payload.get("date")) != date:
            raise RuntimeError(f"tpex date={payload.get('date')} want {date}")
        for table in payload.get("tables") or []:
            for rec in table.get("data") or []:
                if not rec or len(rec) < 10:
                    continue
                code, name = str(rec[0]).strip(), str(rec[1]).strip()
                if not _is_stock_code(code):
                    continue
                amt = _num(rec[9])
                if amt > 0:
                    items.append((amt, code, name, "otc", _price(rec[2])))
                    tpex_n += 1
            break
    print(f"tpex {date} rows={tpex_n}")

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


def chart_payload_to_df(payload: dict) -> pd.DataFrame:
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
    df["Volume"] = df["Volume"].fillna(0.0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def filter_regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """丟掉試撮與 13:30 以後時間戳；只留 09:00–13:25 開始的一般盤 5 分 K。"""
    if df is None or df.empty:
        return df
    idx = df.index
    tod = idx.hour * 60 + idx.minute
    aligned = (idx.minute % 5 == 0) & (idx.second == 0)
    keep = aligned & (idx.weekday < 5) & (tod >= SESSION_OPEN_MIN) & (tod <= LAST_BAR_START_MIN)
    return df.loc[keep].copy()


def fetch_yahoo_5m(symbol: str, range_: str = "60d") -> pd.DataFrame:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=5m&range={range_}&includePrePost=false"
    )
    return filter_regular_session(chart_payload_to_df(_get_json(url)))


def cache_path_for(symbol: str) -> Path:
    safe = symbol.replace("^", "IDX_").replace(".", "_")
    return CACHE / f"{safe}_5m.parquet"


def load_or_fetch_5m(symbol: str, *, refresh: bool = False, sleep_s: float = 0.15) -> pd.DataFrame:
    path = cache_path_for(symbol)
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        if df.index.tz is None:
            df.index = df.index.tz_localize(TPE)
        else:
            df.index = df.index.tz_convert(TPE)
        return df
    df = fetch_yahoo_5m(symbol, "60d")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not df.empty:
        out = df.copy()
        out.index.name = "datetime"
        out.to_parquet(path)
    time.sleep(sleep_s)
    return df


@dataclass
class FadeSignal:
    break_idx: int
    entry_idx: int
    entry_price: float
    break_high: float
    ma_line: float
    prev_close: float
    dist_pct: float
    ma5: float
    ma10: float
    ma20: float
    volume_ratio: float
    prior_over: float
    ma_n: int = DEFAULT_MA_N
    bar_close_loc: float = 0.0
    day_ret: float = 0.0
    ma_falling: bool = False


@dataclass
class FadeTrade:
    code: str
    name: str
    symbol: str
    signal: FadeSignal
    entry_time: str
    exit_time: str
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    risk_pct: float
    gross_pct: float
    net_pct: float
    cost_pct: float
    r_multiple: float
    exit_reason: str
    fill_note: str
    market_ret: float = 0.0
    market_day_ret: float = 0.0
    hour: int = 9
    minute: int = 0
    split: str = ""


def ribbon_down(ma5, ma10, ma20, i: int, *, require_falling: bool = True) -> bool:
    if i < 1 or not _finite(ma5[i], ma10[i], ma20[i], ma5[i - 1], ma10[i - 1], ma20[i - 1]):
        return False
    if not (ma5[i] < ma10[i] < ma20[i]):
        return False
    if require_falling and not (ma5[i] < ma5[i - 1] and ma10[i] < ma10[i - 1] and ma20[i] < ma20[i - 1]):
        return False
    return True


def prior_session_min_over(
    index: pd.DatetimeIndex,
    close: np.ndarray,
    ma_line: np.ndarray,
    i: int,
    *,
    lookback: int = PRIOR_LOOKBACK,
    min_bars: int = PRIOR_MIN_BARS,
) -> float | None:
    sess = index[i].date()
    j = i - 1
    while j >= 0 and index[j].date() == sess:
        j -= 1
    if j < 0:
        return None
    prev = index[j].date()
    start = j
    while start >= 0 and index[start].date() == prev:
        start -= 1
    window = list(range(start + 1, j + 1))[-lookback:]
    overs: list[float] = []
    for k in window:
        if not _finite(close[k], ma_line[k]) or float(ma_line[k]) == 0.0:
            continue
        overs.append((float(close[k]) - float(ma_line[k])) / float(ma_line[k]))
    if len(overs) < min_bars:
        return None
    return min(overs)


def detect_signals(
    df: pd.DataFrame,
    *,
    vol_lookback: int = 20,
    require_pretty: bool = True,
    min_break_pct: float = MIN_BREAK_PCT,
    min_prior_over_pct: float = MIN_PRIOR_OVER_PCT,
    prior_lookback: int = PRIOR_LOOKBACK,
    prior_min_bars: int = PRIOR_MIN_BARS,
    one_per_day: bool = True,
    ma_n: int = DEFAULT_MA_N,
    max_break_pct: float = MAX_BREAK_PCT,
) -> list[FadeSignal]:
    """原版：前一盤站上均線、當根真下穿、5/10/20 空排下彎、一天一筆。只用已收盤 K。"""
    if df is None or len(df) < ma_n + 1:
        return []
    close = df["Close"].to_numpy(float)
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    open_ = df["Open"].to_numpy(float)
    volume = df["Volume"].to_numpy(float) if "Volume" in df.columns else np.zeros(len(df))
    ma5 = sma(close, 5)
    ma10 = sma(close, 10)
    ma20 = sma(close, 20)
    man = sma(close, ma_n)
    n = len(close)
    signals: list[FadeSignal] = []
    last_day = None
    start = max(ma_n, 20)
    day_open: dict[Any, float] = {}
    for i in range(n):
        d = df.index[i].date()
        if d not in day_open:
            day_open[d] = float(open_[i])

    for i in range(start, n):
        ts = df.index[i]
        if not _finite(ma5[i], ma10[i], ma20[i], man[i], man[i - 1], close[i], close[i - 1]):
            continue
        stacked = ribbon_down(ma5, ma10, ma20, i, require_falling=require_pretty)
        crossed = float(close[i]) < float(man[i]) and float(close[i - 1]) >= float(man[i - 1])
        below_all = (
            float(close[i]) < float(ma5[i])
            and float(close[i]) < float(ma10[i])
            and float(close[i]) < float(ma20[i])
            and float(close[i]) < float(man[i])
        )
        if not (stacked and crossed and below_all):
            continue
        mline = float(man[i])
        px = float(close[i])
        dist = (mline - px) / mline if mline else 0.0
        if dist < min_break_pct:
            continue
        if max_break_pct > 0 and dist > max_break_pct:
            continue
        prior = prior_session_min_over(
            df.index, close, man, i, lookback=prior_lookback, min_bars=prior_min_bars
        )
        if min_prior_over_pct > 0 and (prior is None or prior < min_prior_over_pct):
            continue
        if one_per_day and last_day == ts.date():
            continue
        vol_avg = float(np.mean(volume[max(0, i - vol_lookback) : i]) or 0.0)
        vol_ratio = float(volume[i] / vol_avg) if vol_avg > 0 else 0.0
        rng = float(high[i] - low[i])
        close_loc = ((float(close[i]) - float(low[i])) / rng) if rng > 0 else 0.5
        o0 = day_open.get(ts.date(), float(open_[i]))
        day_ret = (px / o0 - 1.0) if o0 else 0.0
        signals.append(
            FadeSignal(
                break_idx=i,
                entry_idx=i,
                entry_price=px,
                break_high=float(high[i]),
                ma_line=mline,
                prev_close=float(close[i - 1]),
                dist_pct=dist,
                ma5=float(ma5[i]),
                ma10=float(ma10[i]),
                ma20=float(ma20[i]),
                volume_ratio=vol_ratio,
                prior_over=float(prior) if prior is not None else 0.0,
                ma_n=ma_n,
                bar_close_loc=close_loc,
                day_ret=day_ret,
                ma_falling=bool(man[i] < man[i - 1]),
            )
        )
        last_day = ts.date()
    return signals


def prev_session_close(df: pd.DataFrame, i: int) -> float | None:
    sess = df.index[i].date()
    j = i - 1
    while j >= 0 and df.index[j].date() == sess:
        j -= 1
    if j < 0:
        return None
    return float(df["Close"].iloc[j])


def apply_short_costs(
    entry_raw: float,
    exit_raw: float,
    *,
    slip_entry: float,
    slip_exit: float,
    commission_rate: float = COMMISSION_RATE,
    commission_discount: float = COMMISSION_DISCOUNT,
    tax_rate: float = DAYTRADE_TAX,
) -> tuple[float, float, float, float]:
    """回傳 (gross_pct, net_pct, cost_pct, r 分母用的進場淨價)。百分比以原始進場價為基準的報酬另在呼叫端處理。"""
    sell_px = entry_raw * (1.0 - slip_entry)
    buy_px = exit_raw * (1.0 + slip_exit)
    fee = commission_rate * commission_discount
    proceeds = sell_px * (1.0 - fee - tax_rate)
    cover = buy_px * (1.0 + fee)
    # 以「賣出成交金額」為報酬分母，較接近實際資金占用的價差報酬
    net = (proceeds - cover) / sell_px
    gross = (entry_raw - exit_raw) / entry_raw
    cost = gross - net
    return gross, net, cost, sell_px


def simulate_trade(
    df: pd.DataFrame,
    sig: FadeSignal,
    *,
    code: str,
    name: str,
    symbol: str,
    target_r: float = 2.0,
    stop_cap: float | None = None,
    realistic: bool = True,
    market: pd.DataFrame | None = None,
) -> FadeTrade | None:
    entry = float(sig.entry_price)
    stop = max(sig.break_high, sig.ma_line) * 1.003
    if stop_cap is not None and stop_cap > 0:
        stop = min(stop, entry * (1.0 + stop_cap))
    risk = stop - entry
    if risk <= 0:
        return None
    target = entry - target_r * risk
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    close = df["Close"].to_numpy(float)
    open_ = df["Open"].to_numpy(float)
    idx = df.index
    prev_c = prev_session_close(df, sig.entry_idx)
    lup = limit_up_price(prev_c) if prev_c else None

    exit_idx = sig.entry_idx
    exit_px = entry
    reason = "eod"
    fill_note = "close"
    slip_exit = SLIPPAGE_EACH_SIDE if realistic else 0.0

    for k in range(sig.entry_idx + 1, len(df)):
        same_day = idx[k].date() == idx[sig.entry_idx].date()
        if not same_day:
            # 原版當沖：不跨日。若資料缺尾盤，用前一根收盤。
            exit_idx, exit_px, reason, fill_note = k - 1, float(close[k - 1]), "eod", "eod_missing_tail"
            break
        bar_open = float(open_[k])
        bar_high = float(high[k])
        bar_low = float(low[k])
        locked = bool(lup and bar_low >= lup * 0.999 and bar_high >= lup * 0.999)

        hit_stop = bar_high >= stop or (realistic and bar_open >= stop)
        hit_target = bar_low <= target
        if hit_stop:
            if realistic and bar_open >= stop:
                exit_px = bar_open
                fill_note = "gap_through_stop"
            else:
                exit_px = stop
                fill_note = "stop"
            if realistic:
                slip_exit = SLIPPAGE_EACH_SIDE + STOP_EXTRA_SLIPPAGE
                if lup and (bar_high >= lup * 0.995 or locked or exit_px >= lup * 0.995):
                    # 漲停鎖死或貼近漲停：停損價可能買不到，改以該根最高／漲停回補
                    worse = max(exit_px, bar_high, lup if locked else exit_px)
                    exit_px = worse
                    slip_exit = SLIPPAGE_EACH_SIDE + LIMIT_LOCK_EXTRA_SLIPPAGE
                    fill_note = "limit_lock_stop"
            exit_idx, reason = k, "stop"
            break
        if hit_target:
            if realistic and bar_open <= target:
                exit_px = bar_open
                fill_note = "gap_through_target"
            else:
                exit_px = target
                fill_note = "target"
            exit_idx, reason = k, "target"
            break
        last_of_day = k == len(df) - 1 or idx[k].date() != idx[k + 1].date()
        if last_of_day:
            exit_px = float(close[k])
            fill_note = "eod"
            if realistic and lup and (exit_px >= lup * 0.995 or (bar_low >= lup * 0.999)):
                exit_px = max(exit_px, bar_high)
                slip_exit = SLIPPAGE_EACH_SIDE + LIMIT_LOCK_EXTRA_SLIPPAGE
                fill_note = "limit_lock_eod"
            exit_idx, reason = k, "eod"
            break

    slip_entry = SLIPPAGE_EACH_SIDE if realistic else 0.0
    if realistic:
        gross, net, cost, _ = apply_short_costs(entry, exit_px, slip_entry=slip_entry, slip_exit=slip_exit)
    else:
        gross = (entry - exit_px) / entry
        net, cost = gross, 0.0
    r_mult = ((entry - exit_px) / risk) if risk else 0.0

    mkt_ret = 0.0
    mkt_day = 0.0
    if market is not None and not market.empty:
        ts = idx[sig.entry_idx]
        mkt_ret, mkt_day = market_features(market, ts)

    et = idx[sig.entry_idx]
    xt = idx[exit_idx]
    return FadeTrade(
        code=code,
        name=name,
        symbol=symbol,
        signal=sig,
        entry_time=et.isoformat(),
        exit_time=xt.isoformat(),
        entry_idx=sig.entry_idx,
        exit_idx=exit_idx,
        entry_price=entry,
        exit_price=float(exit_px),
        stop_price=float(stop),
        target_price=float(target),
        risk_pct=float(risk / entry),
        gross_pct=float(gross),
        net_pct=float(net),
        cost_pct=float(cost),
        r_multiple=float(r_mult),
        exit_reason=reason,
        fill_note=fill_note,
        market_ret=float(mkt_ret),
        market_day_ret=float(mkt_day),
        hour=int(et.hour),
        minute=int(et.minute),
    )


def market_features(market: pd.DataFrame, ts: pd.Timestamp) -> tuple[float, float]:
    """回傳 (訊號當下相對開盤報酬, 當日截至該根收盤報酬)。只用已收盤 K。"""
    if market.empty:
        return 0.0, 0.0
    day = ts.date()
    day_df = market[market.index.date == day]
    if day_df.empty:
        return 0.0, 0.0
    upto = day_df[day_df.index <= ts]
    if upto.empty:
        return 0.0, 0.0
    o0 = float(day_df["Open"].iloc[0])
    px = float(upto["Close"].iloc[-1])
    ret = (px / o0 - 1.0) if o0 else 0.0
    return ret, ret


def trade_to_row(t: FadeTrade) -> dict[str, Any]:
    sig = t.signal
    return {
        "code": t.code,
        "name": t.name,
        "symbol": t.symbol,
        "entry_time": t.entry_time,
        "exit_time": t.exit_time,
        "entry_price": t.entry_price,
        "exit_price": t.exit_price,
        "stop_price": t.stop_price,
        "target_price": t.target_price,
        "risk_pct": t.risk_pct,
        "gross_pct": t.gross_pct,
        "net_pct": t.net_pct,
        "cost_pct": t.cost_pct,
        "r_multiple": t.r_multiple,
        "exit_reason": t.exit_reason,
        "fill_note": t.fill_note,
        "dist_pct": sig.dist_pct,
        "prior_over": sig.prior_over,
        "volume_ratio": sig.volume_ratio,
        "bar_close_loc": sig.bar_close_loc,
        "day_ret": sig.day_ret,
        "ma_falling": sig.ma_falling,
        "market_ret": t.market_ret,
        "market_day_ret": t.market_day_ret,
        "hour": t.hour,
        "minute": t.minute,
        "split": t.split,
        "ma_n": sig.ma_n,
    }


def max_drawdown(equity: Sequence[float]) -> float:
    if not equity:
        return 0.0
    peak = equity[0]
    mdd = 0.0
    for x in equity:
        peak = max(peak, x)
        mdd = min(mdd, x - peak)
    return float(mdd)


def summarize(trades: Sequence[FadeTrade] | pd.DataFrame, *, col: str = "net_pct") -> dict[str, Any]:
    if isinstance(trades, pd.DataFrame):
        df = trades.copy()
        pnls = df[col].astype(float).tolist() if not df.empty else []
        gross = df["gross_pct"].astype(float).tolist() if not df.empty else []
        codes = df["code"].astype(str).tolist() if not df.empty else []
        days = [str(x)[:10] for x in df["entry_time"].tolist()] if not df.empty else []
        reasons = df["exit_reason"].astype(str).tolist() if not df.empty else []
        rs = df["r_multiple"].astype(float).tolist() if not df.empty else []
    else:
        pnls = [getattr(t, col) for t in trades]
        gross = [t.gross_pct for t in trades]
        codes = [t.code for t in trades]
        days = [t.entry_time[:10] for t in trades]
        reasons = [t.exit_reason for t in trades]
        rs = [t.r_multiple for t in trades]
    n = len(pnls)
    if n == 0:
        return {
            "count": 0,
            "wins": 0,
            "win_rate": 0.0,
            "avg": 0.0,
            "median": 0.0,
            "total": 0.0,
            "gross_total": 0.0,
            "gross_avg": 0.0,
            "profit_factor": 0.0,
            "payoff": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "mdd": 0.0,
            "worst": 0.0,
            "best": 0.0,
            "avg_r": 0.0,
            "n_symbols": 0,
            "n_days": 0,
            "stop_n": 0,
            "target_n": 0,
            "eod_n": 0,
            "top_day_share": 0.0,
            "top_symbol_share": 0.0,
            "top5_day_share": 0.0,
            "top5_symbol_share": 0.0,
        }
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_sum = float(sum(wins))
    loss_sum = float(sum(losses))
    pf = (win_sum / abs(loss_sum)) if loss_sum < 0 else (float("inf") if win_sum > 0 else 0.0)
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    payoff = (avg_win / abs(avg_loss)) if avg_loss < 0 else (float("inf") if avg_win > 0 else 0.0)
    equity = list(np.cumsum(pnls))
    by_day: dict[str, float] = {}
    by_sym: dict[str, float] = {}
    for d, c, p in zip(days, codes, pnls):
        by_day[d] = by_day.get(d, 0.0) + p
        by_sym[c] = by_sym.get(c, 0.0) + p
    total = float(sum(pnls))
    day_sorted = sorted(by_day.values(), key=lambda x: abs(x), reverse=True)
    # 集中度：以「絕對貢獻」看是否集中；另報最大獲利日占總報酬
    pos_total = total if abs(total) > 1e-12 else 1.0
    top_day = max(by_day.values()) if by_day else 0.0
    top_sym = max(by_sym.values()) if by_sym else 0.0
    top5_day = sum(sorted(by_day.values(), reverse=True)[:5])
    top5_sym = sum(sorted(by_sym.values(), reverse=True)[:5])
    return {
        "count": n,
        "wins": len(wins),
        "win_rate": 100.0 * len(wins) / n,
        "avg": float(np.mean(pnls)),
        "median": float(np.median(pnls)),
        "total": total,
        "gross_total": float(sum(gross)),
        "gross_avg": float(np.mean(gross)),
        "profit_factor": float(pf) if math.isfinite(pf) else 999.0,
        "payoff": float(payoff) if math.isfinite(payoff) else 999.0,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "mdd": max_drawdown([0.0] + equity),
        "worst": float(min(pnls)),
        "best": float(max(pnls)),
        "avg_r": float(np.mean(rs)),
        "n_symbols": len(set(codes)),
        "n_days": len(set(days)),
        "stop_n": reasons.count("stop"),
        "target_n": reasons.count("target"),
        "eod_n": reasons.count("eod"),
        "top_day_share": float(top_day / pos_total) if total != 0 else 0.0,
        "top_symbol_share": float(top_sym / pos_total) if total != 0 else 0.0,
        "top5_day_share": float(top5_day / pos_total) if total != 0 else 0.0,
        "top5_symbol_share": float(top5_sym / pos_total) if total != 0 else 0.0,
        "day_pnl": {k: float(v) for k, v in sorted(by_day.items())},
        "symbol_pnl": {k: float(v) for k, v in sorted(by_sym.items(), key=lambda kv: kv[1])},
    }


def equal_weight_daily(trades: Sequence[FadeTrade] | pd.DataFrame, *, col: str = "net_pct") -> dict[str, Any]:
    """每日把當日全部訊號等權，視為當日一筆組合報酬。"""
    if isinstance(trades, pd.DataFrame):
        if trades.empty:
            return {"days": 0, "total": 0.0, "avg": 0.0, "mdd": 0.0, "win_days": 0.0, "worst": 0.0, "best": 0.0, "series": {}}
        day = trades.groupby(trades["entry_time"].str[:10])[col].mean()
    else:
        if not trades:
            return {"days": 0, "total": 0.0, "avg": 0.0, "mdd": 0.0, "win_days": 0.0, "worst": 0.0, "best": 0.0, "series": {}}
        rows = pd.DataFrame({"day": [t.entry_time[:10] for t in trades], "pnl": [getattr(t, col) for t in trades]})
        day = rows.groupby("day")["pnl"].mean()
    eq = day.cumsum()
    peak = eq.cummax()
    mdd = float((eq - peak).min()) if len(eq) else 0.0
    return {
        "days": int(len(day)),
        "total": float(day.sum()),
        "avg": float(day.mean()) if len(day) else 0.0,
        "mdd": mdd,
        "win_days": float((day > 0).mean() * 100) if len(day) else 0.0,
        "worst": float(day.min()) if len(day) else 0.0,
        "best": float(day.max()) if len(day) else 0.0,
        "series": {str(k): float(v) for k, v in day.items()},
    }


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f}%"


def assign_split(entry_time: str, train_end: str, test_start: str) -> str:
    day = entry_time[:10]
    if day <= train_end:
        return "train"
    if day >= test_start:
        return "test"
    return "gap"
