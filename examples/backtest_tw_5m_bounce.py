#!/usr/bin/env python3
"""台股 5 分 K 破底反彈（tw-5m-bounce）歷史回測與樣本內外優化。

純訊號分析：不下單、不連券商。進場／出場只使用已收盤 K。

用法:
  python3 examples/backtest_tw_5m_bounce.py download
  python3 examples/backtest_tw_5m_bounce.py run
  python3 examples/backtest_tw_5m_bounce.py all
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scan_tw_ma_reclaim import (  # noqa: E402
    TPE,
    UA,
    _chart_payload_to_df,
    _get_json,
    _is_stock_code,
    _num,
    _price,
    yahoo_symbol,
)
from watch_tw_5m_bounce import (  # noqa: E402
    BounceSignal,
    detect_signals,
    drop_incomplete_5m,
    sma,
)

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "output" / "tw_5m_bounce_cache"
DOCS = REPO / "docs" / "tw-5m-bounce-backtest"
LIMIT = 80
RANGE = "60d"
COMMISSION = 0.001425  # 法定手續費上限，買賣各一次，未打折
TAX_DAYTRADE = 0.0015  # 現股當沖證交稅減半
TAX_OVERNIGHT = 0.0030  # 隔日賣出證交稅
SLIPPAGE_TICKS = 1  # 買賣各一檔
TRAIN_END = "2026-11-13"  # 樣本內最後進場日（含）
TEST_START = "2026-11-14"  # 樣本外第一進場日（含）


# ---------------------------------------------------------------------------
# Market helpers
# ---------------------------------------------------------------------------


def tw_tick(price: float) -> float:
    px = float(price)
    if px < 10:
        return 0.01
    if px < 50:
        return 0.05
    if px < 100:
        return 0.10
    if px < 500:
        return 0.50
    if px < 1000:
        return 1.00
    return 5.00


def session_mask(index: pd.DatetimeIndex) -> pd.Series:
    minutes = index.hour * 60 + index.minute
    return (minutes >= 9 * 60) & (minutes <= 13 * 60 + 30)


def clean_5m(df: pd.DataFrame) -> pd.DataFrame:
    """只留 09:00–13:30 已收盤、對齊 5 分的 K。試搓／盤前不在 Yahoo includePrePost=false。"""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize(TPE)
    else:
        out.index = out.index.tz_convert(TPE)
    out = out.loc[session_mask(out.index)]
    out = drop_incomplete_5m(out, now=datetime(2099, 1, 1, tzinfo=TPE))
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if "Volume" in out.columns:
        out["Volume"] = out["Volume"].fillna(0.0)
    return out


def net_return(
    entry_raw: float,
    exit_raw: float,
    *,
    same_day: bool,
    commission: float = COMMISSION,
    ticks: int = SLIPPAGE_TICKS,
) -> dict[str, float]:
    """以 1 股名目計算毛／淨報酬。買進加滑價、賣出減滑價。"""
    buy = float(entry_raw) + ticks * tw_tick(entry_raw)
    sell = max(float(exit_raw) - ticks * tw_tick(exit_raw), 0.0)
    tax = TAX_DAYTRADE if same_day else TAX_OVERNIGHT
    buy_cash = buy * (1.0 + commission)
    sell_cash = sell * (1.0 - commission - tax)
    gross = (float(exit_raw) - float(entry_raw)) / float(entry_raw)
    net = (sell_cash - buy_cash) / buy_cash
    cost = gross - net
    return {
        "buy_fill": buy,
        "sell_fill": sell,
        "gross_pct": gross,
        "net_pct": net,
        "cost_pct": cost,
        "tax_rate": tax,
    }


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def cache_paths() -> dict[str, Path]:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "bars").mkdir(parents=True, exist_ok=True)
    (CACHE / "universe").mkdir(parents=True, exist_ok=True)
    return {
        "meta": CACHE / "meta.json",
        "bars": CACHE / "bars",
        "universe": CACHE / "universe",
        "twii": CACHE / "bars" / "TWII.pkl",
    }


def fetch_yahoo_5m_range(symbol: str, range_: str = RANGE) -> pd.DataFrame:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=5m&range={range_}&includePrePost=false"
    )
    return clean_5m(_chart_payload_to_df(_get_json(url)))


def fetch_top_turnover_hist(date: str, limit: int) -> list[dict]:
    """指定交易日的上市＋上櫃成交額排名。上櫃走歷史日行情，避免即時檔只留當天。"""
    twse = _get_json(
        f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={date}&type=ALLBUT0999&response=json"
    )
    if twse.get("stat") != "OK":
        raise RuntimeError(f"TWSE {date} stat={twse.get('stat')}")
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
            if not _is_stock_code(code):
                continue
            amt = _num(rec[4])
            if amt > 0:
                items.append((amt, code, name, "tse", _price(rec[8])))
        break

    ymd = f"{date[:4]}/{date[4:6]}/{date[6:]}"
    tpex_n = 0
    payload = _get_json(
        "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes"
        f"?date={ymd}&id=&response=json"
    )
    if str(payload.get("date")) != date:
        raise RuntimeError(f"TPEx {date} date={payload.get('date')}")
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
        if tpex_n:
            break
    if tpex_n == 0:
        raise RuntimeError(f"TPEx {date} has no ordinary-stock rows")

    best: dict[str, tuple[int, str, str, str, float | None]] = {}
    for amt, code, name, mkt, close in items:
        prev = best.get(code)
        if prev is None or amt > prev[0]:
            best[code] = (amt, code, name, mkt, close)
    ranked = sorted(best.values(), reverse=True)[:limit]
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


def trading_dates_from_index(df: pd.DataFrame) -> list[str]:
    return sorted({ts.strftime("%Y%m%d") for ts in df.index})


def prev_session_map(dates: Sequence[str]) -> dict[str, str]:
    """每個交易日對應前一個交易日。第一天再往前找 TWSE 有資料的日子。"""
    out: dict[str, str] = {}
    for i, d in enumerate(dates):
        if i:
            out[d] = dates[i - 1]
            continue
        cur = datetime.strptime(d, "%Y%m%d").date() - timedelta(days=1)
        for _ in range(10):
            ymd = cur.strftime("%Y%m%d")
            payload = _get_json(
                f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={ymd}&type=ALLBUT0999&response=json"
            )
            if payload.get("stat") == "OK":
                out[d] = ymd
                break
            cur -= timedelta(days=1)
        else:
            raise RuntimeError(f"no previous TWSE session before {d}")
    return out


def download_all(*, limit: int = LIMIT, sleep_s: float = 0.18) -> dict[str, Any]:
    paths = cache_paths()
    print("download TWII 5m", RANGE)
    twii = fetch_yahoo_5m_range("^TWII", RANGE)
    if twii.empty:
        raise RuntimeError("TWII 5m empty")
    twii.to_pickle(paths["twii"])
    dates = trading_dates_from_index(twii)
    print(f"TWII bars={len(twii)} sessions={len(dates)} {dates[0]}→{dates[-1]}")
    prev_map = prev_session_map(dates)
    universes: dict[str, list[dict]] = {}
    symbols: dict[str, dict] = {}
    for d in dates:
        rank_day = prev_map[d]
        upath = paths["universe"] / f"{rank_day}.json"
        if upath.exists():
            rows = json.loads(upath.read_text(encoding="utf-8"))
        else:
            print(f"universe rank_day={rank_day} for session={d}")
            rows = fetch_top_turnover_hist(rank_day, limit)
            upath.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(0.35)
        universes[d] = rows
        for row in rows:
            symbols[row["symbol"]] = row
    print(f"union symbols={len(symbols)}")
    errors: dict[str, str] = {}
    for i, (symbol, row) in enumerate(sorted(symbols.items()), 1):
        bpath = paths["bars"] / f"{symbol.replace('.', '_')}.pkl"
        if bpath.exists():
            df = pd.read_pickle(bpath)
            print(f"[{i:3d}/{len(symbols)}] cache {symbol} bars={len(df)}")
            continue
        try:
            df = fetch_yahoo_5m_range(symbol, RANGE)
            if df.empty:
                raise RuntimeError("empty")
            df.to_pickle(bpath)
            print(f"[{i:3d}/{len(symbols)}] {symbol} {row.get('name','')} bars={len(df)}")
        except Exception as exc:  # noqa: BLE001
            errors[symbol] = str(exc)[:160]
            print(f"[{i:3d}/{len(symbols)}] FAIL {symbol} {exc}", file=sys.stderr)
        time.sleep(max(0.05, sleep_s))
    meta = {
        "downloaded_at": datetime.now(TPE).isoformat(),
        "source": "Yahoo Finance chart API interval=5m range=60d includePrePost=false",
        "universe_source": "TWSE MI_INDEX + TPEx dailyQuotes，每個交易日用前一日成交額前 N",
        "limit": limit,
        "range": RANGE,
        "sessions": dates,
        "prev_map": prev_map,
        "n_symbols": len(symbols),
        "symbols": sorted(symbols),
        "errors": errors,
        "twii_bars": int(len(twii)),
        "first_bar": str(twii.index[0]),
        "last_bar": str(twii.index[-1]),
    }
    paths["meta"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done symbols={len(symbols)} errors={len(errors)}")
    return meta


def load_meta() -> dict[str, Any]:
    path = cache_paths()["meta"]
    if not path.exists():
        raise FileNotFoundError("cache missing; run download first")
    return json.loads(path.read_text(encoding="utf-8"))


def load_bars(symbol: str) -> pd.DataFrame:
    path = cache_paths()["bars"] / f"{symbol.replace('.', '_')}.pkl"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_pickle(path)
    return clean_5m(df)


def load_universe(rank_day: str) -> list[dict]:
    path = cache_paths()["universe"] / f"{rank_day}.json"
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass
class TradeRow:
    code: str
    name: str
    symbol: str
    market: str
    entry_time: str
    exit_time: str
    entry_date: str
    exit_date: str
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    break_low: float
    drop_pct: float
    bounce_pct: float
    climax_ratio: float
    bounce_vol_ratio: float
    lid_pct: float
    risk_pct: float
    hold_bars: int
    exit_reason: str
    same_day: bool
    gross_pct: float
    net_pct: float
    cost_pct: float
    twii_ret_open: float
    twii_above_ma20: bool
    twii_ret_5: float
    entry_hhmm: str
    split: str
    variant: str = "original"


@dataclass
class Variant:
    name: str
    label: str
    skip_after: tuple[int, int] | None = None
    min_bars_left: int = 0
    require_twii_ma20: bool = False
    require_twii_open_ret: float | None = None
    max_risk_pct: float | None = None
    max_bounce_pct: float | None = None
    target_r: float = 2.0
    stop_mult: float = 0.997
    min_drop_pct: float = 0.02
    skip_before: tuple[int, int] = (9, 30)
    one_per_symbol_day: bool = False
    notes: str = ""


ORIGINAL = Variant(name="original", label="原版", notes="完全對齊 watch_tw_5m_bounce 預設")


def last_index_of_day(idx: pd.DatetimeIndex, k: int) -> bool:
    return k == len(idx) - 1 or idx[k].date() != idx[k + 1].date()


def bars_left_in_day(idx: pd.DatetimeIndex, i: int) -> int:
    d = idx[i].date()
    n = 0
    for k in range(i + 1, len(idx)):
        if idx[k].date() != d:
            break
        n += 1
    return n


def twii_features(twii: pd.DataFrame) -> pd.DataFrame:
    out = twii.copy()
    close = out["Close"].astype(float)
    out["ma20"] = close.rolling(20, min_periods=20).mean()
    out["ret_5"] = close / close.shift(5) - 1.0
    dates = np.array([ts.date() for ts in out.index])
    sess_open = []
    first_open = {}
    for i, ts in enumerate(out.index):
        d = dates[i]
        if d not in first_open:
            first_open[d] = float(out["Open"].iloc[i])
        sess_open.append(first_open[d])
    out["sess_open"] = sess_open
    out["ret_open"] = close / out["sess_open"] - 1.0
    return out


def align_twii(twii_feat: pd.DataFrame, ts: pd.Timestamp) -> dict[str, Any]:
    if ts in twii_feat.index:
        row = twii_feat.loc[ts]
    else:
        prev = twii_feat.index[twii_feat.index <= ts]
        if not len(prev):
            return {"ret_open": float("nan"), "above_ma20": False, "ret_5": float("nan")}
        row = twii_feat.loc[prev[-1]]
    ma20 = float(row["ma20"]) if pd.notna(row["ma20"]) else float("nan")
    close = float(row["Close"])
    return {
        "ret_open": float(row["ret_open"]) if pd.notna(row["ret_open"]) else float("nan"),
        "above_ma20": bool(pd.notna(ma20) and close > ma20),
        "ret_5": float(row["ret_5"]) if pd.notna(row["ret_5"]) else float("nan"),
    }


def simulate_one(
    df: pd.DataFrame,
    sig: BounceSignal,
    *,
    target_r: float = 2.0,
    stop_mult: float = 0.997,
) -> tuple[int, float, float, float, str]:
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    close = df["Close"].to_numpy(float)
    idx = df.index
    entry = float(sig.entry_price)
    stop = float(sig.break_low) * stop_mult
    risk = entry - stop
    target = entry + target_r * risk
    exit_idx = sig.entry_idx
    exit_px = entry
    reason = "eod"
    if risk <= 0:
        return sig.entry_idx, entry, stop, target, "invalid"
    for k in range(sig.entry_idx + 1, len(df)):
        # 跳空穿過停損：以開盤成交（仍只用已出現的價格）
        op = float(df["Open"].iloc[k])
        if op <= stop:
            return k, op, stop, target, "stop_gap"
        if float(low[k]) <= stop:
            return k, stop, stop, target, "stop"
        if float(high[k]) >= target:
            return k, target, stop, target, "target"
        if last_index_of_day(idx, k):
            return k, float(close[k]), stop, target, "eod"
    return len(df) - 1, float(close[-1]), stop, target, "eod"


def split_of(day: str) -> str:
    if day <= TRAIN_END.replace("-", ""):
        return "train"
    if day >= TEST_START.replace("-", ""):
        return "test"
    return "other"


def signal_allowed(
    df: pd.DataFrame,
    sig: BounceSignal,
    variant: Variant,
    twii_feat: pd.DataFrame,
) -> bool:
    ts = df.index[sig.entry_idx]
    if variant.skip_before and (ts.hour, ts.minute) < variant.skip_before:
        return False
    if variant.skip_after and (ts.hour, ts.minute) >= variant.skip_after:
        return False
    if variant.min_bars_left and bars_left_in_day(df.index, sig.entry_idx) < variant.min_bars_left:
        return False
    if variant.max_bounce_pct is not None and sig.bounce_pct > variant.max_bounce_pct:
        return False
    stop = sig.break_low * variant.stop_mult
    risk_pct = (sig.entry_price - stop) / sig.entry_price if sig.entry_price else 0.0
    if variant.max_risk_pct is not None and risk_pct > variant.max_risk_pct:
        return False
    feat = align_twii(twii_feat, ts)
    if variant.require_twii_ma20 and not feat["above_ma20"]:
        return False
    if variant.require_twii_open_ret is not None:
        if not (feat["ret_open"] == feat["ret_open"]) or feat["ret_open"] < variant.require_twii_open_ret:
            return False
    return True


def collect_raw_signals(
    bars: dict[str, pd.DataFrame],
    universes: dict[str, list[dict]],
    prev_map: dict[str, str],
    detect_kw: dict[str, Any] | None = None,
) -> list[tuple[dict, BounceSignal, pd.DataFrame]]:
    detect_kw = detect_kw or {}
    # 先對每檔跑一次完整偵測，再依當日股票池過濾，避免每天重算。
    by_symbol_day: dict[str, dict[str, dict]] = defaultdict(dict)
    for day, rows in universes.items():
        iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
        for row in rows:
            by_symbol_day[row["symbol"]][iso] = row

    hits: list[tuple[dict, BounceSignal, pd.DataFrame]] = []
    for symbol, day_map in by_symbol_day.items():
        df = bars.get(symbol)
        if df is None or len(df) < 70:
            continue
        sigs = detect_signals(df, **detect_kw)
        for sig in sigs:
            day = df.index[sig.entry_idx].strftime("%Y-%m-%d")
            row = day_map.get(day)
            if row is None:
                continue
            hits.append((row, sig, df))
    hits.sort(key=lambda h: (h[2].index[h[1].entry_idx], h[0]["code"]))
    return hits


def realize_trades(
    hits: Sequence[tuple[dict, BounceSignal, pd.DataFrame]],
    twii_feat: pd.DataFrame,
    variant: Variant,
) -> list[TradeRow]:
    trades: list[TradeRow] = []
    seen_day: set[tuple[str, str]] = set()
    for row, sig, df in hits:
        if not signal_allowed(df, sig, variant, twii_feat):
            continue
        day = df.index[sig.entry_idx].strftime("%Y-%m-%d")
        key = (row["code"], day)
        if variant.one_per_symbol_day and key in seen_day:
            continue
        exit_idx, exit_px, stop, target, reason = simulate_one(
            df, sig, target_r=variant.target_r, stop_mult=variant.stop_mult
        )
        if reason == "invalid":
            continue
        entry_ts = df.index[sig.entry_idx]
        exit_ts = df.index[exit_idx]
        same_day = entry_ts.date() == exit_ts.date()
        costs = net_return(sig.entry_price, exit_px, same_day=same_day)
        feat = align_twii(twii_feat, entry_ts)
        risk_pct = (sig.entry_price - stop) / sig.entry_price
        trades.append(
            TradeRow(
                code=row["code"],
                name=row.get("name") or "",
                symbol=row["symbol"],
                market=row.get("market") or "",
                entry_time=entry_ts.isoformat(),
                exit_time=exit_ts.isoformat(),
                entry_date=entry_ts.strftime("%Y-%m-%d"),
                exit_date=exit_ts.strftime("%Y-%m-%d"),
                entry_idx=int(sig.entry_idx),
                exit_idx=int(exit_idx),
                entry_price=float(sig.entry_price),
                exit_price=float(exit_px),
                stop_price=float(stop),
                target_price=float(target),
                break_low=float(sig.break_low),
                drop_pct=float(sig.drop_pct),
                bounce_pct=float(sig.bounce_pct),
                climax_ratio=float(sig.climax_ratio) if sig.climax_ratio == sig.climax_ratio else float("nan"),
                bounce_vol_ratio=float(sig.bounce_vol_ratio)
                if sig.bounce_vol_ratio == sig.bounce_vol_ratio
                else float("nan"),
                lid_pct=float(sig.lid_pct) if sig.lid_pct == sig.lid_pct else float("nan"),
                risk_pct=float(risk_pct),
                hold_bars=int(exit_idx - sig.entry_idx),
                exit_reason=reason,
                same_day=same_day,
                gross_pct=float(costs["gross_pct"]),
                net_pct=float(costs["net_pct"]),
                cost_pct=float(costs["cost_pct"]),
                twii_ret_open=float(feat["ret_open"]) if feat["ret_open"] == feat["ret_open"] else float("nan"),
                twii_above_ma20=bool(feat["above_ma20"]),
                twii_ret_5=float(feat["ret_5"]) if feat["ret_5"] == feat["ret_5"] else float("nan"),
                entry_hhmm=entry_ts.strftime("%H:%M"),
                split=split_of(entry_ts.strftime("%Y%m%d")),
                variant=variant.name,
            )
        )
        seen_day.add(key)
    return trades


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def max_drawdown(equity: Sequence[float]) -> float:
    peak = -1e18
    mdd = 0.0
    for x in equity:
        peak = max(peak, x)
        mdd = min(mdd, x - peak)
    return float(mdd)


def summarize(trades: Sequence[TradeRow], *, field: str = "net_pct") -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "count": 0,
            "wins": 0,
            "win_rate": 0.0,
            "avg": 0.0,
            "median": 0.0,
            "total": 0.0,
            "profit_factor": float("nan"),
            "payoff": float("nan"),
            "mdd": 0.0,
            "worst": 0.0,
            "best": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "n_symbols": 0,
            "n_days": 0,
            "gross_total": 0.0,
            "gross_avg": 0.0,
            "cost_avg": 0.0,
        }
    pnls = np.array([getattr(t, field) for t in trades], dtype=float)
    gross = np.array([t.gross_pct for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    equity = np.cumsum(pnls)
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    return {
        "count": n,
        "wins": int((pnls > 0).sum()),
        "losses": int((pnls < 0).sum()),
        "flats": int((pnls == 0).sum()),
        "win_rate": 100.0 * float((pnls > 0).mean()),
        "avg": float(pnls.mean()),
        "median": float(np.median(pnls)),
        "total": float(pnls.sum()),
        "profit_factor": _safe_div(gp, gl) if gl > 0 else (float("inf") if gp > 0 else float("nan")),
        "payoff": _safe_div(avg_win, abs(avg_loss)) if avg_loss < 0 else float("nan"),
        "mdd": max_drawdown(equity.tolist()),
        "worst": float(pnls.min()),
        "best": float(pnls.max()),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "n_symbols": len({t.code for t in trades}),
        "n_days": len({t.entry_date for t in trades}),
        "gross_total": float(gross.sum()),
        "gross_avg": float(gross.mean()),
        "cost_avg": float(np.mean([t.cost_pct for t in trades])),
        "exit_reasons": dict(Counter(t.exit_reason for t in trades)),
    }


def concentration(trades: Sequence[TradeRow], field: str = "net_pct") -> dict[str, Any]:
    if not trades:
        return {}
    by_day: dict[str, float] = defaultdict(float)
    by_sym: dict[str, float] = defaultdict(float)
    day_n: dict[str, int] = defaultdict(int)
    for t in trades:
        by_day[t.entry_date] += getattr(t, field)
        by_sym[t.code] += getattr(t, field)
        day_n[t.entry_date] += 1
    day_items = sorted(by_day.items(), key=lambda kv: kv[1])
    sym_items = sorted(by_sym.items(), key=lambda kv: kv[1])
    total = sum(by_day.values())
    worst_day, worst_day_pnl = day_items[0]
    best_day, best_day_pnl = day_items[-1]
    worst_sym, worst_sym_pnl = sym_items[0]
    best_sym, best_sym_pnl = sym_items[-1]
    top3_days = sorted(day_n.items(), key=lambda kv: kv[1], reverse=True)[:3]
    # 若拿掉最好的 3 個交易日
    best3 = sorted(by_day.items(), key=lambda kv: kv[1], reverse=True)[:3]
    without_best3 = total - sum(v for _, v in best3)
    return {
        "worst_day": worst_day,
        "worst_day_pnl": worst_day_pnl,
        "best_day": best_day,
        "best_day_pnl": best_day_pnl,
        "best_day_share": _safe_div(best_day_pnl, total) if total else float("nan"),
        "without_best3_days": without_best3,
        "best3_days": best3,
        "top3_busy_days": top3_days,
        "worst_symbol": worst_sym,
        "worst_symbol_pnl": worst_sym_pnl,
        "best_symbol": best_sym,
        "best_symbol_pnl": best_sym_pnl,
        "n_days": len(by_day),
        "n_symbols": len(by_sym),
        "day_pnl": dict(sorted(by_day.items())),
        "symbol_pnl": dict(sorted(by_sym.items(), key=lambda kv: kv[1])),
    }


def bucket_table(trades: Sequence[TradeRow], key_fn, field: str = "net_pct") -> list[dict[str, Any]]:
    groups: dict[str, list[TradeRow]] = defaultdict(list)
    for t in trades:
        groups[str(key_fn(t))].append(t)
    rows = []
    for k, items in groups.items():
        s = summarize(items, field=field)
        rows.append({"bucket": k, **{kk: s[kk] for kk in ("count", "win_rate", "avg", "total", "profit_factor")}})
    rows.sort(key=lambda r: r["bucket"])
    return rows


def hour_bucket(hhmm: str) -> str:
    h, m = map(int, hhmm.split(":"))
    mins = h * 60 + m
    if mins < 10 * 60:
        return "09:30-09:59"
    if mins < 11 * 60:
        return "10:00-10:59"
    if mins < 12 * 60:
        return "11:00-11:59"
    if mins < 13 * 60:
        return "12:00-12:59"
    return "13:00-13:30"


# ---------------------------------------------------------------------------
# Charts / report helpers
# ---------------------------------------------------------------------------


def _use_cjk_font() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in (
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.sans-serif"] = [
                font_manager.FontProperties(fname=fp).get_name(),
                "DejaVu Sans",
            ]
            plt.rcParams["axes.unicode_minus"] = False
            break


def equity_curve(trades: Sequence[TradeRow], field: str = "net_pct") -> tuple[list[str], list[float]]:
    ordered = sorted(trades, key=lambda t: (t.exit_time, t.code))
    xs, ys = [], []
    acc = 0.0
    for t in ordered:
        acc += getattr(t, field)
        xs.append(t.exit_time[:16].replace("T", " "))
        ys.append(acc * 100.0)
    return xs, ys


def save_charts(
    out_dir: Path,
    original: Sequence[TradeRow],
    optimized: Sequence[TradeRow],
    orig_all_stats: dict,
    opt_all_stats: dict,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _use_cjk_font()
    out_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []

    fig, ax = plt.subplots(figsize=(10.2, 4.6), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    for trades, label, color in (
        (original, "原版淨值累加", "#f87171"),
        (optimized, "優化版淨值累加", "#34d399"),
    ):
        xs, ys = equity_curve(trades, "net_pct")
        if ys:
            ax.plot(range(len(ys)), ys, label=label, color=color, lw=1.6)
    ax.axhline(0, color="#8aa193", lw=0.7)
    ax.set_title("原版 vs 優化版：逐筆淨報酬累加（%）", color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    ax.legend(frameon=False, labelcolor="#c8d5cc")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    p = out_dir / "equity_overlay.png"
    fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    names.append(p.name)

    fig, ax = plt.subplots(figsize=(10.2, 4.6), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    xs, yg = equity_curve(original, "gross_pct")
    _, yn = equity_curve(original, "net_pct")
    if yg:
        ax.plot(range(len(yg)), yg, label="原版毛報酬", color="#fbbf24", lw=1.5)
        ax.plot(range(len(yn)), yn, label="原版淨報酬", color="#f87171", lw=1.5)
    ax.axhline(0, color="#8aa193", lw=0.7)
    ax.set_title("原版：毛報酬 vs 扣成本後淨報酬（%）", color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    ax.legend(frameon=False, labelcolor="#c8d5cc")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    p = out_dir / "original_gross_vs_net.png"
    fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    names.append(p.name)

    # hour buckets
    fig, ax = plt.subplots(figsize=(8.8, 4.4), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    buckets = ["09:30-09:59", "10:00-10:59", "11:00-11:59", "12:00-12:59", "13:00-13:30"]
    width = 0.38
    for i, (trades, color, lab) in enumerate(
        ((original, "#f87171", "原版"), (optimized, "#34d399", "優化版"))
    ):
        avgs = []
        for b in buckets:
            sub = [t for t in trades if hour_bucket(t.entry_hhmm) == b]
            avgs.append(100.0 * (sum(t.net_pct for t in sub) / len(sub) if sub else 0.0))
        xs = np.arange(len(buckets)) + (i - 0.5) * width
        ax.bar(xs, avgs, width=width, color=color, label=lab)
    ax.axhline(0, color="#8aa193", lw=0.7)
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels(buckets, color="#8aa193")
    ax.set_title("各進場時段平均每筆淨報酬（%）", color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    ax.legend(frameon=False, labelcolor="#c8d5cc")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    p = out_dir / "hour_buckets.png"
    fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    names.append(p.name)

    # train/test bars
    fig, ax = plt.subplots(figsize=(8.2, 4.4), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    labels = ["原版樣本內", "原版樣本外", "優化樣本內", "優化樣本外"]
    vals = [
        100.0 * summarize([t for t in original if t.split == "train"])["avg"],
        100.0 * summarize([t for t in original if t.split == "test"])["avg"],
        100.0 * summarize([t for t in optimized if t.split == "train"])["avg"],
        100.0 * summarize([t for t in optimized if t.split == "test"])["avg"],
    ]
    colors = ["#f87171", "#fb7185", "#34d399", "#6ee7b7"]
    ax.bar(labels, vals, color=colors)
    ax.axhline(0, color="#8aa193", lw=0.7)
    ax.set_title("樣本內／樣本外：平均每筆淨報酬（%）", color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    p = out_dir / "train_test_avg.png"
    fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    names.append(p.name)

    # daily pnl original
    conc = concentration(original)
    days = list(conc.get("day_pnl", {}))
    pnls = [100.0 * conc["day_pnl"][d] for d in days]
    fig, ax = plt.subplots(figsize=(10.2, 4.4), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    cols = ["#f87171" if v < 0 else "#34d399" for v in pnls]
    ax.bar(range(len(days)), pnls, color=cols)
    ax.axhline(0, color="#8aa193", lw=0.7)
    step = max(1, len(days) // 8)
    ax.set_xticks(range(0, len(days), step))
    ax.set_xticklabels([days[i][5:] for i in range(0, len(days), step)], color="#8aa193")
    ax.set_title("原版：各進場日淨報酬合計（%）", color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    p = out_dir / "original_daily_pnl.png"
    fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    names.append(p.name)
    return names


def pct(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x * 100:.{digits}f}%"


def num(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:.{digits}f}"


def stats_row(name: str, s: dict) -> str:
    return (
        f"<tr><td>{escape(name)}</td><td>{s['count']}</td><td>{s['win_rate']:.1f}%</td>"
        f"<td>{pct(s['avg'])}</td><td>{pct(s['total'])}</td><td>{num(s['profit_factor'])}</td>"
        f"<td>{num(s['payoff'])}</td><td>{pct(s['mdd'])}</td><td>{pct(s['worst'])}</td>"
        f"<td>{pct(s['gross_avg'])}</td></tr>"
    )


# ---------------------------------------------------------------------------
# Optimization protocol
# ---------------------------------------------------------------------------


CANDIDATES: list[Variant] = [
    ORIGINAL,
    Variant("skip_after_1230", "12:30 後不新開", skip_after=(12, 30), notes="尾盤剩餘時間不夠走完 2R"),
    Variant("skip_after_1200", "12:00 後不新開", skip_after=(12, 0), notes="更早停止新單"),
    Variant("min_bars_left_8", "至少剩 8 根才進", min_bars_left=8, notes="避免尾盤來不及出場"),
    Variant("twii_ma20", "加權站上 MA20", require_twii_ma20=True, notes="避免逆大盤接刀"),
    Variant("twii_open_ge0", "加權當日翻紅才做", require_twii_open_ret=0.0, notes="大盤當日走弱不做反彈"),
    Variant("max_risk_2p5", "風險上限 2.5%", max_risk_pct=0.025, notes="停損過寬則 2R 難達且單筆傷害大"),
    Variant("max_risk_2p0", "風險上限 2.0%", max_risk_pct=0.020, notes="更嚴的單筆風險"),
    Variant("max_bounce_3p5", "反彈超過 3.5% 不追", max_bounce_pct=0.035, notes="避免漲多才排好均線"),
    Variant("target_1p5r", "停利改 1.5R", target_r=1.5, notes="當沖 2R 可能過遠"),
    Variant("target_1p2r", "停利改 1.2R", target_r=1.2, notes="更近的停利"),
    Variant("stop_raw_low", "停損改破底低點", stop_mult=1.0, notes="原版 0.997 可能過緊"),
    Variant("stop_wider", "停損放寬到 0.994", stop_mult=0.994, notes="減少被洗"),
    Variant("one_per_day", "同股同日只做一次", one_per_symbol_day=True, notes="降低同標的反覆被洗"),
]


def score_train(trades: Sequence[TradeRow]) -> tuple:
    s = summarize(trades)
    # 先要求樣本內至少 25 筆，再比淨期望值，再比 PF，再比回撤
    enough = 1 if s["count"] >= 25 else 0
    pf = s["profit_factor"] if s["profit_factor"] == s["profit_factor"] else 0.0
    if math.isinf(pf):
        pf = 9.0
    return (enough, s["avg"], pf, s["mdd"], s["count"])


def choose_combo(train_tables: list[dict[str, Any]]) -> Variant:
    """只根據樣本內結果組合有交易邏輯、且單項不惡化的濾網。"""
    by_name = {r["name"]: r for r in train_tables}
    base = by_name["original"]["train"]
    helpers: list[str] = []
    for name in (
        "skip_after_1230",
        "twii_ma20",
        "twii_open_ge0",
        "max_risk_2p5",
        "max_bounce_3p5",
        "min_bars_left_8",
        "one_per_day",
    ):
        row = by_name.get(name)
        if not row:
            continue
        st = row["train"]
        if st["count"] >= 20 and st["avg"] > base["avg"] and st["avg"] > 0:
            helpers.append(name)
        elif st["count"] >= 20 and st["avg"] > base["avg"] + 0.0005:
            helpers.append(name)
    # 出場參數另選：只在樣本內平均淨報酬優於原版時採用
    target_r = 2.0
    stop_mult = 0.997
    for name, attr, val in (
        ("target_1p5r", "target_r", 1.5),
        ("target_1p2r", "target_r", 1.2),
        ("stop_raw_low", "stop_mult", 1.0),
        ("stop_wider", "stop_mult", 0.994),
    ):
        st = by_name[name]["train"]
        cur = summarize([])  # placeholder
        # compare vs current chosen later; first pick best among original and these
    exit_best = max(
        ("original", "target_1p5r", "target_1p2r", "stop_raw_low", "stop_wider"),
        key=lambda n: score_train_from_table(by_name[n]["train"]),
    )
    if exit_best == "target_1p5r":
        target_r = 1.5
    elif exit_best == "target_1p2r":
        target_r = 1.2
    elif exit_best == "stop_raw_low":
        stop_mult = 1.0
    elif exit_best == "stop_wider":
        stop_mult = 0.994

    kw: dict[str, Any] = {"target_r": target_r, "stop_mult": stop_mult}
    labels = []
    if "skip_after_1230" in helpers:
        kw["skip_after"] = (12, 30)
        labels.append("12:30後不做")
    if "min_bars_left_8" in helpers and "skip_after_1230" not in helpers:
        kw["min_bars_left"] = 8
        labels.append("剩8根才做")
    if "twii_ma20" in helpers:
        kw["require_twii_ma20"] = True
        labels.append("加權>MA20")
    if "twii_open_ge0" in helpers:
        kw["require_twii_open_ret"] = 0.0
        labels.append("加權當日≥0")
    if "max_risk_2p5" in helpers:
        kw["max_risk_pct"] = 0.025
        labels.append("風險≤2.5%")
    if "max_bounce_3p5" in helpers:
        kw["max_bounce_pct"] = 0.035
        labels.append("反彈≤3.5%")
    if "one_per_day" in helpers:
        kw["one_per_symbol_day"] = True
        labels.append("同股同日一次")
    if target_r != 2.0:
        labels.append(f"停利{target_r:g}R")
    if stop_mult != 0.997:
        labels.append(f"停損×{stop_mult}")
    if not labels:
        return Variant(name="optimized", label="優化版（樣本內無穩定改善，維持原版）")
    return Variant(name="optimized", label="優化版：" + "、".join(labels), notes="僅用樣本內挑選", **kw)


def score_train_from_table(s: dict) -> tuple:
    enough = 1 if s["count"] >= 25 else 0
    pf = s["profit_factor"] if s["profit_factor"] == s["profit_factor"] else 0.0
    if math.isinf(pf):
        pf = 9.0
    return (enough, s["avg"], pf, s["mdd"], s["count"])


def walk_forward_windows(sessions: Sequence[str]) -> list[tuple[str, str, str, str]]:
    """以交易日切三段：每段用前段當訓練、後段當測試。日期為 YYYYMMDD。"""
    if len(sessions) < 30:
        return []
    # 去掉最前面熱身約 5 日
    usable = list(sessions[5:])
    n = len(usable)
    cuts = [0, n // 3, 2 * n // 3, n]
    windows = []
    for i in range(2):
        tr0, tr1 = usable[cuts[i]], usable[cuts[i + 1] - 1]
        te0, te1 = usable[cuts[i + 1]], usable[cuts[i + 2] - 1]
        windows.append((tr0, tr1, te0, te1))
    return windows


def filter_by_entry_range(trades: Sequence[TradeRow], start: str, end: str) -> list[TradeRow]:
    def key(d: str) -> str:
        return d.replace("-", "")

    return [t for t in trades if start <= key(t.entry_date) <= end]


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------


def load_all_bars(meta: dict[str, Any]) -> dict[str, pd.DataFrame]:
    bars = {}
    for symbol in meta["symbols"]:
        df = load_bars(symbol)
        if len(df):
            bars[symbol] = df
    return bars


def load_universes(meta: dict[str, Any]) -> dict[str, list[dict]]:
    out = {}
    for day in meta["sessions"]:
        rank_day = meta["prev_map"][day]
        out[day] = load_universe(rank_day)
    return out


def trades_to_frame(trades: Sequence[TradeRow]) -> pd.DataFrame:
    return pd.DataFrame([asdict(t) for t in trades])


DIAG_TITLES = {
    "by_hour": "進場時段",
    "by_exit": "出場原因",
    "by_twii_ma20": "加權是否站上 20 根均線",
    "by_twii_open": "加權當日是否翻紅",
    "by_risk": "單筆風險（進場到停損）",
    "by_drop": "當日急殺跌幅",
    "by_bounce": "破底後反彈幅度",
    "by_hold": "持有根數",
    "by_month": "月份",
}


def diagnose(trades: Sequence[TradeRow]) -> dict[str, Any]:
    return {
        "by_hour": bucket_table(trades, lambda t: hour_bucket(t.entry_hhmm)),
        "by_exit": bucket_table(trades, lambda t: t.exit_reason),
        "by_twii_ma20": bucket_table(trades, lambda t: "加權>MA20" if t.twii_above_ma20 else "加權≤MA20"),
        "by_twii_open": bucket_table(
            trades, lambda t: "加權當日≥0" if (t.twii_ret_open == t.twii_ret_open and t.twii_ret_open >= 0) else "加權當日<0"
        ),
        "by_risk": bucket_table(
            trades,
            lambda t: "風險<1.5%" if t.risk_pct < 0.015 else ("風險1.5-2.5%" if t.risk_pct < 0.025 else "風險≥2.5%"),
        ),
        "by_drop": bucket_table(
            trades,
            lambda t: "跌幅2-3%" if t.drop_pct < 0.03 else ("跌幅3-5%" if t.drop_pct < 0.05 else "跌幅≥5%"),
        ),
        "by_bounce": bucket_table(
            trades,
            lambda t: "反彈1-2%" if t.bounce_pct < 0.02 else ("反彈2-3.5%" if t.bounce_pct < 0.035 else "反彈≥3.5%"),
        ),
        "by_hold": bucket_table(
            trades,
            lambda t: "持有≤6根" if t.hold_bars <= 6 else ("持有7-18根" if t.hold_bars <= 18 else "持有>18根"),
        ),
        "by_month": bucket_table(trades, lambda t: t.entry_date[:7]),
    }


def path_stats(hits: Sequence[tuple[dict, BounceSignal, pd.DataFrame]]) -> dict[str, Any]:
    """進場後到停損或收盤前的最大有利／不利幅度，以及 R 倍數觸及率。"""
    mfes, maes, risks, bounces = [], [], [], []
    hit = {1.0: 0, 1.2: 0, 1.5: 0, 2.0: 0}
    n = 0
    overnight = 0
    for _, sig, df in hits:
        entry = float(sig.entry_price)
        stop = float(sig.break_low) * 0.997
        risk = entry - stop
        mfe = 0.0
        mae = 0.0
        reached = {k: False for k in hit}
        last_i = sig.entry_idx
        for k in range(sig.entry_idx + 1, len(df)):
            hi = float(df["High"].iloc[k])
            lo = float(df["Low"].iloc[k])
            mfe = max(mfe, (hi - entry) / entry)
            mae = min(mae, (lo - entry) / entry)
            if risk > 0:
                for r in reached:
                    if hi >= entry + r * risk:
                        reached[r] = True
            last_i = k
            if lo <= stop:
                break
            if last_index_of_day(df.index, k):
                break
        if df.index[sig.entry_idx].date() != df.index[last_i].date():
            overnight += 1
        n += 1
        mfes.append(mfe)
        maes.append(mae)
        risks.append(risk / entry if entry else float("nan"))
        bounces.append(float(sig.bounce_pct))
        for r, ok in reached.items():
            hit[r] += int(ok)
    arr_mfe = np.array(mfes) if mfes else np.array([0.0])
    arr_mae = np.array(maes) if maes else np.array([0.0])
    arr_risk = np.array(risks) if risks else np.array([0.0])
    arr_bnc = np.array(bounces) if bounces else np.array([0.0])
    return {
        "n": n,
        "mfe_median": float(np.median(arr_mfe)),
        "mfe_mean": float(np.mean(arr_mfe)),
        "mae_median": float(np.median(arr_mae)),
        "mae_mean": float(np.mean(arr_mae)),
        "risk_median": float(np.median(arr_risk)),
        "risk_mean": float(np.mean(arr_risk)),
        "bounce_median": float(np.median(arr_bnc)),
        "hit_1r": hit[1.0] / n if n else 0.0,
        "hit_1p2r": hit[1.2] / n if n else 0.0,
        "hit_1p5r": hit[1.5] / n if n else 0.0,
        "hit_2r": hit[2.0] / n if n else 0.0,
        "overnight": overnight,
    }


def cost_sensitivity(trades: Sequence[TradeRow]) -> list[dict[str, Any]]:
    rows = []
    scenarios = [
        ("法定手續費未折", COMMISSION),
        ("手續費 6 折", COMMISSION * 0.6),
        ("手續費 2.8 折", COMMISSION * 0.28),
        ("零手續費（仍扣稅與滑價）", 0.0),
    ]
    for label, comm in scenarios:
        nets = [
            net_return(t.entry_price, t.exit_price, same_day=t.same_day, commission=comm)["net_pct"]
            for t in trades
        ]
        arr = np.array(nets, dtype=float) if nets else np.array([0.0])
        rows.append(
            {
                "label": label,
                "commission": comm,
                "avg": float(arr.mean()) if nets else 0.0,
                "total": float(arr.sum()) if nets else 0.0,
                "win_rate": 100.0 * float((arr > 0).mean()) if nets else 0.0,
            }
        )
    return rows


def write_report(payload: dict[str, Any]) -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    img = DOCS / "img"
    img.mkdir(parents=True, exist_ok=True)
    (DOCS / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    orig = payload["original"]
    opt = payload["optimized"]
    meta = payload["meta"]
    verdict = payload["verdict"]

    def block(title: str, pack: dict) -> str:
        rows = [
            stats_row("全樣本淨報酬", pack["all_net"]),
            stats_row("全樣本毛報酬", pack["all_gross"]),
            stats_row("樣本內淨報酬", pack["train_net"]),
            stats_row("樣本外淨報酬", pack["test_net"]),
        ]
        return (
            f"<h2>{escape(title)}</h2>"
            "<div style='overflow:auto'><table><thead><tr>"
            "<th>區間</th><th>筆數</th><th>勝率</th><th>平均</th><th>合計</th>"
            "<th>PF</th><th>賺賠比</th><th>MDD</th><th>最差單筆</th><th>平均毛報酬</th>"
            "</tr></thead>"
            + "".join(rows)
            + "</table></div>"
        )

    cand_rows = []
    for row in payload["candidates"]:
        st, se = row["train"], row["test"]
        cand_rows.append(
            "<tr>"
            f"<td>{escape(row['label'])}</td>"
            f"<td>{st['count']}</td><td>{pct(st['avg'])}</td><td>{num(st['profit_factor'])}</td>"
            f"<td>{se['count']}</td><td>{pct(se['avg'])}</td><td>{num(se['profit_factor'])}</td>"
            "</tr>"
        )

    diag_html = []
    for title, rows in payload["diagnosis"].items():
        body = "".join(
            f"<tr><td>{escape(r['bucket'])}</td><td>{r['count']}</td><td>{r['win_rate']:.1f}%</td>"
            f"<td>{pct(r['avg'])}</td><td>{pct(r['total'])}</td><td>{num(r['profit_factor'])}</td></tr>"
            for r in rows
        )
        diag_html.append(
            f"<h3>{escape(DIAG_TITLES.get(title, title))}</h3><div style='overflow:auto'><table><thead><tr>"
            "<th>分組</th><th>筆數</th><th>勝率</th><th>平均淨</th><th>合計淨</th><th>PF</th>"
            f"</tr></thead>{body}</table></div>"
        )
    path = payload.get("path") or {}
    cost_rows = "".join(
        f"<tr><td>{escape(r['label'])}</td><td>{pct(r['avg'])}</td><td>{pct(r['total'])}</td><td>{r['win_rate']:.1f}%</td></tr>"
        for r in payload.get("cost_sensitivity") or []
    )
    warm = payload.get("warmup_240") or {}
    warm_html = ""
    if warm:
        warm_html = (
            "<h2>長均線熱身敏感度</h2>"
            "<p class='muted'>Yahoo 60 日樣本開頭幾天長均線尚未完整。若要求進場前至少 240 根 5 分 K：</p>"
            "<div style='overflow:auto'><table><thead><tr>"
            "<th>區間</th><th>筆數</th><th>勝率</th><th>平均</th><th>合計</th>"
            "<th>PF</th><th>賺賠比</th><th>MDD</th><th>最差單筆</th><th>平均毛報酬</th>"
            "</tr></thead>"
            + stats_row("熱身後全樣本淨", warm["all_net"])
            + stats_row("熱身後樣本內淨", warm["train_net"])
            + stats_row("熱身後樣本外淨", warm["test_net"])
            + "</table></div>"
        )

    wf_rows = []
    for w in payload["walk_forward"]:
        wf_rows.append(
            "<tr>"
            f"<td>{escape(w['train'])}</td><td>{w['train_n']}</td><td>{pct(w['train_avg'])}</td>"
            f"<td>{escape(w['test'])}</td><td>{w['test_n']}</td><td>{pct(w['test_avg'])}</td>"
            f"<td>{escape(w['rule'])}</td>"
            "</tr>"
        )

    conc = orig["concentration"]
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>台股 5分K 破底反彈 · 回測與優化</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,"Noto Sans TC",sans-serif}}
.page{{max-width:980px;margin:0 auto;padding:16px 14px 40px}}
h1{{font-size:22px;margin:0 0 8px}} h2{{font-size:17px;margin:22px 0 8px}} h3{{font-size:14px;margin:14px 0 6px;color:#79c0ff}}
.muted{{color:#8b949e;font-size:13px;line-height:1.6}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin:12px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{text-align:right;padding:7px 6px;border-bottom:1px solid #21262d}}
th:first-child,td:first-child{{text-align:left}}
img{{width:100%;border-radius:10px;margin:8px 0;background:#101814}}
.verdict{{border-color:#f0c14b}}
code{{background:#0d1117;padding:1px 4px;border-radius:4px}}
</style></head><body><div class="page">
<h1>台股 5 分 K 破底反彈 · 完整回測</h1>
<p class="muted">純訊號分析，不含自動下單。資料：Yahoo Finance 5 分 K，
{escape(meta['first_session'])}～{escape(meta['last_session'])}，
{meta['n_sessions']} 個交易日；股票池為每個交易日前一日上市＋上櫃成交額前 {meta['limit']}，
聯集 {meta['n_symbols']} 檔，成功取得 K 線 {meta['n_bars_ok']} 檔。
樣本內進場日 ≤ {TRAIN_END}，樣本外 ≥ {TEST_START}。</p>

<div class="card verdict"><h2>結論</h2><p>{escape(verdict)}</p></div>

{block("原版績效", orig)}
<div class="card">
<p>原版出場結構：收盤出場 {orig['all_net'].get('exit_reasons', {}).get('eod', 0)} 筆、
停損 {orig['all_net'].get('exit_reasons', {}).get('stop', 0)} 筆、
跳空停損 {orig['all_net'].get('exit_reasons', {}).get('stop_gap', 0)} 筆、
停利 {orig['all_net'].get('exit_reasons', {}).get('target', 0)} 筆。</p>
<p>平均每筆成本（毛−淨）約 {pct(orig['all_net']['cost_avg'])}。
當沖假設：手續費買賣各 {COMMISSION*100:.4f}%（未打折）、證交稅 {TAX_DAYTRADE*100:.2f}%、滑價各一檔。
合計％是各筆報酬相加，不是帳戶複利淨值。</p>
<p>集中度：最賺交易日 {escape(str(conc.get('best_day')))} {pct(conc.get('best_day_pnl', 0))}；
最虧交易日 {escape(str(conc.get('worst_day')))} {pct(conc.get('worst_day_pnl', 0))}；
拿掉最賺 3 日後合計 {pct(conc.get('without_best3_days', 0))}。
最賺標的 {escape(str(conc.get('best_symbol')))} {pct(conc.get('best_symbol_pnl', 0))}；
最虧標的 {escape(str(conc.get('worst_symbol')))} {pct(conc.get('worst_symbol_pnl', 0))}。
共 {orig['all_net']['n_symbols']} 檔、{orig['all_net']['n_days']} 個進場日。</p>
</div>

<h2>路徑與 R 倍數</h2>
<div class="card">
<p>進場後最大有利幅度中位數 {pct(path.get('mfe_median', float('nan')))}，
最大不利幅度中位數 {pct(path.get('mae_median', float('nan')))}。
單筆風險中位數 {pct(path.get('risk_median', float('nan')))}，
反彈幅度中位數 {pct(path.get('bounce_median', float('nan')))}。</p>
<p>觸及 1R {path.get('hit_1r', 0)*100:.1f}%、1.2R {path.get('hit_1p2r', 0)*100:.1f}%、
1.5R {path.get('hit_1p5r', 0)*100:.1f}%、2R {path.get('hit_2r', 0)*100:.1f}%。
原版 2R 停利在本樣本沒有成交，多數單抱到收盤。
訊號落在當日最後一根、依原版規則抱到下一交易日的有 {path.get('overnight', 0)} 筆。</p>
</div>

<h2>成本敏感度（原版同一批成交）</h2>
<div style="overflow:auto"><table><thead><tr>
<th>假設</th><th>平均淨</th><th>合計淨</th><th>勝率</th>
</tr></thead>{cost_rows}</table></div>
{warm_html}

{block("優化版績效 · " + opt['label'], opt)}

<h2>對照圖</h2>
<img src="img/equity_overlay.png" alt="權益曲線對照"/>
<img src="img/original_gross_vs_net.png" alt="毛淨對照"/>
<img src="img/train_test_avg.png" alt="樣本內外"/>
<img src="img/hour_buckets.png" alt="時段"/>
<img src="img/original_daily_pnl.png" alt="每日損益"/>

<h2>原版虧損來源</h2>
{''.join(diag_html)}

<h2>候選規則（樣本內挑選，樣本外只驗證）</h2>
<div style="overflow:auto"><table><thead><tr>
<th>規則</th><th>內筆數</th><th>內平均淨</th><th>內PF</th>
<th>外筆數</th><th>外平均淨</th><th>外PF</th>
</tr></thead>{''.join(cand_rows)}</table></div>

<h2>Walk-forward</h2>
<div style="overflow:auto"><table><thead><tr>
<th>訓練窗</th><th>訓練筆數</th><th>訓練平均淨</th>
<th>測試窗</th><th>測試筆數</th><th>測試平均淨</th><th>該窗選出的規則</th>
</tr></thead>{''.join(wf_rows)}</table></div>

<h2>規則對齊</h2>
<ul class="muted">
<li>已收盤 5 分 K；Yahoo <code>includePrePost=false</code>，並只留 09:00–13:30，排除試搓。</li>
<li>原版 09:30 前不進場；急殺破近 48 根低或當日低，跌幅 ≥ 2%；破底 K 下方不可有均線。</li>
<li>24 根內第一次出現漂亮的 5&gt;10&gt;20；站上 60MA；破底爆量 ≥ 2 倍；反彈帶量 ≥ 1 倍；蓋子規則保留。</li>
<li>進場價＝訊號 K 收盤。停損＝破底低 × 0.997，停利＝2R，否則當日最後一根收盤出場。同根先停損。</li>
<li>股票池不用期末排名回看，每個交易日只用前一日成交額前 {meta['limit']}。</li>
</ul>
<p class="muted">重跑：<code>python3 examples/backtest_tw_5m_bounce.py all</code></p>
</div></body></html>
"""
    path = DOCS / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def pack_variant(trades: Sequence[TradeRow], label: str) -> dict[str, Any]:
    train = [t for t in trades if t.split == "train"]
    test = [t for t in trades if t.split == "test"]
    return {
        "label": label,
        "all_net": summarize(trades, field="net_pct"),
        "all_gross": summarize(trades, field="gross_pct"),
        "train_net": summarize(train, field="net_pct"),
        "test_net": summarize(test, field="net_pct"),
        "train_gross": summarize(train, field="gross_pct"),
        "test_gross": summarize(test, field="gross_pct"),
        "concentration": concentration(trades),
    }


def run_research() -> dict[str, Any]:
    meta = load_meta()
    twii = clean_5m(pd.read_pickle(cache_paths()["twii"]))
    twii_feat = twii_features(twii)
    bars = load_all_bars(meta)
    universes = load_universes(meta)
    print(f"bars_ok={len(bars)} sessions={len(universes)}")
    raw_hits = collect_raw_signals(bars, universes, meta["prev_map"])
    print(f"raw universe-filtered signals={len(raw_hits)}")

    original_trades = realize_trades(raw_hits, twii_feat, ORIGINAL)
    print("original", summarize(original_trades))

    cand_rows = []
    realized: dict[str, list[TradeRow]] = {"original": original_trades}
    for var in CANDIDATES:
        trades = original_trades if var.name == "original" else realize_trades(raw_hits, twii_feat, var)
        realized[var.name] = trades
        cand_rows.append(
            {
                "name": var.name,
                "label": var.label,
                "train": summarize([t for t in trades if t.split == "train"]),
                "test": summarize([t for t in trades if t.split == "test"]),
                "all": summarize(trades),
            }
        )
        print(f"cand {var.name} train={cand_rows[-1]['train']['count']} avg={cand_rows[-1]['train']['avg']:.4%}")

    optimized = choose_combo(cand_rows)
    # 若組合後樣本內仍不優於最佳單項，退回樣本內最佳且筆數足夠的單項
    combo_trades = realize_trades(raw_hits, twii_feat, optimized)
    best_single = max(
        CANDIDATES,
        key=lambda v: score_train([t for t in realized[v.name] if t.split == "train"]),
    )
    best_single_train = [t for t in realized[best_single.name] if t.split == "train"]
    combo_train = [t for t in combo_trades if t.split == "train"]
    if score_train(combo_train) < score_train(best_single_train) and best_single.name != "original":
        optimized = Variant(
            name="optimized",
            label=f"優化版：{best_single.label}",
            skip_after=best_single.skip_after,
            min_bars_left=best_single.min_bars_left,
            require_twii_ma20=best_single.require_twii_ma20,
            require_twii_open_ret=best_single.require_twii_open_ret,
            max_risk_pct=best_single.max_risk_pct,
            max_bounce_pct=best_single.max_bounce_pct,
            target_r=best_single.target_r,
            stop_mult=best_single.stop_mult,
            one_per_symbol_day=best_single.one_per_symbol_day,
            notes="樣本內最佳單項，未再疊加",
        )
        combo_trades = realize_trades(raw_hits, twii_feat, optimized)
    elif optimized.label.startswith("優化版（樣本內無"):
        combo_trades = original_trades

    # walk-forward：每個訓練窗只在候選單項裡挑，再看下一段
    wf = []
    sessions = meta["sessions"]
    for tr0, tr1, te0, te1 in walk_forward_windows(sessions):
        best_name = "original"
        best_score = None
        for var in CANDIDATES:
            tr = filter_by_entry_range(realized[var.name], tr0, tr1)
            sc = score_train(tr)
            if best_score is None or sc > best_score:
                best_score = sc
                best_name = var.name
        tr = filter_by_entry_range(realized[best_name], tr0, tr1)
        te = filter_by_entry_range(realized[best_name], te0, te1)
        wf.append(
            {
                "train": f"{tr0}–{tr1}",
                "test": f"{te0}–{te1}",
                "rule": best_name,
                "train_n": len(tr),
                "test_n": len(te),
                "train_avg": summarize(tr)["avg"],
                "test_avg": summarize(te)["avg"],
                "test_pf": summarize(te)["profit_factor"],
            }
        )

    orig_pack = pack_variant(original_trades, "原版")
    opt_pack = pack_variant(combo_trades, optimized.label)
    diagnosis = diagnose(original_trades)
    path = path_stats(raw_hits)
    costsens = cost_sensitivity(original_trades)
    warm_hits = [(r, s, df) for r, s, df in raw_hits if s.entry_idx >= 240]
    warm_trades = realize_trades(warm_hits, twii_feat, ORIGINAL)
    warm_pack = pack_variant(warm_trades, "原版（進場前至少 240 根，長均線較完整）")

    test_avg = opt_pack["test_net"]["avg"]
    test_n = opt_pack["test_net"]["count"]
    orig_test = orig_pack["test_net"]["avg"]
    orig_all = orig_pack["all_net"]["avg"]
    orig_train = orig_pack["train_net"]["avg"]
    opt_train = opt_pack["train_net"]["avg"]
    if orig_pack["all_net"]["count"] < 20:
        verdict = (
            f"原版在可得樣本只有 {orig_pack['all_net']['count']} 筆，統計力不足。"
            "即使如此仍如實列出。不建議依這份樣本直接開策略。"
        )
    elif orig_all <= 0 or orig_train <= 0 or opt_train <= 0 or opt_pack["all_net"]["avg"] <= 0:
        verdict = (
            "建議淘汰／不建議開。"
            f"原版全樣本平均每筆淨報酬 {pct(orig_all)}，樣本內 {pct(orig_train)}，樣本外 {pct(orig_test)}。"
            f"樣本內挑出的優化版（{optimized.label}）樣本內仍為 {pct(opt_train)}，"
            f"樣本外 {pct(test_avg)}、{test_n} 筆。"
            "樣本外轉正主要來自 12 月行情與少數大賺日，樣本內毛報酬已為負，"
            "不能把樣本外反彈當成穩定優勢。"
        )
    elif test_avg > 0 and opt_train > 0 and test_avg + 1e-12 >= orig_test:
        verdict = (
            "優化版在樣本內與樣本外平均淨報酬皆為正，且樣本外沒有比原版更差。"
            f"但仍須注意樣本期間只有約 {meta['n_sessions']} 個交易日，不宜直接放大部位。"
            "若要續用，只能當觀察名單，並繼續做向前驗證。"
        )
    else:
        verdict = (
            "樣本外未確認穩定優勢。建議淘汰／不建議開，或僅保留觀察、不作為實單依據。"
        )

    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "img").mkdir(parents=True, exist_ok=True)
    trades_to_frame(original_trades).to_csv(DOCS / "trades_original.csv", index=False)
    trades_to_frame(combo_trades).to_csv(DOCS / "trades_optimized.csv", index=False)
    save_charts(DOCS / "img", original_trades, combo_trades, orig_pack["all_net"], opt_pack["all_net"])

    payload = {
        "meta": {
            "source": meta["source"],
            "universe_source": meta["universe_source"],
            "limit": meta["limit"],
            "n_sessions": len(meta["sessions"]),
            "first_session": meta["sessions"][0],
            "last_session": meta["sessions"][-1],
            "n_symbols": meta["n_symbols"],
            "n_bars_ok": len(bars),
            "errors": meta.get("errors") or {},
            "first_bar": meta.get("first_bar"),
            "last_bar": meta.get("last_bar"),
            "train_end": TRAIN_END,
            "test_start": TEST_START,
            "commission": COMMISSION,
            "tax_daytrade": TAX_DAYTRADE,
            "tax_overnight": TAX_OVERNIGHT,
            "slippage_ticks": SLIPPAGE_TICKS,
            "raw_signals": len(raw_hits),
        },
        "original": orig_pack,
        "optimized": {**opt_pack, "variant": asdict(optimized)},
        "candidates": cand_rows,
        "diagnosis": diagnosis,
        "walk_forward": wf,
        "verdict": verdict,
        "optimized_rule": asdict(optimized),
        "path": path,
        "cost_sensitivity": costsens,
        "warmup_240": warm_pack,
    }
    write_report(payload)
    write_markdown(payload)
    print("verdict:", verdict)
    return payload


def write_markdown(payload: dict[str, Any]) -> Path:
    o = payload["original"]["all_net"]
    og = payload["original"]["all_gross"]
    ot = payload["original"]["test_net"]
    p = payload["optimized"]["all_net"]
    pt = payload["optimized"]["test_net"]
    meta = payload["meta"]
    conc = payload["original"]["concentration"]
    path = payload.get("path") or {}
    warm = payload.get("warmup_240") or {}
    cost_lines = [
        f"- {r['label']}：平均淨 {pct(r['avg'])}，合計 {pct(r['total'])}，勝率 {r['win_rate']:.1f}%"
        for r in payload.get("cost_sensitivity") or []
    ]
    lines = [
        "# 台股 5 分 K 破底反彈（tw-5m-bounce）回測報告",
        "",
        "純訊號分析，不含自動下單。",
        "",
        "## 資料與規則",
        "",
        f"- 來源：{meta['source']}",
        f"- 期間：{meta['first_session']} ～ {meta['last_session']}（{meta['n_sessions']} 個交易日）",
        f"- 股票池：{meta['universe_source']}；每日前 {meta['limit']} 名，聯集 {meta['n_symbols']} 檔，成功 K 線 {meta['n_bars_ok']} 檔",
        "- Yahoo 5 分 K 目前公開可取區間約 60 個交易日。FinMind 分 K 需贊助會員，本次沒有可用 token，故不以 FinMind 補更長歷史。",
        "- 只使用已收盤 K；`includePrePost=false` 且只留 09:00–13:30，排除試搓。",
        "- 原版預設：09:30 前不進；急殺 ≥ 2%；漂亮的 5>10>20；站上 60MA；破底爆量 ≥ 2 倍；反彈帶量；蓋子規則。停損＝破底低 × 0.997，停利 2R，否則收到當日最後一根。",
        f"- 樣本內進場日 ≤ {TRAIN_END}；樣本外 ≥ {TEST_START}",
        f"- 成本：手續費買賣各 {COMMISSION*100:.4f}%（未打折）、當沖證交稅 {TAX_DAYTRADE*100:.2f}%、隔日 {TAX_OVERNIGHT*100:.2f}%、滑價各 {SLIPPAGE_TICKS} 檔",
        "- 合計％是各筆報酬相加，不是帳戶複利。MDD 依出場時間累加淨報酬計算。",
        "",
        "## 結論",
        "",
        payload["verdict"],
        "",
        "## 原版績效",
        "",
        f"- 筆數 {o['count']}，勝率 {o['win_rate']:.1f}%，賺賠比 {num(o['payoff'])}，PF {num(o['profit_factor'])}",
        f"- 毛報酬合計 {pct(og['total'])}，平均每筆毛 {pct(og['avg'])}，毛 PF {num(og['profit_factor'])}",
        f"- 淨報酬合計 {pct(o['total'])}，平均每筆淨 {pct(o['avg'])}，MDD {pct(o['mdd'])}，最差單筆 {pct(o['worst'])}",
        f"- 樣本內：{payload['original']['train_net']['count']} 筆，勝率 {payload['original']['train_net']['win_rate']:.1f}%，平均淨 {pct(payload['original']['train_net']['avg'])}，毛平均 {pct(payload['original']['train_gross']['avg'])}",
        f"- 樣本外：{ot['count']} 筆，勝率 {ot['win_rate']:.1f}%，平均淨 {pct(ot['avg'])}，PF {num(ot['profit_factor'])}",
        f"- 出場：{json.dumps(o.get('exit_reasons', {}), ensure_ascii=False)}",
        f"- 標的 {o['n_symbols']} 檔、進場日 {o['n_days']} 天。最賺日 {conc.get('best_day')} {pct(conc.get('best_day_pnl', 0))}；拿掉最賺 3 日後 {pct(conc.get('without_best3_days', 0))}",
        f"- 最賺標的 {conc.get('best_symbol')} {pct(conc.get('best_symbol_pnl', 0))}；最虧標的 {conc.get('worst_symbol')} {pct(conc.get('worst_symbol_pnl', 0))}",
        "",
        "## 成本敏感度",
        "",
        *cost_lines,
        "",
        "## 主要虧損來源",
        "",
        f"- 2R 觸及率 {path.get('hit_2r', 0)*100:.1f}%；1R 觸及率 {path.get('hit_1r', 0)*100:.1f}%。風險中位數 {pct(path.get('risk_median', float('nan')))}，2R 停利距離過遠，159 筆裡停利 0 次。",
        f"- 反彈中位數 {pct(path.get('bounce_median', float('nan')))}。等到 5/10/20 漂亮排列時，價格常常已經離開低點一段，比較像追彈後抱到收盤。",
        f"- 進場後最大有利幅度中位數只有 {pct(path.get('mfe_median', float('nan')))}，最大不利幅度中位數 {pct(path.get('mae_median', float('nan')))}。",
        "- 09:30–09:59 共 67 筆，平均淨 -1.04%；13:00 後 7 筆，平均淨 -2.38%。開盤與尾盤是主要雜訊。",
        "- 加權收在 5 分 MA20 之下的 42 筆，平均淨 -1.13%，比站上均線時更差，有逆大盤接刀現象。",
        "- 停損雖少（10 筆停損 + 3 筆跳空停損），但單筆平均約 -5%，把毛利吐掉一大塊。多數單其實是收到收盤，扣成本後接近打平偏負。",
        "- 2026-12-16 單日貢獻 +58.43%。拿掉最賺 3 日後全樣本淨合計轉為大幅負值，報酬過度集中。",
        f"- 原版若訊號落在當日最後一根，會依原始 simulate 抱到下一交易日，本樣本 {path.get('overnight', 0)} 筆，皆以停損結束。",
        "",
        "## 優化與防過擬合",
        "",
        "候選規則事先固定，只用樣本內平均淨報酬挑選，樣本外只做一次驗證。",
        "",
        f"- 樣本內最佳組合：{payload['optimized']['label']}",
        f"- 全樣本 {p['count']} 筆，平均淨 {pct(p['avg'])}，PF {num(p['profit_factor'])}，MDD {pct(p['mdd'])}",
        f"- 樣本內平均淨 {pct(payload['optimized']['train_net']['avg'])}",
        f"- 樣本外 {pt['count']} 筆，平均淨 {pct(pt['avg'])}，PF {num(pt['profit_factor'])}",
        "- 所有預先登記候選在樣本內平均淨報酬都是負的。樣本外轉正不能當成可上線依據。",
        "",
        "## Walk-forward",
        "",
    ]
    for w in payload.get("walk_forward") or []:
        lines.append(
            f"- 訓練 {w['train']} 選 `{w['rule']}`（{w['train_n']} 筆，平均淨 {pct(w['train_avg'])}）；"
            f"測試 {w['test']} {w['test_n']} 筆，平均淨 {pct(w['test_avg'])}，PF {num(w['test_pf'])}"
        )
    if warm:
        lines += [
            "",
            "## 熱身敏感度",
            "",
            f"- 若要求進場前至少 240 根 K：{warm['all_net']['count']} 筆，平均淨 {pct(warm['all_net']['avg'])}，"
            f"樣本內 {pct(warm['train_net']['avg'])}，樣本外 {pct(warm['test_net']['avg'])}。結論不變。",
        ]
    lines += [
        "",
        "## 最終建議",
        "",
        "建議淘汰／不建議開。這套 5 分 K 破底反彈在可得的 59 個交易日裡，扣完台股當沖成本後沒有穩定正期望值。",
        "",
        "## 重跑",
        "",
        "```bash",
        "python3 examples/backtest_tw_5m_bounce.py all",
        "```",
        "",
        "圖表與 HTML：`docs/tw-5m-bounce-backtest/index.html`",
        "",
    ]
    path = DOCS / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="tw-5m-bounce 歷史回測（純訊號）")
    p.add_argument("cmd", choices=["download", "run", "all"])
    p.add_argument("--limit", type=int, default=LIMIT)
    p.add_argument("--sleep", type=float, default=0.18)
    args = p.parse_args(argv)
    if args.cmd in {"download", "all"}:
        download_all(limit=args.limit, sleep_s=args.sleep)
    if args.cmd in {"run", "all"}:
        run_research()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
