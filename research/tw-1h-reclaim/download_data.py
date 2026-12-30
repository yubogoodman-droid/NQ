#!/usr/bin/env python3
"""下載台股 1h 歷史 K 與成交額股票池。資料來源：Yahoo Finance chart API、證交所、櫃買中心。

不下單、不推播。快取寫在 research/tw-1h-reclaim/cache/（不進 git）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "examples"))

from scan_tw_ma_reclaim import (  # noqa: E402
    TPE,
    _chart_payload_to_df,
    _get_json,
    fetch_top_turnover,
    filter_by_max_price,
    resolve_twse_date,
)

CACHE = HERE / "cache"
BARS = CACHE / "bars"
UNIVERSE = CACHE / "universe"

# 事前股票池：各段開始前一個交易日。避免用回測結束日的熱門股回看過去。
SNAPSHOTS = [
    "20231214",  # 全樣本起點前
    "20240315",
    "20240614",
    "20240913",
    "20241213",
    "20250314",
    "20250613",
    "20250915",
    "20251215",
    "20260313",
    "20260615",
    "20260915",
    "20261218",
]


def fetch_yahoo_1h(symbol: str, range_: str = "730d") -> pd.DataFrame:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=60m&range={range_}&includePrePost=false"
    )
    return _chart_payload_to_df(_get_json(url))


def clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    """只留 09:00–13:30 已收盤 K。剔除試搓後仍可能出現的 13:30 零成交快照。"""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    # 同一天若已有 13:00，且 13:30 成交量為 0，視為收盤後殘影，不納入。
    if len(out):
        drop_idx = []
        for ts, row in out.iterrows():
            if ts.hour == 13 and ts.minute == 30:
                same_day_1300 = any(
                    (t.date() == ts.date() and t.hour == 13 and t.minute == 0) for t in out.index
                )
                if same_day_1300 and float(row.get("Volume") or 0) <= 0:
                    drop_idx.append(ts)
        if drop_idx:
            out = out.drop(index=drop_idx)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def save_universe(date: str, limit: int = 100, pool: int = 200, max_price: float = 1000.0) -> dict:
    resolved = resolve_twse_date(date)
    raw = fetch_top_turnover(resolved, pool)
    helper_cap = None if max_price <= 0 else max_price - 1e-9
    universe, dropped = filter_by_max_price(raw, helper_cap, limit)
    payload = {
        "requested": date,
        "resolved": resolved,
        "limit": limit,
        "pool": pool,
        "max_price": max_price,
        "n": len(universe),
        "dropped_price": [
            {"code": r["code"], "name": r["name"], "close": r["close"]} for r in dropped[:40]
        ],
        "rows": universe,
        "generated": datetime.now(TPE).isoformat(timespec="seconds"),
    }
    UNIVERSE.mkdir(parents=True, exist_ok=True)
    path = UNIVERSE / f"{resolved}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"universe {resolved} n={len(universe)} -> {path}")
    return payload


def download_symbol(symbol: str, range_: str, sleep: float) -> dict:
    BARS.mkdir(parents=True, exist_ok=True)
    path = BARS / f"{symbol.replace('^', 'IDX_')}.csv"
    meta = {"symbol": symbol, "bars": 0, "error": "", "path": str(path)}
    if path.exists() and path.stat().st_size > 50:
        df = pd.read_csv(path, parse_dates=["Datetime"])
        meta["bars"] = int(len(df))
        meta["cached"] = True
        return meta
    try:
        df = clean_bars(fetch_yahoo_1h(symbol, range_))
    except Exception as exc:  # noqa: BLE001
        meta["error"] = str(exc)[:160]
        time.sleep(max(0.05, sleep))
        return meta
    if df.empty:
        meta["error"] = "empty"
        time.sleep(max(0.05, sleep))
        return meta
    out = df.reset_index()
    out = out.rename(columns={out.columns[0]: "Datetime"})
    out.to_csv(path, index=False)
    meta["bars"] = int(len(df))
    meta["start"] = str(df.index[0])
    meta["end"] = str(df.index[-1])
    time.sleep(max(0.05, sleep))
    return meta


def load_bars(symbol: str) -> pd.DataFrame:
    path = BARS / f"{symbol.replace('^', 'IDX_')}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["Datetime"])
    df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True).dt.tz_convert(TPE)
    df = df.set_index("Datetime").sort_index()
    return df


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="下載台股 1h 回測資料")
    p.add_argument("--range", dest="range_", default="730d")
    p.add_argument("--sleep", type=float, default=0.15)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--pool", type=int, default=200)
    p.add_argument("--max-price", type=float, default=1000.0)
    p.add_argument("--snapshots", default=",".join(SNAPSHOTS))
    args = p.parse_args(argv)

    CACHE.mkdir(parents=True, exist_ok=True)
    dates = [x.strip() for x in args.snapshots.split(",") if x.strip()]
    universes = []
    symbols = {"^TWII"}
    for date in dates:
        uni = save_universe(date, limit=args.limit, pool=args.pool, max_price=args.max_price)
        universes.append(uni)
        for row in uni["rows"]:
            symbols.add(row["symbol"])

    metas = []
    ordered = sorted(symbols)
    for i, symbol in enumerate(ordered, 1):
        meta = download_symbol(symbol, args.range_, args.sleep)
        metas.append(meta)
        flag = " cache" if meta.get("cached") else ""
        err = f" {meta['error']}" if meta["error"] else ""
        print(f"[{i:3d}/{len(ordered)}] {symbol} bars={meta['bars']}{flag}{err}")

    manifest = {
        "range": args.range_,
        "limit": args.limit,
        "max_price": args.max_price,
        "snapshots": [
            {"requested": u["requested"], "resolved": u["resolved"], "n": u["n"]} for u in universes
        ],
        "symbols": len(ordered),
        "ok": sum(1 for m in metas if m["bars"] >= 40),
        "errors": [m for m in metas if m["error"] or m["bars"] < 40],
        "bars": metas,
        "generated": datetime.now(TPE).isoformat(timespec="seconds"),
        "source": "Yahoo Finance v8 chart interval=60m includePrePost=false; TWSE MI_INDEX; TPEx dailyQuotes",
    }
    (CACHE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done symbols={len(ordered)} ok={manifest['ok']} errors={len(manifest['errors'])}")
    return 0 if manifest["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
