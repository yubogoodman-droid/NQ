#!/usr/bin/env python3
"""原版／優化版共用回測引擎。只做訊號統計，不含下單。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from costs import COMMISSION, SLIPPAGE, TAX, apply_costs
from download_data import UNIVERSE, load_bars
from original_strategy import ReclaimParams, Signal, detect_signals, loose_params, simulate, sma

HERE = Path(__file__).resolve().parent
INDEX_SYMBOL = "^TWII"


@dataclass
class Variant:
    name: str
    label: str
    params: ReclaimParams
    filters: tuple[str, ...] = ()


def load_universe(date: str) -> dict:
    path = UNIVERSE / f"{date}.json"
    if not path.exists():
        # resolved date may differ; pick nearest file
        files = sorted(UNIVERSE.glob("*.json"))
        for f in files:
            if f.stem >= date:
                path = f
                break
        else:
            path = files[-1]
    return json.loads(path.read_text(encoding="utf-8"))


def month_universe_map(snapshot_dates: Sequence[str]) -> Dict[str, set]:
    """每個曆月使用該月開始前最近一次快照的股票池。"""
    snaps = []
    for d in snapshot_dates:
        payload = load_universe(d)
        snaps.append((payload["resolved"], {r["code"] for r in payload["rows"]}, payload))
    snaps.sort()
    return snaps


def universe_for_day(snaps, day: pd.Timestamp) -> set:
    ymd = day.strftime("%Y%m%d")
    chosen = snaps[0][1]
    for resolved, codes, _ in snaps:
        if resolved <= ymd:
            chosen = codes
        else:
            break
    return chosen


def enrich_index(index_df: pd.DataFrame) -> pd.DataFrame:
    df = index_df.copy()
    close = df["Close"].to_numpy(float)
    df["ma20"] = sma(close, 20)
    df["ma60"] = sma(close, 60)
    ret5 = np.full(len(df), np.nan)
    ret5[5:] = close[5:] / close[:-5] - 1.0
    df["ret5"] = ret5
    return df


def feature_row(df: pd.DataFrame, sig: Signal, index_df: Optional[pd.DataFrame]) -> dict:
    i = sig.entry_idx
    close = df["Close"].to_numpy(float)
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    vol = df["Volume"].to_numpy(float) if "Volume" in df.columns else np.zeros(len(df))
    ma20 = sma(close, 20)
    ma60 = sma(close, 60)
    vol_ma = sma(vol, 20)
    ts = df.index[i]
    rng = float(high[i] - low[i])
    close_pos = (float(close[i]) - float(low[i])) / rng if rng > 1e-12 else 1.0
    bounce = sig.entry_price / sig.wave.trough_low - 1.0 if sig.wave.trough_low else np.nan
    ma20_slope = (
        float(ma20[i] - ma20[i - 5]) / float(ma20[i - 5])
        if i >= 5 and np.isfinite(ma20[i]) and np.isfinite(ma20[i - 5]) and ma20[i - 5]
        else np.nan
    )
    vol_ratio = float(vol[i] / vol_ma[i]) if np.isfinite(vol_ma[i]) and vol_ma[i] > 0 else np.nan
    bias = sig.entry_price / float(ma20[i]) - 1.0 if np.isfinite(ma20[i]) and ma20[i] else np.nan
    idx_close = idx_ma20 = idx_ret5 = np.nan
    idx_above = None
    if index_df is not None and ts in index_df.index:
        idx_close = float(index_df.at[ts, "Close"])
        idx_ma20 = float(index_df.at[ts, "ma20"]) if np.isfinite(index_df.at[ts, "ma20"]) else np.nan
        idx_ret5 = float(index_df.at[ts, "ret5"]) if np.isfinite(index_df.at[ts, "ret5"]) else np.nan
        if np.isfinite(idx_ma20):
            idx_above = bool(idx_close > idx_ma20)
    return {
        "entry_time": ts,
        "hour": int(ts.hour),
        "depth_pct": sig.wave.depth_pct,
        "bars_below": sig.wave.bars_below,
        "fake_stands": sig.wave.fake_stands,
        "bounce_pct": bounce,
        "close_pos": close_pos,
        "ma20_slope": ma20_slope,
        "vol_ratio": vol_ratio,
        "bias_ma20": bias,
        "above_ma60": bool(np.isfinite(ma60[i]) and close[i] > ma60[i]),
        "idx_close": idx_close,
        "idx_ma20": idx_ma20,
        "idx_ret5": idx_ret5,
        "idx_above_ma20": idx_above,
        "risk_pct": (sig.entry_price - sig.wave.trough_low) / sig.entry_price if sig.entry_price else np.nan,
    }


def pass_filters(feat: dict, filters: Sequence[str]) -> bool:
    for name in filters:
        if name == "idx_ma20":
            if feat.get("idx_above_ma20") is not True:
                return False
        elif name == "idx_ret5":
            ret = feat.get("idx_ret5")
            if ret is None or not np.isfinite(ret) or ret < 0:
                return False
        elif name == "ma20_up":
            slope = feat.get("ma20_slope")
            if slope is None or not np.isfinite(slope) or slope <= 0:
                return False
        elif name == "vol":
            vr = feat.get("vol_ratio")
            if vr is None or not np.isfinite(vr) or vr < 1.0:
                return False
        elif name == "ma60":
            if not feat.get("above_ma60"):
                return False
        elif name == "skip_0900":
            if feat.get("hour") == 9:
                return False
        elif name == "skip_1300":
            if feat.get("hour") == 13:
                return False
        elif name == "max_bounce_8":
            b = feat.get("bounce_pct")
            if b is None or not np.isfinite(b) or b > 0.08:
                return False
        elif name == "close_pos_65":
            if feat.get("close_pos", 0) < 0.65:
                return False
        else:
            raise ValueError(f"unknown filter {name}")
    return True


def collect_trades(
    universe_rows: Sequence[dict],
    params: ReclaimParams,
    filters: Sequence[str] = (),
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    rolling_snaps=None,
    index_df: Optional[pd.DataFrame] = None,
    max_price: float = 1000.0,
    one_position: bool = False,
) -> tuple[pd.DataFrame, dict]:
    start_ts = pd.Timestamp(start, tz="Asia/Taipei") if start else None
    end_ts = pd.Timestamp(end + " 23:59:59", tz="Asia/Taipei") if end else None
    rows = []
    funnel: Dict[str, int] = defaultdict(int)
    scanned = 0
    missing = 0
    for row in universe_rows:
        df = load_bars(row["symbol"])
        scanned += 1
        if df.empty or len(df) < 40:
            missing += 1
            continue
        if end_ts is not None:
            df = df.loc[:end_ts]
        local = {}
        sigs = detect_signals(df, params, funnel=local)
        for k, v in local.items():
            funnel[k] += v
        kept: List[Signal] = []
        for sig in sigs:
            ts = df.index[sig.entry_idx]
            if start_ts is not None and ts < start_ts:
                continue
            if end_ts is not None and ts > end_ts:
                continue
            if max_price and sig.entry_price >= max_price:
                funnel["price_cap"] += 1
                continue
            if rolling_snaps is not None:
                if row["code"] not in universe_for_day(rolling_snaps, ts):
                    funnel["not_in_month_universe"] += 1
                    continue
            feat = feature_row(df, sig, index_df)
            if not pass_filters(feat, filters):
                funnel["filter_reject"] += 1
                continue
            kept.append(sig)
        trades = simulate(df, kept, params)
        last_exit = -1
        for sig, tr in zip(kept, trades):
            if one_position and tr.entry_idx <= last_exit:
                funnel["overlap_skip"] += 1
                continue
            last_exit = tr.exit_idx
            feat = feature_row(df, sig, index_df)
            costs = apply_costs(tr.entry_price, tr.exit_price)
            rows.append(
                {
                    "code": row["code"],
                    "name": row["name"],
                    "symbol": row["symbol"],
                    "entry_time": df.index[tr.entry_idx],
                    "exit_time": df.index[tr.exit_idx],
                    "entry": tr.entry_price,
                    "exit": tr.exit_price,
                    "stop": tr.stop_price,
                    "target": tr.target_price,
                    "reason": tr.exit_reason,
                    "gross_pct": costs["gross_pct"],
                    "net_pct": costs["net_pct"],
                    "fee_tax_only_pct": costs["fee_tax_only_pct"],
                    "cost_pct": costs["cost_pct"],
                    **feat,
                }
            )
    trades_df = pd.DataFrame(rows)
    if not trades_df.empty:
        trades_df = trades_df.sort_values(["entry_time", "code"]).reset_index(drop=True)
    meta = {"scanned": scanned, "missing": missing, "funnel": dict(funnel), "n": int(len(trades_df))}
    return trades_df, meta


def _pf(rets: np.ndarray) -> float:
    gains = rets[rets > 0].sum()
    losses = -rets[rets < 0].sum()
    if losses <= 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def _mdd(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = peak - equity
    return float(dd.max()) if len(dd) else 0.0


def summarize(trades: pd.DataFrame, col: str = "net_pct") -> dict:
    if trades is None or trades.empty:
        return {
            "count": 0,
            "wins": 0,
            "win_rate": 0.0,
            "avg": 0.0,
            "median": 0.0,
            "total": 0.0,
            "pf": 0.0,
            "payoff": 0.0,
            "mdd": 0.0,
            "worst": 0.0,
            "best": 0.0,
            "reasons": {},
        }
    rets = trades[col].to_numpy(float)
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    equity = np.cumsum(rets)
    payoff = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else 0.0
    reasons = Counter(trades["reason"].tolist())
    return {
        "count": int(len(rets)),
        "wins": int((rets > 0).sum()),
        "win_rate": float((rets > 0).mean() * 100.0),
        "avg": float(rets.mean()),
        "median": float(np.median(rets)),
        "total": float(rets.sum()),
        "pf": _pf(rets),
        "payoff": payoff,
        "mdd": _mdd(equity),
        "worst": float(rets.min()),
        "best": float(rets.max()),
        "reasons": dict(reasons),
        "open": int((trades["reason"] == "open").sum()),
        "closed": int((trades["reason"] != "open").sum()),
    }


def concentration(trades: pd.DataFrame, col: str = "net_pct") -> dict:
    if trades is None or trades.empty:
        return {}
    by_day = trades.groupby(trades["entry_time"].dt.date)[col].sum().sort_values(ascending=False)
    by_code = trades.groupby("code")[col].sum().sort_values(ascending=False)
    total = float(trades[col].sum())
    top5_day = float(by_day.head(5).sum())
    top5_code = float(by_code.head(5).sum())
    worst5_day = float(by_day.tail(5).sum())
    return {
        "n_days": int(by_day.shape[0]),
        "n_symbols": int(by_code.shape[0]),
        "top5_day_sum": top5_day,
        "top5_code_sum": top5_code,
        "top5_day_share": (top5_day / total) if total else None,
        "top5_code_share": (top5_code / total) if total else None,
        "worst5_day_sum": worst5_day,
        "best_day": str(by_day.index[0]),
        "best_day_pnl": float(by_day.iloc[0]),
        "worst_day": str(by_day.index[-1]),
        "worst_day_pnl": float(by_day.iloc[-1]),
        "top_days": [{"day": str(k), "pnl": float(v), "n": int((trades["entry_time"].dt.date == k).sum())} for k, v in by_day.head(8).items()],
        "top_codes": [{"code": k, "pnl": float(v), "n": int((trades["code"] == k).sum())} for k, v in by_code.head(8).items()],
        "max_trades_one_day": int(trades.groupby(trades["entry_time"].dt.date).size().max()),
        "max_trades_one_code": int(trades.groupby("code").size().max()),
    }


def bucket_table(trades: pd.DataFrame, key: str, col: str = "net_pct") -> List[dict]:
    if trades is None or trades.empty or key not in trades.columns:
        return []
    rows = []
    for name, part in trades.groupby(key, dropna=False):
        s = summarize(part, col)
        rows.append({"bucket": str(name), **{k: s[k] for k in ("count", "win_rate", "avg", "total", "pf")}})
    return rows


def quantile_buckets(trades: pd.DataFrame, key: str, q: int = 4) -> pd.Series:
    s = trades[key]
    try:
        return pd.qcut(s, q, duplicates="drop")
    except ValueError:
        return pd.Series(["all"] * len(trades), index=trades.index)


COST_NOTE = {
    "commission_each_side": COMMISSION,
    "tax_sell": TAX,
    "slippage_each_side": SLIPPAGE,
    "round_trip_approx": COMMISSION * 2 + TAX + SLIPPAGE * 2,
}
