"""台股 5 分 K 站上 MA240：訊號、回測、績效。已收盤 K，無未來函數，不含下單。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
from typing import Iterable

import numpy as np
import pandas as pd

from costs import COMMISSION_DISCOUNT, COMMISSION_RATE, round_trip_net_return

MA_WINDOWS = (5, 10, 20, 240)


def add_mas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"].astype(float)
    for n in MA_WINDOWS:
        out[f"ma{n}"] = close.rolling(n, min_periods=n).mean()
    vol = out["volume"].astype(float)
    out["vol_ma20"] = vol.rolling(20, min_periods=10).mean()
    out["ma240_slope6"] = out["ma240"] - out["ma240"].shift(6)
    return out


@dataclass
class SignalRule:
    name: str = "original"
    require_stack: bool = True
    skip_gap: bool = False
    last_entry: time | None = None
    first_entry: time | None = None
    min_ma240_slope: float | None = None
    max_ext_pct: float | None = None
    min_close_loc: float | None = None
    min_vol_ratio: float | None = None
    require_index_above_ma: bool = False
    require_index_day_up: bool = False
    min_ma_spread_pct: float | None = None


@dataclass
class ExitRule:
    name: str = "eod"
    hold: str = "eod"  # eod | next_open | next_close | bars
    bars: int = 12
    stop_pct: float | None = None
    stop_signal_low: bool = False
    take_pct: float | None = None
    exit_below_ma240: bool = False


@dataclass
class ExecRule:
    entry_fill: str = "signal_close"  # signal_close | next_open
    commission_mult: float = 1.0
    slippage_ticks: int = 1


def _bar_time(ts: pd.Timestamp) -> time:
    return time(int(ts.hour), int(ts.minute))


def detect_day_signal(
    df: pd.DataFrame,
    day: date,
    rule: SignalRule,
    index_df: pd.DataFrame | None = None,
) -> dict | None:
    """當日第一筆符合條件的已收盤訊號。df 必須已含均線，且只含當日及以前的 K。"""
    if df is None or len(df) < 241:
        return None
    idx = [i for i in range(1, len(df)) if df.index[i].date() == day]
    for i in idx:
        r = df.iloc[i]
        p = df.iloc[i - 1]
        if pd.isna(r.ma240) or pd.isna(r.ma20) or pd.isna(p.close):
            continue
        # 原版：當根收盤 > 當根 MA240，且前一根收盤 <= 當根 MA240
        crossed = float(r.close) > float(r.ma240) and float(p.close) <= float(r.ma240)
        if not crossed:
            continue
        if rule.require_stack and not (float(r.ma5) > float(r.ma10) > float(r.ma20)):
            continue
        gap = df.index[i - 1].date() != day
        if rule.skip_gap and gap:
            continue
        bt = _bar_time(df.index[i])
        if rule.first_entry and bt < rule.first_entry:
            continue
        if rule.last_entry and bt > rule.last_entry:
            continue
        if rule.min_ma240_slope is not None:
            if pd.isna(r.ma240_slope6) or float(r.ma240_slope6) < rule.min_ma240_slope:
                continue
        ext = (float(r.close) / float(r.ma240) - 1.0) * 100.0
        if rule.max_ext_pct is not None and ext > rule.max_ext_pct:
            continue
        hl = float(r.high) - float(r.low)
        loc = 1.0 if hl <= 0 else (float(r.close) - float(r.low)) / hl
        if rule.min_close_loc is not None and loc < rule.min_close_loc:
            continue
        vol_ratio = np.nan
        if pd.notna(r.vol_ma20) and float(r.vol_ma20) > 0:
            vol_ratio = float(r.volume) / float(r.vol_ma20)
        if rule.min_vol_ratio is not None and (pd.isna(vol_ratio) or vol_ratio < rule.min_vol_ratio):
            continue
        spread = (float(r.ma5) - float(r.ma20)) / float(r.close) * 100.0
        if rule.min_ma_spread_pct is not None and spread < rule.min_ma_spread_pct:
            continue

        idx_close = idx_ma = idx_day_ret = np.nan
        if index_df is not None and len(index_df):
            ihit = index_df[index_df.index <= df.index[i]]
            if len(ihit):
                ir = ihit.iloc[-1]
                idx_close = float(ir.close)
                idx_ma = float(ir.ma240) if pd.notna(getattr(ir, "ma240", np.nan)) else np.nan
                day_bars = ihit[ihit.index.date == day]
                if len(day_bars):
                    idx_day_ret = float(ir.close / float(day_bars.open.iloc[0]) - 1.0) * 100.0
        if rule.require_index_above_ma and (pd.isna(idx_ma) or float(idx_close) <= float(idx_ma)):
            continue
        if rule.require_index_day_up and (pd.isna(idx_day_ret) or float(idx_day_ret) < 0):
            continue

        return {
            "i": i,
            "time": df.index[i],
            "close": float(r.close),
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "prev_close": float(p.close),
            "ma240": float(r.ma240),
            "ma5": float(r.ma5),
            "ma10": float(r.ma10),
            "ma20": float(r.ma20),
            "gap": bool(gap),
            "ext_pct": ext,
            "close_loc": loc,
            "vol_ratio": None if pd.isna(vol_ratio) else float(vol_ratio),
            "ma_spread_pct": spread,
            "ma240_slope6": None if pd.isna(r.ma240_slope6) else float(r.ma240_slope6),
            "index_close": None if pd.isna(idx_close) else float(idx_close),
            "index_ma240": None if pd.isna(idx_ma) else float(idx_ma),
            "index_day_ret": None if pd.isna(idx_day_ret) else float(idx_day_ret),
        }
    return None


def _next_session_bars(df: pd.DataFrame, day: date) -> pd.DataFrame:
    later = df[pd.Index(df.index.date) > day]
    if later.empty:
        return later
    nxt = later.index[0].date()
    return later[later.index.date == nxt]


def simulate_trade(df: pd.DataFrame, sig: dict, exit_rule: ExitRule, exec_rule: ExecRule) -> dict | None:
    i = int(sig["i"])
    day = sig["time"].date()

    if exec_rule.entry_fill == "next_open":
        if i + 1 >= len(df):
            return None
        entry_ts = df.index[i + 1]
        if exit_rule.hold == "eod" and entry_ts.date() != day:
            return None
        entry_raw = float(df.iloc[i + 1].open)
        path = df.iloc[i + 1 :]
    else:
        entry_ts = sig["time"]
        entry_raw = float(sig["close"])
        path = df.iloc[i + 1 :]

    if entry_raw <= 0:
        return None

    if exit_rule.hold == "eod":
        path = path[path.index.date == day]
        if path.empty:
            return _pack_exit(
                sig, entry_ts, entry_raw, entry_ts, entry_raw, "eod_same_bar", 0.0, 0.0, True, exec_rule
            )
    elif exit_rule.hold == "next_open":
        nxt = _next_session_bars(df, day)
        if nxt.empty:
            return None
        same = path[path.index.date == day]
        path = pd.concat([same, nxt.iloc[:1]])
    elif exit_rule.hold == "next_close":
        nxt = _next_session_bars(df, day)
        if nxt.empty:
            return None
        same = path[path.index.date == day]
        path = pd.concat([same, nxt])
    elif exit_rule.hold == "bars":
        path = path.iloc[: exit_rule.bars]
        if path.empty:
            return None
    else:
        raise ValueError(exit_rule.hold)

    stop_px = None
    if exit_rule.stop_pct is not None:
        stop_px = entry_raw * (1.0 - float(exit_rule.stop_pct))
    if exit_rule.stop_signal_low:
        sig_low = float(sig["low"])
        if sig_low < entry_raw:
            stop_px = sig_low if stop_px is None else max(sig_low, stop_px)
        elif stop_px is None:
            stop_px = entry_raw * 0.988
    take_px = entry_raw * (1.0 + float(exit_rule.take_pct)) if exit_rule.take_pct is not None else None

    exit_ts = path.index[-1]
    exit_raw = float(path.close.iloc[-1])
    reason = {"eod": "eod", "next_open": "next_open", "next_close": "next_close", "bars": "time"}[exit_rule.hold]
    mfe = (float(path.high.max()) / entry_raw - 1.0) * 100.0
    mae = (float(path.low.min()) / entry_raw - 1.0) * 100.0

    for ts, row in path.iterrows():
        # 同一根 K 先判停損，再判跌破均線，再判停利（保守）
        if stop_px is not None and float(row.low) <= stop_px:
            fill = float(row.open) if float(row.open) <= stop_px else float(stop_px)
            exit_ts, exit_raw, reason = ts, fill, "stop"
            break
        if exit_rule.exit_below_ma240 and pd.notna(row.ma240) and float(row.close) < float(row.ma240):
            exit_ts, exit_raw, reason = ts, float(row.close), "ma240_close"
            break
        if take_px is not None and float(row.high) >= take_px:
            fill = float(row.open) if float(row.open) >= take_px else float(take_px)
            exit_ts, exit_raw, reason = ts, fill, "take"
            break

    daytrade = exit_ts.date() == pd.Timestamp(entry_ts).date()
    return _pack_exit(sig, entry_ts, entry_raw, exit_ts, exit_raw, reason, mfe, mae, daytrade, exec_rule)


def _pack_exit(sig, entry_ts, entry_raw, exit_ts, exit_raw, reason, mfe, mae, daytrade, exec_rule: ExecRule) -> dict:
    costs = round_trip_net_return(
        entry_raw,
        exit_raw,
        daytrade=daytrade,
        commission_rate=COMMISSION_RATE,
        commission_mult=exec_rule.commission_mult,
        slippage_ticks=exec_rule.slippage_ticks,
    )
    costs_disc = round_trip_net_return(
        entry_raw,
        exit_raw,
        daytrade=daytrade,
        commission_rate=COMMISSION_RATE,
        commission_mult=COMMISSION_DISCOUNT,
        slippage_ticks=exec_rule.slippage_ticks,
    )
    out = dict(sig)
    out.update(
        {
            "entry_time": entry_ts,
            "entry": float(entry_raw),
            "exit_time": exit_ts,
            "exit": float(exit_raw),
            "exit_reason": reason,
            "mfe_pct": float(mfe),
            "mae_pct": float(mae),
            "daytrade": bool(daytrade),
            "gross_ret_pct": costs["gross_ret"] * 100.0,
            "net_ret_pct": costs["net_ret"] * 100.0,
            "net_ret_disc_pct": costs_disc["net_ret"] * 100.0,
            "entry_fill": costs["entry_fill"],
            "exit_fill": costs["exit_fill"],
            "tax_rate": costs["tax_rate"],
        }
    )
    return out


def _universe_stocks(universes: dict, day: date) -> list[dict]:
    key = day if day in universes else day.isoformat()
    uni = universes[key]
    if isinstance(uni, dict) and "stocks" in uni:
        return uni["stocks"]
    return uni


def _index_features(index_df: pd.DataFrame | None, ts: pd.Timestamp, day: date) -> tuple[float, float, float]:
    idx_close = idx_ma = idx_day_ret = np.nan
    if index_df is None or index_df.empty:
        return idx_close, idx_ma, idx_day_ret
    ihit = index_df[index_df.index <= ts]
    if ihit.empty:
        return idx_close, idx_ma, idx_day_ret
    ir = ihit.iloc[-1]
    idx_close = float(ir.close)
    idx_ma = float(ir.ma240) if pd.notna(ir.ma240) else np.nan
    day_bars = ihit[ihit.index.date == day]
    if len(day_bars):
        idx_day_ret = float(ir.close / float(day_bars.open.iloc[0]) - 1.0) * 100.0
    return idx_close, idx_ma, idx_day_ret


def first_signal_fast(
    df: pd.DataFrame,
    day: date,
    rule: SignalRule,
    index_df: pd.DataFrame | None = None,
) -> dict | None:
    """向量化找出當日第一筆符合條件的已收盤訊號。"""
    if df is None or len(df) < 241:
        return None
    day_mask = np.array([ts.date() == day for ts in df.index])
    if day_mask.sum() < 10:
        return None
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    crossed = (close > df["ma240"]) & (prev_close <= df["ma240"]) & df["ma240"].notna() & df["ma20"].notna()
    if rule.require_stack:
        crossed = crossed & (df["ma5"] > df["ma10"]) & (df["ma10"] > df["ma20"])
    prev_day = pd.Series([ts.date() for ts in df.index], index=df.index).shift(1)
    gap = prev_day != day
    if rule.skip_gap:
        crossed = crossed & ~gap
    minutes = df.index.hour * 60 + df.index.minute
    if rule.first_entry is not None:
        crossed = crossed & (minutes >= rule.first_entry.hour * 60 + rule.first_entry.minute)
    if rule.last_entry is not None:
        crossed = crossed & (minutes <= rule.last_entry.hour * 60 + rule.last_entry.minute)
    if rule.min_ma240_slope is not None:
        crossed = crossed & (df["ma240_slope6"] >= rule.min_ma240_slope)
    ext = (close / df["ma240"] - 1.0) * 100.0
    if rule.max_ext_pct is not None:
        crossed = crossed & (ext <= rule.max_ext_pct)
    hl = (df["high"] - df["low"]).astype(float)
    loc = np.where(hl <= 0, 1.0, (close - df["low"]) / hl)
    if rule.min_close_loc is not None:
        crossed = crossed & (loc >= rule.min_close_loc)
    vol_ratio = df["volume"].astype(float) / df["vol_ma20"].replace(0, np.nan)
    if rule.min_vol_ratio is not None:
        crossed = crossed & (vol_ratio >= rule.min_vol_ratio)
    spread = (df["ma5"] - df["ma20"]) / close * 100.0
    if rule.min_ma_spread_pct is not None:
        crossed = crossed & (spread >= rule.min_ma_spread_pct)

    cand = np.where(day_mask & crossed.fillna(False).to_numpy())[0]
    for i in cand:
        if i < 1:
            continue
        ts = df.index[i]
        idx_close, idx_ma, idx_day_ret = _index_features(index_df, ts, day)
        if rule.require_index_above_ma and (pd.isna(idx_ma) or idx_close <= idx_ma):
            continue
        if rule.require_index_day_up and (pd.isna(idx_day_ret) or idx_day_ret < 0):
            continue
        r = df.iloc[i]
        p = df.iloc[i - 1]
        vr = vol_ratio.iloc[i]
        return {
            "i": int(i),
            "time": ts,
            "close": float(r.close),
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "prev_close": float(p.close),
            "ma240": float(r.ma240),
            "ma5": float(r.ma5),
            "ma10": float(r.ma10),
            "ma20": float(r.ma20),
            "gap": bool(gap.iloc[i]),
            "ext_pct": float(ext.iloc[i]),
            "close_loc": float(loc[i]),
            "vol_ratio": None if pd.isna(vr) else float(vr),
            "ma_spread_pct": float(spread.iloc[i]),
            "ma240_slope6": None if pd.isna(r.ma240_slope6) else float(r.ma240_slope6),
            "index_close": None if pd.isna(idx_close) else float(idx_close),
            "index_ma240": None if pd.isna(idx_ma) else float(idx_ma),
            "index_day_ret": None if pd.isna(idx_day_ret) else float(idx_day_ret),
        }
    return None


def scan_universe_day(
    day: date,
    stocks: list[dict],
    data: dict[str, pd.DataFrame],
    prepared: dict[str, pd.DataFrame],
    rule: SignalRule,
    index_prepared: pd.DataFrame | None,
) -> tuple[list[dict], int]:
    sigs = []
    skipped = 0
    for stock in stocks:
        df = prepared.get(stock["symbol"])
        if df is None or stock["symbol"] not in data:
            skipped += 1
            continue
        work = df[df.index.date <= day]
        day_n = int((work.index.date == day).sum())
        if len(work) < 241 or day_n < 10:
            skipped += 1
            continue
        sig = first_signal_fast(work, day, rule, index_prepared)
        if not sig:
            continue
        sig.update({k: stock[k] for k in ("rank", "code", "name", "market", "symbol", "turnover")})
        sig["date"] = day.isoformat()
        sigs.append(sig)
    sigs.sort(key=lambda s: (s["time"], s["rank"]))
    return sigs, skipped


def run_backtest(
    sessions: Iterable[date],
    universes: dict,
    data: dict[str, pd.DataFrame],
    prepared: dict[str, pd.DataFrame],
    rule: SignalRule,
    exit_rule: ExitRule,
    exec_rule: ExecRule,
    index_prepared: pd.DataFrame | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> pd.DataFrame:
    rows = []
    skipped_total = 0
    for day in sessions:
        if date_from and day < date_from:
            continue
        if date_to and day > date_to:
            continue
        uni = _universe_stocks(universes, day)
        sigs, skipped = scan_universe_day(day, uni, data, prepared, rule, index_prepared)
        skipped_total += skipped
        for sig in sigs:
            trade = simulate_trade(prepared[sig["symbol"]], sig, exit_rule, exec_rule)
            if trade is None:
                continue
            trade["universe_n"] = len(uni)
            rows.append(trade)
    out = pd.DataFrame(rows)
    out.attrs["skipped"] = skipped_total
    return out


def prepare_all(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {sym: add_mas(df) for sym, df in data.items()}


def metrics(trades: pd.DataFrame, ret_col: str = "net_ret_pct") -> dict:
    empty = {
        "n": 0,
        "win_rate": None,
        "avg_win": None,
        "avg_loss": None,
        "payoff": None,
        "profit_factor": None,
        "avg_ret": None,
        "median_ret": None,
        "sum_ret": None,
        "mdd": None,
        "worst": None,
        "best": None,
        "n_days": 0,
        "n_symbols": 0,
        "zero": 0,
    }
    if trades is None or len(trades) == 0:
        return empty
    r = trades[ret_col].astype(float)
    wins = r[r > 0]
    losses = r[r < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float((-losses).sum()) if len(losses) else 0.0
    sort_cols = ["entry_time"] + (["rank"] if "rank" in trades.columns else [])
    chrono = trades.sort_values(sort_cols).reset_index(drop=True)
    equity = chrono[ret_col].astype(float).cumsum()
    peak = equity.cummax()
    dd = equity - peak
    return {
        "n": int(len(trades)),
        "win_rate": round(float((r > 0).mean() * 100.0), 2),
        "avg_win": None if wins.empty else round(float(wins.mean()), 4),
        "avg_loss": None if losses.empty else round(float(losses.mean()), 4),
        "payoff": None if wins.empty or losses.empty else round(float(wins.mean() / abs(losses.mean())), 4),
        "profit_factor": None if gl == 0 else round((gp / gl), 4),
        "avg_ret": round(float(r.mean()), 4),
        "median_ret": round(float(r.median()), 4),
        "sum_ret": round(float(r.sum()), 4),
        "mdd": round(float(dd.min()) if len(dd) else 0.0, 4),
        "worst": round(float(r.min()), 4),
        "best": round(float(r.max()), 4),
        "n_days": int(trades["date"].nunique()) if "date" in trades.columns else None,
        "n_symbols": int(trades["code"].nunique()) if "code" in trades.columns else None,
        "zero": int((r == 0).sum()),
    }


def concentration(trades: pd.DataFrame, ret_col: str = "net_ret_pct") -> dict:
    if trades is None or len(trades) == 0:
        return {}
    by_day = trades.groupby("date")[ret_col].agg(["count", "sum", "mean"]).sort_values("sum")
    by_sym = trades.groupby(["code", "name"])[ret_col].agg(["count", "sum", "mean"]).sort_values("sum")
    total = float(trades[ret_col].sum())
    top_days = trades.groupby("date")[ret_col].sum().sort_values(ascending=False)
    top_syms = trades.groupby("code")[ret_col].sum().sort_values(ascending=False)

    def share(series, k):
        if abs(total) < 1e-12:
            return None
        return round(float(series.head(k).sum() / total * 100.0), 2)

    worst_day = by_day.iloc[0]
    best_day = by_day.iloc[-1]
    day_counts = trades.groupby("date").size()
    return {
        "top5_day_pnl_share_pct": share(top_days, 5),
        "top5_symbol_pnl_share_pct": share(top_syms, 5),
        "best_day": {"date": str(best_day.name), "n": int(best_day["count"]), "sum": round(float(best_day["sum"]), 4)},
        "worst_day": {"date": str(worst_day.name), "n": int(worst_day["count"]), "sum": round(float(worst_day["sum"]), 4)},
        "best_symbols": [
            {"code": c, "name": n, "n": int(v["count"]), "sum": round(float(v["sum"]), 4)}
            for (c, n), v in by_sym.tail(5).iloc[::-1].iterrows()
        ],
        "worst_symbols": [
            {"code": c, "name": n, "n": int(v["count"]), "sum": round(float(v["sum"]), 4)}
            for (c, n), v in by_sym.head(5).iterrows()
        ],
        "trades_per_day_mean": round(float(day_counts.mean()), 2),
        "trades_per_day_max": int(day_counts.max()),
        "positive_days": int((trades.groupby("date")[ret_col].sum() > 0).sum()),
        "negative_days": int((trades.groupby("date")[ret_col].sum() < 0).sum()),
    }


def slice_metrics(trades: pd.DataFrame) -> dict:
    return {
        "gross": metrics(trades, "gross_ret_pct"),
        "net": metrics(trades, "net_ret_pct"),
        "net_discount": metrics(trades, "net_ret_disc_pct"),
        "concentration_net": concentration(trades, "net_ret_pct"),
    }
