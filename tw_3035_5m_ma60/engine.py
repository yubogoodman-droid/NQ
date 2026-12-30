"""事件回測引擎：訊號收盤確認後，下一根開盤成交；禁止未來函數。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time as dtime
from typing import Optional

import numpy as np
import pandas as pd

from .costs import CONSERVATIVE, GROSS, RETAIL, CostModel
from .signals import add_indicators, daily_frame


@dataclass
class StrategySpec:
    name: str
    exit_rule: str = "ma60_break"  # ma60_break / eod / time / atr_trail
    time_bars: Optional[int] = None
    hard_stop_pct: Optional[float] = None
    atr_stop_mult: Optional[float] = None
    trail_activate_pct: Optional[float] = None
    skip_open_until: Optional[dtime] = None  # 訊號時間 < 此時則略過
    skip_after: Optional[dtime] = None
    require_ma60_up: bool = False
    min_break_pct: Optional[float] = None
    max_break_pct: Optional[float] = None
    min_vol_ratio: Optional[float] = None
    first_of_day: bool = False
    require_daily_ma20: bool = False
    require_index_ma20: bool = False
    min_stack_spread: Optional[float] = None
    skip_gap_chase_pct: Optional[float] = None
    cooldown_bars: int = 0
    notes: str = ""
    tags: list[str] = field(default_factory=list)


def original_spec() -> StrategySpec:
    return StrategySpec(
        name="original_ma60_break",
        exit_rule="ma60_break",
        notes="原版進場 + 還原出場：收盤跌破 MA60。原 watcher 本身沒有出場規則。",
        tags=["original"],
    )


def _is_last_bar_of_day(index: pd.DatetimeIndex, j: int) -> bool:
    if j >= len(index) - 1:
        return True
    return index[j].date() != index[j + 1].date()


def _locked_limit(row: pd.Series) -> bool:
    return float(row["High"]) == float(row["Low"]) and float(row["Volume"]) <= 0


def _pass_filters(
    spec: StrategySpec,
    o: pd.DataFrame,
    i: int,
    daily: pd.DataFrame,
    index_df: Optional[pd.DataFrame],
    seen_day: set,
) -> bool:
    ts = o.index[i]
    row = o.iloc[i]
    if spec.skip_open_until and ts.time() < spec.skip_open_until:
        return False
    if spec.skip_after and ts.time() >= spec.skip_after:
        return False
    if spec.require_ma60_up:
        slope = row.get("MA60_slope6")
        if pd.isna(slope) or slope < 0:
            return False
    if spec.min_break_pct is not None:
        if pd.isna(row["break_pct"]) or row["break_pct"] < spec.min_break_pct:
            return False
    if spec.max_break_pct is not None:
        if pd.isna(row["break_pct"]) or row["break_pct"] > spec.max_break_pct:
            return False
    if spec.min_vol_ratio is not None:
        vr = row.get("vol_ratio")
        if pd.isna(vr) or vr < spec.min_vol_ratio:
            return False
    if spec.min_stack_spread is not None:
        sp = row.get("stack_spread")
        if pd.isna(sp) or sp < spec.min_stack_spread:
            return False
    if spec.first_of_day and ts.date() in seen_day:
        return False
    if spec.require_daily_ma20:
        # 只用前一交易日已收盤日線，避免當日未來
        prev_days = daily[daily.index.date < ts.date()]
        if prev_days.empty or pd.isna(prev_days["MA20"].iloc[-1]):
            return False
        if float(prev_days["Close"].iloc[-1]) <= float(prev_days["MA20"].iloc[-1]):
            return False
    if spec.require_index_ma20:
        if index_df is None or ts not in index_df.index:
            # 對齊最近一根已收盤指數 K
            loc = index_df.index.searchsorted(ts, side="right") - 1 if index_df is not None else -1
            if index_df is None or loc < 0:
                return False
            ix = index_df.iloc[loc]
        else:
            ix = index_df.loc[ts]
            if isinstance(ix, pd.DataFrame):
                ix = ix.iloc[-1]
        if pd.isna(ix.get("MA20")) or float(ix["Close"]) <= float(ix["MA20"]):
            return False
    if spec.skip_gap_chase_pct is not None and ts.time() == dtime(9, 0):
        prev = o.iloc[:i]
        prev = prev[prev.index.date < ts.date()]
        if not prev.empty:
            gap = float(row["Open"]) / float(prev["Close"].iloc[-1]) - 1.0
            if gap >= spec.skip_gap_chase_pct:
                return False
    return True


def simulate(
    raw: pd.DataFrame,
    spec: StrategySpec,
    symbol: str,
    cost: CostModel = CONSERVATIVE,
    index_df: Optional[pd.DataFrame] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> list[dict]:
    o = add_indicators(raw)
    if index_df is not None and "MA20" not in index_df.columns:
        index_df = add_indicators(index_df)
    daily = daily_frame(o)
    n = len(o)
    trades: list[dict] = []
    i = 0
    cooldown_until = -1
    seen_day: set = set()
    start_ts = pd.Timestamp(start) if start else None
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1) if end else None

    while i < n - 1:
        ts = o.index[i]
        if start_ts is not None and ts < start_ts:
            i += 1
            continue
        if end_ts is not None and ts > end_ts:
            break
        if i < cooldown_until:
            i += 1
            continue
        if not bool(o["sig"].iloc[i]):
            i += 1
            continue
        if not _pass_filters(spec, o, i, daily, index_df, seen_day):
            i += 1
            continue

        entry_i = i + 1
        if entry_i >= n:
            break
        # 樣本外切段：進場必須仍落在允許區間
        if end_ts is not None and o.index[entry_i] > end_ts:
            break
        entry_row = o.iloc[entry_i]
        if _locked_limit(entry_row):
            i += 1
            continue

        raw_entry = float(entry_row["Open"])
        entry_time = o.index[entry_i]
        signal_time = ts
        atr = float(o["ATR14"].iloc[i]) if pd.notna(o["ATR14"].iloc[i]) else np.nan
        stop_px = None
        if spec.hard_stop_pct is not None:
            stop_px = raw_entry * (1.0 - spec.hard_stop_pct)
        if spec.atr_stop_mult is not None and np.isfinite(atr):
            atr_stop = raw_entry - spec.atr_stop_mult * atr
            stop_px = atr_stop if stop_px is None else max(stop_px, atr_stop)

        exit_i = None
        reason = None
        raw_exit = None
        exit_time = None
        peak = raw_entry
        for j in range(entry_i, n):
            bar = o.iloc[j]
            peak = max(peak, float(bar["High"]))
            # 硬停損：當根最低價觸及
            if stop_px is not None and float(bar["Low"]) <= stop_px:
                exit_i = j
                reason = "stop"
                # 停損以當根觸價；若開盤已跳空穿過停損，用開盤
                raw_exit = float(bar["Open"]) if float(bar["Open"]) < stop_px else float(stop_px)
                exit_time = o.index[j]
                break
            if spec.trail_activate_pct is not None and (peak / raw_entry - 1.0) >= spec.trail_activate_pct:
                trail_on = True
                if spec.atr_stop_mult is not None and np.isfinite(atr):
                    stop_px = max(stop_px or 0.0, peak - spec.atr_stop_mult * atr)
            last = _is_last_bar_of_day(o.index, j)
            held = j - entry_i + 1
            if spec.exit_rule == "ma60_break" and pd.notna(bar["MA60"]) and float(bar["Close"]) < float(bar["MA60"]):
                exit_i = j
                reason = "ma60_break"
                break
            if spec.time_bars and spec.exit_rule in {"time", "atr_trail"} and held >= spec.time_bars:
                exit_i = j
                reason = "time"
                break
            if spec.exit_rule == "eod" and last:
                exit_i = j
                reason = "eod"
                break
        else:
            j = n - 1
            exit_i = n - 1
            reason = "data_end"
            bar = o.iloc[exit_i]

        if reason == "stop":
            pass
        elif reason == "eod" or exit_i >= n - 1 or _is_last_bar_of_day(o.index, exit_i) and reason in {"eod", "data_end"}:
            raw_exit = float(o["Close"].iloc[exit_i])
            exit_time = o.index[exit_i]
        else:
            # 收盤確認出場後，下一根開盤賣
            if exit_i + 1 < n:
                raw_exit = float(o["Open"].iloc[exit_i + 1])
                exit_time = o.index[exit_i + 1]
            else:
                raw_exit = float(o["Close"].iloc[exit_i])
                exit_time = o.index[exit_i]

        same_day = entry_time.date() == pd.Timestamp(exit_time).date()
        packed = cost.net_return(symbol, raw_entry, raw_exit, same_day)
        gross_pack = GROSS.net_return(symbol, raw_entry, raw_exit, same_day)
        trades.append(
            {
                "symbol": symbol,
                "spec": spec.name,
                "signal_time": str(signal_time),
                "entry_time": str(entry_time),
                "exit_time": str(exit_time),
                "entry_raw": raw_entry,
                "exit_raw": raw_exit,
                "reason": reason,
                "bars_held": int(exit_i - entry_i + 1),
                "same_day": bool(same_day),
                "gross_return": packed["gross_return"],
                "net_return": packed["net_return"],
                "fee_pct": packed["fee_pct"],
                "tax_pct": packed["tax_pct"],
                "slip_pct": packed["slip_pct"],
                "buy_fill": packed["buy_fill"],
                "sell_fill": packed["sell_fill"],
                "signal_close": float(o["Close"].iloc[i]),
                "ma60": float(o["MA60"].iloc[i]),
                "break_pct": float(o["break_pct"].iloc[i]) if pd.notna(o["break_pct"].iloc[i]) else None,
                "stack_spread": float(o["stack_spread"].iloc[i]) if pd.notna(o["stack_spread"].iloc[i]) else None,
                "ma60_slope6_pct": float(o["MA60_slope6_pct"].iloc[i]) if pd.notna(o["MA60_slope6_pct"].iloc[i]) else None,
                "vol_ratio": float(o["vol_ratio"].iloc[i]) if pd.notna(o["vol_ratio"].iloc[i]) else None,
                "hour": int(signal_time.hour),
                "cost_model": cost.name,
            }
        )
        seen_day.add(signal_time.date())
        cooldown_until = exit_i + 1 + spec.cooldown_bars
        i = max(exit_i + 1, i + 1)
    return trades


def event_study(raw: pd.DataFrame, horizons: tuple[int, ...] = (1, 3, 6, 12, 24)) -> pd.DataFrame:
    o = add_indicators(raw)
    rows = []
    idx = o.index
    for i, ts in enumerate(idx):
        if not bool(o["sig"].iloc[i]):
            continue
        close = float(o["Close"].iloc[i])
        rec = {
            "signal_time": str(ts),
            "close": close,
            "ma5": float(o["MA5"].iloc[i]),
            "ma10": float(o["MA10"].iloc[i]),
            "ma20": float(o["MA20"].iloc[i]),
            "ma60": float(o["MA60"].iloc[i]),
            "break_pct": float(o["break_pct"].iloc[i]),
            "stack_spread": float(o["stack_spread"].iloc[i]),
            "ma60_slope6_pct": float(o["MA60_slope6_pct"].iloc[i]) if pd.notna(o["MA60_slope6_pct"].iloc[i]) else None,
            "vol_ratio": float(o["vol_ratio"].iloc[i]) if pd.notna(o["vol_ratio"].iloc[i]) else None,
            "hour": int(ts.hour),
        }
        day = ts.date()
        day_bars = o[o.index.date == day]
        rec["fwd_eod"] = float(day_bars["Close"].iloc[-1] / close - 1.0)
        later = o[o.index.date > day]
        rec["fwd_nd_open"] = float(later["Open"].iloc[0] / close - 1.0) if len(later) else None
        rec["fwd_nd_close"] = (
            float(o[o.index.date == later.index[0].date()]["Close"].iloc[-1] / close - 1.0) if len(later) else None
        )
        for h in horizons:
            rec[f"fwd_{h}"] = float(o["Close"].iloc[i + h] / close - 1.0) if i + h < len(o) else None
        # MAE/MFE 12
        w = o.iloc[i + 1 : i + 13]
        rec["mfe_12"] = float(w["High"].max() / close - 1.0) if len(w) else None
        rec["mae_12"] = float(w["Low"].min() / close - 1.0) if len(w) else None
        # bars until close < MA60
        hold = None
        ret = None
        for j in range(i + 1, len(o)):
            if pd.notna(o["MA60"].iloc[j]) and float(o["Close"].iloc[j]) < float(o["MA60"].iloc[j]):
                hold = j - i
                ret = float(o["Close"].iloc[j] / close - 1.0)
                break
        rec["bars_to_ma60_loss"] = hold
        rec["ret_to_ma60_loss"] = ret
        rec["fail_within_3"] = bool(hold is not None and hold <= 3)
        rows.append(rec)
    return pd.DataFrame(rows)


def candidate_specs() -> list[StrategySpec]:
    """預先登記的優化候選。只允許用樣本內挑選，禁止看完樣本外再改名單。"""
    base = original_spec()
    specs = [
        base,
        StrategySpec(name="orig_eod", exit_rule="eod", notes="原版進場，當日最後一根收盤平倉", tags=["exit"]),
        StrategySpec(name="orig_time12", exit_rule="time", time_bars=12, notes="原版進場，持有 12 根", tags=["exit"]),
        StrategySpec(name="orig_time24", exit_rule="time", time_bars=24, notes="原版進場，持有 24 根", tags=["exit"]),
        StrategySpec(
            name="orig_stop15",
            exit_rule="ma60_break",
            hard_stop_pct=0.015,
            notes="MA60 失效 + 1.5% 硬停損",
            tags=["exit"],
        ),
        StrategySpec(
            name="orig_atr_trail",
            exit_rule="atr_trail",
            atr_stop_mult=2.0,
            trail_activate_pct=0.015,
            time_bars=36,
            notes="2 ATR 停損，浮盈 1.5% 後移動停損，最長 36 根",
            tags=["exit"],
        ),
        StrategySpec(name="skip_open_0920", skip_open_until=dtime(9, 20), notes="避開 09:00–09:15 開盤噪音", tags=["filter"]),
        StrategySpec(name="skip_late_1245", skip_after=dtime(12, 45), notes="不做 12:45 之後訊號，降低隔夜缺口", tags=["filter"]),
        StrategySpec(name="ma60_up", require_ma60_up=True, notes="MA60 近 6 根斜率不為負", tags=["filter"]),
        StrategySpec(name="break_30bp", min_break_pct=0.003, notes="站上 MA60 至少 0.3%，減少貼線穿越", tags=["filter"]),
        StrategySpec(name="no_chase_2pct", max_break_pct=0.02, notes="突破幅度超過 2% 不追", tags=["filter"]),
        StrategySpec(name="vol_12", min_vol_ratio=1.2, notes="量能大於近 20 根均量 1.2 倍", tags=["filter"]),
        StrategySpec(name="first_of_day", first_of_day=True, notes="每日只做第一個訊號", tags=["filter"]),
        StrategySpec(name="daily_ma20", require_daily_ma20=True, notes="前一日收盤在日線 MA20 之上", tags=["filter"]),
        StrategySpec(name="index_ma20", require_index_ma20=True, notes="加權 5 分 K 收盤在 MA20 之上", tags=["filter"]),
        StrategySpec(name="stack_30bp", min_stack_spread=0.003, notes="MA5 相對 MA20 張開至少 0.3%", tags=["filter"]),
        StrategySpec(name="skip_gap2", skip_gap_chase_pct=0.02, notes="開盤跳空 ≥2% 不做 09:00 追價", tags=["filter"]),
        StrategySpec(
            name="combo_trend_stop",
            require_ma60_up=True,
            hard_stop_pct=0.015,
            skip_open_until=dtime(9, 20),
            notes="MA60 向上 + 避開開盤 + 1.5% 停損",
            tags=["combo"],
        ),
        StrategySpec(
            name="combo_daily_first_stop",
            require_daily_ma20=True,
            first_of_day=True,
            hard_stop_pct=0.015,
            notes="日線多頭 + 每日首訊號 + 1.5% 停損",
            tags=["combo"],
        ),
        StrategySpec(
            name="combo_index_break_eod",
            require_index_ma20=True,
            min_break_pct=0.003,
            exit_rule="eod",
            notes="大盤在 MA20 上 + 有效突破 + 當沖平倉",
            tags=["combo"],
        ),
        StrategySpec(
            name="combo_nochase_atr",
            max_break_pct=0.02,
            skip_gap_chase_pct=0.02,
            exit_rule="atr_trail",
            atr_stop_mult=2.0,
            trail_activate_pct=0.015,
            time_bars=36,
            notes="不追價 + ATR 移動停損",
            tags=["combo"],
        ),
    ]
    return specs


COST_MODELS = {
    "gross": GROSS,
    "conservative": CONSERVATIVE,
    "retail": RETAIL,
}
