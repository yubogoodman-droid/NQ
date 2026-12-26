#!/usr/bin/env python3
"""事先登記的優化濾網。參數只允許在樣本內挑選。"""

from __future__ import annotations

from typing import Callable

import numpy as np


def _finite(x) -> bool:
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def make_filter(spec: dict) -> Callable[[dict], bool]:
    def _ok(feat: dict) -> bool:
        hour = int(feat["hour"])
        minute = int(feat.get("minute") or 0)
        if spec.get("skip_open") and hour == 9:
            return False
        if spec.get("skip_close") and (hour >= 13):
            return False
        if spec.get("hours") is not None and hour not in spec["hours"]:
            return False
        max_ext = spec.get("max_ext")
        if max_ext is not None:
            if not _finite(feat.get("ext_ma60")) or float(feat["ext_ma60"]) > max_ext:
                return False
        min_ext = spec.get("min_ext")
        if min_ext is not None:
            if not _finite(feat.get("ext_ma60")) or float(feat["ext_ma60"]) < min_ext:
                return False
        min_vol = spec.get("min_vol")
        if min_vol is not None:
            # 13:30 Yahoo 常為 0 量，量能條件直接否決。
            if hour == 13 and minute >= 30:
                return False
            if not _finite(feat.get("vol_ratio")) or float(feat["vol_ratio"]) < min_vol:
                return False
        max_vol = spec.get("max_vol")
        if max_vol is not None:
            if _finite(feat.get("vol_ratio")) and float(feat["vol_ratio"]) > max_vol:
                return False
        min_pos = spec.get("min_close_pos")
        if min_pos is not None:
            if not _finite(feat.get("close_pos")) or float(feat["close_pos"]) < min_pos:
                return False
        if spec.get("ma60_up"):
            if not _finite(feat.get("ma60_slope")) or float(feat["ma60_slope"]) <= 0:
                return False
        min_below = spec.get("min_below")
        if min_below is not None and float(feat.get("bars_below_ma60") or 0) < min_below:
            return False
        if spec.get("index_ma20"):
            if feat.get("index_above_ma20") is not True:
                return False
        if spec.get("index_ma60"):
            if feat.get("index_above_ma60") is not True:
                return False
        if spec.get("index_ret5_nonneg"):
            if not _finite(feat.get("index_ret5")) or float(feat["index_ret5"]) < 0:
                return False
        return True

    return _ok


# 樣本內候選：每個都有交易邏輯，禁止事後再發明新規則去擬合樣本外。
CANDIDATES = [
    {
        "id": "orig_hold5",
        "label": "原版訊號 + 持有5日",
        "filter": {},
        "exit_mode": "hold_5d",
    },
    {
        "id": "mkt_ma20",
        "label": "加權站上MA20 + 持有5日",
        "filter": {"index_ma20": True},
        "exit_mode": "hold_5d",
    },
    {
        "id": "mkt_ret5",
        "label": "加權近5根報酬>=0 + 持有5日",
        "filter": {"index_ret5_nonneg": True},
        "exit_mode": "hold_5d",
    },
    {
        "id": "no_chase_3pct",
        "label": "站上MA60幅度<=3% + 持有5日",
        "filter": {"max_ext": 0.03},
        "exit_mode": "hold_5d",
    },
    {
        "id": "no_chase_2pct",
        "label": "站上MA60幅度<=2% + 持有5日",
        "filter": {"max_ext": 0.02},
        "exit_mode": "hold_5d",
    },
    {
        "id": "vol_1_2",
        "label": "量能>=1.2倍 + 持有5日",
        "filter": {"min_vol": 1.2},
        "exit_mode": "hold_5d",
    },
    {
        "id": "skip_late",
        "label": "不做13:00後訊號 + 持有5日",
        "filter": {"skip_close": True},
        "exit_mode": "hold_5d",
    },
    {
        "id": "ma60_up",
        "label": "MA60上彎 + 持有5日",
        "filter": {"ma60_up": True},
        "exit_mode": "hold_5d",
    },
    {
        "id": "fresh_reclaim",
        "label": "先前至少3根在MA60下 + 持有5日",
        "filter": {"min_below": 3},
        "exit_mode": "hold_5d",
    },
    {
        "id": "close_pos_65",
        "label": "收盤位置>=65% + 持有5日",
        "filter": {"min_close_pos": 0.65},
        "exit_mode": "hold_5d",
    },
    {
        "id": "stop4_time20",
        "label": "原版訊號 + 停損4% / 最多20根",
        "filter": {},
        "exit_mode": "risk",
        "stop_pct": 0.04,
        "time_bars": 20,
    },
    {
        "id": "stop4_tp6_time20",
        "label": "原版訊號 + 停損4% / 停利6% / 最多20根",
        "filter": {},
        "exit_mode": "risk",
        "stop_pct": 0.04,
        "target_pct": 0.06,
        "time_bars": 20,
    },
    {
        "id": "trail_ma20",
        "label": "原版訊號 + 收盤跌破MA20出場 / 停損5%",
        "filter": {},
        "exit_mode": "risk",
        "stop_pct": 0.05,
        "trail_ma": 20,
        "time_bars": 30,
    },
    {
        "id": "combo_mkt_ext_stop",
        "label": "大盤MA20 + 乖離<=3% + 停損4% / 20根",
        "filter": {"index_ma20": True, "max_ext": 0.03},
        "exit_mode": "risk",
        "stop_pct": 0.04,
        "time_bars": 20,
    },
    {
        "id": "combo_mkt_ma60_fresh",
        "label": "大盤MA20 + MA60上彎 + 新鮮站上 + 持有5日",
        "filter": {"index_ma20": True, "ma60_up": True, "min_below": 3},
        "exit_mode": "hold_5d",
    },
    {
        "id": "combo_quality_risk",
        "label": "大盤MA20 + 乖離<=3% + 收盤位置>=65% + 停損4%/停利6%",
        "filter": {"index_ma20": True, "max_ext": 0.03, "min_close_pos": 0.65},
        "exit_mode": "risk",
        "stop_pct": 0.04,
        "target_pct": 0.06,
        "time_bars": 20,
    },
    {
        "id": "combo_skip_late_mkt_stop",
        "label": "避開尾盤 + 大盤MA20 + 停損4% / 跌破MA20",
        "filter": {"skip_close": True, "index_ma20": True},
        "exit_mode": "risk",
        "stop_pct": 0.04,
        "trail_ma": 20,
        "time_bars": 25,
    },
]
