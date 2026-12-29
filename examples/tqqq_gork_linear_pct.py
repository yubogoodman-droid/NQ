#!/usr/bin/env python3
"""TQQQ 永續「Gork多＋線性空」百分比回測。

點數門檻先除以 NQ 參考價 27000，再乘上槓桿倍數。lev=1 是直接百分比；
lev=3 把同一段那斯達克波動換成 TQQQ 約 3 倍的價格距離。均線長度、K 棒數、
美東 16:00–17:00 與 18:00–19:00 不開新倉，都不乘槓桿。

只讀 BingX 公開 K 線，不下單。
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from nq_gork_linear_combo import OPTIMIZED, add_mas, htf_15m

ET = "America/New_York"
TPE = "Asia/Taipei"
NQ_REF = 27000.0
SYMBOL = "NCSKTQQQ2USD-USDT"
API = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"

# 線性空長下影：原來是「距 MA200 ≤ 15 點、下影 ≥ 3 點、實體下限 0.25 點」。
WICK_NEAR = 15.0
WICK_MIN = 3.0
BODY_FLOOR = 0.25


def frac(points: float, lev: float) -> float:
    return points / NQ_REF * lev


def load_bingx_1m(start: datetime, end: datetime, symbol: str = SYMBOL) -> pd.DataFrame:
    """start/end 是 UTC。每段 1440 根，公開行情，沒有下單。"""
    cur = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    span = 1440 * 60 * 1000
    rows: List[dict] = []
    while cur < end_ms:
        stop = min(cur + span - 1, end_ms - 1)
        url = f"{API}?symbol={symbol}&interval=1m&startTime={cur}&endTime={stop}&limit=1440"
        data = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "nq-backtest"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read())
                if data.get("code") != 0:
                    raise RuntimeError(data.get("msg"))
                break
            except Exception:
                time.sleep(1.2 * (attempt + 1))
                data = None
        if not data:
            raise SystemExit(f"bingx failed at {cur}")
        rows.extend(data.get("data") or [])
        cur += span
        time.sleep(0.12)
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df = df.drop_duplicates("time").sort_values("time").set_index("time")
    df.index = df.index.tz_convert(ET)
    return df[["open", "high", "low", "close"]]


def run_pct(df: pd.DataFrame, P: Dict, lev: float = 1.0):
    """與 nq_gork_linear_combo.run 同一套狀態機，距離改成價格的百分比。

    跳空穿過停損或停利時，用該根開盤價成交，不用理論價。
    """
    h15 = htf_15m(df)
    o = df.open.values
    h = df.high.values
    l = df.low.values
    c = df.close.values
    ma = {n: df[f"ma{n}"].values for n in (5, 10, 20, 30, 60, 120, 200)}
    t = df.index
    et_min = (t.hour * 60 + t.minute).values
    no_entry = ((et_min >= 16 * 60) & (et_min < 17 * 60)) | ((et_min >= 18 * 60) & (et_min < 19 * 60))
    bull = (
        (ma[5] > ma[10]) & (ma[10] > ma[20]) & (ma[20] > ma[30])
        & (ma[30] > ma[60]) & (ma[60] > ma[120]) & (ma[120] > ma[200])
    )
    hi4 = pd.Series(h).rolling(P["lookback4h"], min_periods=1).max().values
    made4h = (h >= hi4) & (h > np.r_[np.nan, h[:-1]])
    m15_ma10 = h15.ma10.values
    m15_ma10_5 = h15.ma10_5.values
    m15_c = h15.c.values
    m15_ma60 = h15.ma60.values
    m15_ma60_4 = h15.ma60_4.values

    f_peak = frac(P["peak_dist"], lev)
    f_slope = frac(P["slope_min"], lev)
    f_fan = frac(P["fan_max"], lev)
    f_near = frac(P["near60"], lev)
    f_15s = frac(P["f15_slope"], lev)
    f_15d = frac(P["f15_dist"], lev)
    f_risk = frac(P["lin_max_risk"], lev)
    f_buf = frac(P["tp_buf"], lev)
    f_wick = frac(WICK_NEAR, lev)
    f_wmin = frac(WICK_MIN, lev)
    f_body = frac(BODY_FLOOR, lev)
    f_deep = frac(P["gork_deep"], lev)
    f_far = frac(P["gork_max_dist"], lev)
    f_sl = frac(P["gork_sl_below"], lev)
    f_tp = frac(P["gork_tp"], lev)
    f_be = frac(P["gork_be_after"], lev)
    f_m15d = frac(P["gork_m15_dist_max"], lev)

    trades: List[Dict] = []
    pos: Optional[Dict] = None
    last_exit = -10**9
    st = 0
    peak_high = peak_ma200 = peak_slope = np.nan
    deep_bar = -10**9

    def close_trade(i: int, px: float, reason: str):
        nonlocal pos, last_exit, st
        sign = -1 if pos["side"] == "S" else 1
        pnl = sign * (px - pos["px"])
        trades.append(dict(
            side=pos["side"], ei=pos["i"], xi=i, entry=pos["px"], exit=px,
            pnl=pnl, ret=pnl / pos["px"], R=pnl / pos["risk"], reason=reason,
            risk=pos["risk"], **pos["meta"],
        ))
        pos = None
        last_exit = i
        if sign < 0:
            st = 0

    for i in range(201, len(df)):
        if pos is not None:
            if pos["side"] == "S":
                if h[i] >= pos["stop"]:
                    fill = o[i] if o[i] >= pos["stop"] else pos["stop"]
                    close_trade(i, fill, "stop")
                    continue
                tp = ma[200][i] * (1 + f_buf)
                if l[i] <= tp:
                    fill = o[i] if o[i] <= tp else tp
                    close_trade(i, fill, "ma200")
                    continue
                body = max(abs(c[i] - o[i]), c[i] * f_body)
                lw = min(o[i], c[i]) - l[i]
                rng = max(h[i] - l[i], c[i] * f_body)
                near = l[i] >= ma[200][i] and (l[i] - ma[200][i]) / ma[200][i] <= f_wick
                if near and lw >= c[i] * f_wmin and (lw >= 3 * body or lw / rng >= 0.55):
                    close_trade(i, c[i], "wick")
                    continue
            else:
                if l[i] <= pos["stop"]:
                    fill = o[i] if o[i] <= pos["stop"] else pos["stop"]
                    close_trade(i, fill, "be" if pos["be"] else "stop")
                    continue
                tp = pos["px"] * (1 + f_tp)
                if h[i] >= tp:
                    fill = o[i] if o[i] >= tp else tp
                    close_trade(i, fill, "tp")
                    continue
                if not pos["be"] and h[i] >= pos["px"] * (1 + f_be):
                    pos["be"] = True
                    pos["stop"] = pos["px"]
            continue

        can_enter = (i - last_exit > P["cooldown"]) and not no_entry[i]

        if st == 0:
            if made4h[i] and bull[i]:
                st = 1
                peak_high = h[i]
                peak_ma200 = ma[200][i]
                peak_slope = (ma[10][i] - ma[10][i - P["slope_n"]]) / ma[10][i]
        elif st == 1:
            if made4h[i] and bull[i] and h[i] > peak_high:
                peak_high = h[i]
                peak_ma200 = ma[200][i]
                peak_slope = (ma[10][i] - ma[10][i - P["slope_n"]]) / ma[10][i]
            if l[i] <= ma[10][i]:
                st = 2
            if c[i] < ma[60][i] and not bull[i]:
                st = 0
        elif st == 2:
            if h[i] > peak_high:
                st = 0
            elif c[i] < ma[20][i] and c[i - 1] >= ma[20][i - 1]:
                peak_dist = (peak_high - peak_ma200) / peak_ma200
                risk = (peak_high - c[i]) / c[i]
                dist60 = (c[i] - ma[60][i]) / ma[60][i]
                ma60rise = (ma[60][i] - ma[60][i - 5]) / ma[60][i]
                fan = (ma[20][i] - ma[200][i]) / ma[200][i]
                m15s = (m15_ma10[i] - m15_ma10_5[i]) / m15_ma10[i]
                m15d = (m15_c[i] - m15_ma60[i]) / m15_ma60[i]
                why = None
                if peak_dist < f_peak:
                    why = "peakDist"
                elif not can_enter:
                    why = "cooldown/hours"
                elif peak_slope < f_slope:
                    why = "slope"
                elif P["fan_max"] > 0 and fan > f_fan:
                    why = "fan"
                elif P["near60"] > 0 and ma60rise > 0 and 0 <= dist60 <= f_near:
                    why = "near60"
                elif P["f15_slope"] > 0 and m15s > f_15s:
                    why = "15m_slope"
                elif P["f15_dist"] > 0 and m15d < f_15d:
                    why = "15m_dist"
                elif P["lin_max_risk"] > 0 and risk > f_risk:
                    why = "max_risk"
                st = 0
                if why is None:
                    pos = dict(
                        side="S", i=i, px=c[i], stop=peak_high, risk=peak_high - c[i],
                        be=False, meta=dict(peakDist=peak_dist, riskPct=risk),
                    )
                    continue

        if l[i] < ma[200][i] * (1 - f_deep):
            deep_bar = i
        if not (1 <= i - deep_bar <= P["gork_window"]):
            continue
        streak = all(c[i - k] > ma[200][i - k] for k in range(P["gork_streak"]))
        stack = ma[5][i] > ma[10][i] > ma[20][i] > ma[30][i] > ma[60][i]
        dist = (c[i] - ma[200][i]) / ma[200][i]
        if not (streak and stack and c[i] > ma[60][i] and dist > 0):
            continue
        run_u = mxu = 0
        for k in range(1, 61):
            if c[i - k] < ma[200][i - k]:
                run_u += 1
                mxu = max(mxu, run_u)
            else:
                run_u = 0
        m15_dist60 = (c[i] - m15_ma60[i]) / m15_ma60[i]
        m15_slope = (m15_ma60[i] - m15_ma60_4[i]) / m15_ma60[i]
        why = None
        if not can_enter:
            why = "cooldown/hours"
        elif dist > f_far:
            why = "far"
        elif mxu < P["gork_under_need"]:
            why = "under"
        elif P["gork_m15_dist_max"] < 999 and m15_dist60 > f_m15d:
            why = "15m_dist_high"
        elif P["gork_m15_slope_max"] < 999 and m15_slope > P["gork_m15_slope_max"]:
            why = "15m_ma60_rising"
        if why is None:
            stop = ma[200][i] * (1 - f_sl)
            pos = dict(
                side="L", i=i, px=c[i], stop=stop, risk=c[i] - stop, be=False,
                meta=dict(dist200=dist),
            )
            deep_bar = -10**9

    if pos is not None:
        close_trade(len(df) - 1, c[-1], "mark")

    tr = pd.DataFrame(trades)
    if len(tr):
        tr["et"] = t[tr.ei.values]
        tr["xt"] = t[tr.xi.values]
        tr["tpe"] = tr.et.dt.tz_convert(TPE)
        tr["xtpe"] = tr.xt.dt.tz_convert(TPE)
    return tr


def window(tr: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """end 是台北日期，不含當天。只留進場落在區間內的成交。"""
    if not len(tr):
        return tr
    a = pd.Timestamp(start, tz=TPE)
    b = pd.Timestamp(end, tz=TPE)
    return tr[(tr.tpe >= a) & (tr.tpe < b)].reset_index(drop=True)


def stats(tr: pd.DataFrame) -> Dict:
    if not len(tr):
        return dict(n=0)
    ret = tr.ret
    eq = ret.cumsum()
    dd = float((eq - eq.cummax()).min())
    growth = (1 + ret).cumprod()
    cdd = float((growth / growth.cummax() - 1).min())
    return dict(
        n=int(len(tr)),
        wins=int((tr.pnl > 0).sum()),
        losses=int((tr.pnl < 0).sum()),
        flats=int((tr.pnl == 0).sum()),
        win_rate=float((tr.pnl > 0).mean()),
        ret=float(ret.sum()),
        avg=float(ret.mean()),
        max_loss=float(ret.min()),
        max_dd=dd,
        compounded=float(growth.iloc[-1] - 1),
        compounded_dd=cdd,
        R=float(tr.R.sum()),
        avgR=float(tr.R.mean()),
        max_loss_R=float(tr.R.min()),
        max_dd_R=float((tr.R.cumsum() - tr.R.cumsum().cummax()).min()),
        long_n=int((tr.side == "L").sum()),
        long_ret=float(tr.loc[tr.side == "L", "ret"].sum()),
        short_n=int((tr.side == "S").sum()),
        short_ret=float(tr.loc[tr.side == "S", "ret"].sum()),
    )


if __name__ == "__main__":
    df = pd.read_pickle("/tmp/tqqq_1m.pkl")
    df.index = df.index.tz_convert(ET)
    df = add_mas(df)
    ready = df.index[(htf_15m(df).ma60.notna() & df.ma200.notna())][0]
    print("bars", len(df), df.index.min(), "->", df.index.max())
    print("15m ready", ready.tz_convert(TPE))
    for lev in (1.0, 3.0):
        tr = window(run_pct(df, OPTIMIZED, lev), "2026-09-03", "2026-12-03")
        tr = tr[tr.et >= ready].reset_index(drop=True)
        s = stats(tr)
        print(f"\nlev={lev:g}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
        print(tr.reason.value_counts().to_string())
        print("gap stops", int(((tr.reason == "stop") & (tr.side == "S") & (tr.exit > tr.entry + tr.risk)).sum()))
