#!/usr/bin/env python3
"""台股日線「爆量起漲 → 極致量縮回踩五日線」回測與參數網格驗證腳本。

對應《社畜的財務自由計畫》p.142–143 成交量核心原則：
  1. 爆量起漲日 (t0)：成交量比前一交易日暴增 500% 以上（>= 6 倍量），且帶動紅 K 上漲站上 MA5。
     另加零未來函數流動性門檻（t0 成交額 >= 5,000 萬）與均量濾網（>= 2 倍前 20 日均量）排除冷門股假倍量。
  2. 量縮整理日 (t, t0+1 ~ t0+5)：成交量銳減至低於 25%（最佳 < 12%；可對照 < 40%）。
     預設以 t0 爆量日為基準（對齊書中 5/30 爆量 → 5/31 縮量 → 6/1 再縮量碰線圖例），亦支援 --shrink-ref prev 字面比較前一日。
  3. 五日線距離與支撐：五日線（MA5）上彎確認支撐，當日最低價觸碰或貼近 MA5（Low <= MA5 * 1.015），
     且收盤不能離 MA5 過遠（<= +3.5%）、也不能大幅跌破 MA5（>= -1.0%）。排除漲停鎖死無量棒（日漲幅 >= 9.5%）。

同時支援 --grid 輸出「量縮比例 (<12% / <25% / <40% / >=40%) × 五日線距離 (碰線守穩 / 懸空略高 / 離線過遠 / 跌破五日線)」
二維實證表，直接檢驗書中兩項核心宣稱在台股的真實勝率與期望值。
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from html import escape
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

TPE = ZoneInfo("Asia/Taipei")
REPO = Path(__file__).resolve().parents[1]
PAGES = REPO / "docs" / "tw-vol-shrink-ma5" / "index.html"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"

# 對齊書中「五日線（粉色的線）」，將 MA5 設為粉紅色
MA_COLORS = {5: "#f472b6", 10: "#79c0ff", 20: "#f0c14b", 60: "#a78bfa"}


# ---------------------------------------------------------------------------
# Parameters & Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VolShrinkParams:
    # 1. 爆量起漲日 (t0) 條件（對齊書中 5/30 強勢實體長紅突破）
    min_spike_mult: float = 6.0          # 比前一日增加 500% => Vol[t0] / Vol[t0-1] >= 6.0
    min_vol_ma20_mult: float = 2.0       # 同時 >= 前 20 日均量的 N 倍，排除窒息量隔日假倍量
    min_spike_turnover: float = 5e8      # t0 成交額門檻（預設 5 億，排除冷門一日行情；t0 收盤已知，零未來函數）
    min_spike_ret: float = 0.050         # t0 單日漲幅 >= 5.0% 且收紅 K (Close > Open)
    min_spike_close_pos: float = 0.65    # t0 收盤在當日振幅位置 >= 65%，排除爆量長上影倒貨
    require_spike_above_ma20: bool = True  # t0 須站上 MA20（排除空頭下降壓頂反彈）
    max_pre_gain_20d: Optional[float] = None  # 若設定（如 0.20），要求 t0 前 20 日漲幅 <= 20%（低位階起漲）

    # 2. 量縮整理日 (t) 條件（對齊書中 5/31、6/1 隔日即縮量、無長黑、守高點橫盤等五日線上來）
    max_wait: int = 5                    # 在 t0+1 ~ t0+max_wait 個交易日內觀察量縮回踩
    shrink_ref: str = "spike"            # "spike": Vol[t]/Vol[t0]；"prev": Vol[t]/Vol[t-1]
    max_vol_ratio: float = 0.25          # 量縮門檻：書中標準 0.25 (<25%)，最佳 0.12 (<12%)
    max_consol_vol_ratio: float = 0.85   # 整理期間不允許出現 >=85% 爆量日的巨量倒貨棒（0 關閉）
    max_consol_bear_body: float = 0.025  # 整理日不允許開高殺低黑實體 > 2.5%（排除吞噬長黑倒貨；0 關閉）
    hold_spike_mid: bool = True          # 整理期間收盤須守在 t0 爆量紅K實體中值以上（橫盤等MA5追上）
    limit_up_guard: float = 0.095        # 單日漲跌幅 >= 9.5% 視為漲跌停鎖死量縮，不可收盤買進

    # 3. 五日線距離與支撐條件（支援三種模式：touch=回踩碰線；air_refuel=高掛不碰線；above=統一強勢守五日線上方）
    ma5_mode: str = "touch"              # "touch" | "air_refuel" | "above"
    require_ma5_rising: bool = True      # MA5[t] > MA5[t-1]（確認五日線為上彎支撐線）
    max_low_ma5_gap: float = 0.015       # touch 模式：Low[t] / MA5[t] - 1 <= +1.5%
    max_close_ma5_gap: float = 0.035     # touch / above 模式：Close[t] / MA5[t] - 1 上限（above 預設設 +9.0%）
    max_ma5_break: float = 0.010         # Close[t] / MA5[t] - 1 >= -1.0%（不能大幅跌破五日線）
    min_low_ma5_gap: float = 0.015       # air_refuel 模式：Low[t] / MA5[t] - 1 > +1.5%（完全未碰五日線）
    min_close_ma5_gap: float = 0.055     # air_refuel 模式：Close[t] / MA5[t] - 1 >= +5.5%（強勢高掛鎖碼）

    # 4. 大盤環境與進出場風控模擬（零未來函數）
    market_ma: int = 0                   # 加權指數 ^TWII 收盤須 > MA(market_ma)；0 表示全天候，設 60 為季線濾網
    market_ma_rising: bool = False       # 若為 True，同時要求大盤 MA(market_ma) 當日上彎（排除空頭死貓跳）
    entry_mode: str = "close"            # "close": t 日收盤進場；"next_open": t+1 開盤進場
    stop_mode: str = "spike_low"         # "spike_low": 盤中破爆量低點；"close_spike": 收盤破爆量低點+盤中災難保護；"ma5": 緊貼五日線
    exit_mode: str = "r_target"          # "r_target" | "ma5_trail" | "grace_ma_trail"（寬限期後沿均線無上限抱波段）
    stop_buffer: float = 0.015           # stop_mode="ma5" 時設於 min(Low[t], MA5[t]) 下方 1.5%
    min_stop_pct: float = 0.030          # 停損距離下限 3.0%
    max_stop_pct: float = 0.070          # 停損距離上限 7.0%（swing 模式預設 8.0% 收盤結構停損）
    disaster_stop_pct: float = 0.100     # stop_mode="close_spike" 時的盤中閃崩硬停損（預設 -10%）
    target_r: float = 1.5                # exit_mode="r_target" 時的停利 R 倍數
    grace_bars: int = 15                 # exit_mode="grace_ma_trail" 時的寬限交易日數（期間僅守結構停損防洗盤）
    trail_ma: int = 10                   # exit_mode="grace_ma_trail" 時的波段移動停利均線（如 MA10 / MA20）
    time_bars: int = 5                   # 最多持有交易日數（短打 5 日；波段 grace_ma_trail 可設 120 日）
    no_overlap: bool = False             # 同檔股票持倉未出場前不重複開新倉
    use_adj_ohlc: bool = False           # 使用還原權息 AdjOHLC 計算均線與報酬（成交額仍用真實歷史 Close*Volume）
    cost_pct: float = 0.0055             # 台股真實來回交易成本（0.3% 證交稅 + 折讓手續費 + 滑價 ≈ 0.55%）


PRESET_PAGES = {
    "swing": REPO / "docs" / "tw-vol-shrink-swing" / "index.html",
    "swing10": REPO / "docs" / "tw-vol-shrink-swing10" / "index.html",
    "liquid": REPO / "docs" / "tw-vol-shrink-liquid" / "index.html",
    "liquid10": REPO / "docs" / "tw-vol-shrink-ma5" / "index.html",
    "air_refuel": REPO / "docs" / "tw-vol-shrink-air" / "index.html",
    "book": PAGES,
}


def preset_params(preset: str = "swing", **overrides: Any) -> VolShrinkParams:
    """回傳經 2022–2026 五年樣本內外驗證的策略參數組：
    - swing（優化旗艦版・15億機構波段）：還原權息 + >=3.5x MA20量 & >=3x 前日量 + 爆量額>=15億 + 量縮<=40% 守五日線上方
      + 大盤季線 MA60 多頭上彎 + 收盤破爆量低點停損(-8%上限/-10%災難硬停) + 15日汰弱/沿MA10無上限抱波段（5Y PF=1.91, +50.3R, t=2.02）
    - swing10（10億機構波段版）：同 swing 但爆量額門檻放寬至 >=10億、量縮<=35%
    - liquid（舊版短打・5億回踩）：>=4x 倍量 + 爆量額>=5億 + 量縮<=35% + 碰五日線 + 1.5R/5日
    - liquid10（舊版短打・10億回踩）：同 liquid 但爆量額>=10億
    - air_refuel（舊版短打・空中加油）：>=6x 倍量 + 爆量額>=5億 + 量縮<=25% + 不碰線高掛>=+5.5% + 1.5R/5日
    - book（書本字面對照）：>=6x 倍量 + 爆量額>=5億 + 量縮<=25% + 碰五日線 + 1.5R/5日
    """
    if preset == "swing":
        base = VolShrinkParams(
            min_spike_mult=3.0,
            min_vol_ma20_mult=3.5,
            min_spike_turnover=1.5e9,
            min_spike_ret=0.045,
            max_vol_ratio=0.40,
            ma5_mode="above",
            max_close_ma5_gap=0.090,
            market_ma=60,
            market_ma_rising=True,
            stop_mode="close_spike",
            min_stop_pct=0.035,
            max_stop_pct=0.080,
            disaster_stop_pct=0.100,
            exit_mode="grace_ma_trail",
            grace_bars=15,
            trail_ma=10,
            time_bars=120,
            no_overlap=True,
            use_adj_ohlc=True,
        )
    elif preset == "swing10":
        base = VolShrinkParams(
            min_spike_mult=3.0,
            min_vol_ma20_mult=3.5,
            min_spike_turnover=1.0e9,
            min_spike_ret=0.045,
            max_vol_ratio=0.35,
            ma5_mode="above",
            max_close_ma5_gap=0.090,
            market_ma=60,
            market_ma_rising=True,
            stop_mode="close_spike",
            min_stop_pct=0.035,
            max_stop_pct=0.080,
            disaster_stop_pct=0.100,
            exit_mode="grace_ma_trail",
            grace_bars=15,
            trail_ma=10,
            time_bars=120,
            no_overlap=True,
            use_adj_ohlc=True,
        )
    elif preset == "liquid":
        base = VolShrinkParams(
            min_spike_mult=4.0,
            min_spike_turnover=5e8,
            max_vol_ratio=0.35,
            ma5_mode="touch",
            market_ma=0,
            stop_mode="spike_low",
            target_r=1.5,
            time_bars=5,
        )
    elif preset == "liquid10":
        base = VolShrinkParams(
            min_spike_mult=4.0,
            min_spike_turnover=1e9,
            max_vol_ratio=0.35,
            ma5_mode="touch",
            market_ma=0,
            stop_mode="spike_low",
            target_r=1.5,
            time_bars=5,
        )
    elif preset == "air_refuel":
        base = VolShrinkParams(
            min_spike_mult=6.0,
            min_spike_turnover=5e8,
            max_vol_ratio=0.25,
            ma5_mode="air_refuel",
            min_low_ma5_gap=0.015,
            min_close_ma5_gap=0.055,
            market_ma=0,
            stop_mode="spike_low",
            target_r=1.5,
            time_bars=5,
        )
    elif preset == "book":
        base = VolShrinkParams()
    else:
        raise ValueError(f"Unknown preset: {preset}")
    clean = {k: v for k, v in overrides.items() if v is not None}
    return replace(base, **clean) if clean else base


@dataclass(frozen=True)
class SpikeBar:
    spike_idx: int
    spike_close: float
    spike_low: float
    spike_vol: float
    spike_ret: float
    vol_mult_prev: float
    vol_mult_ma20: float
    turnover: float
    pre_gain_20d: Optional[float]


@dataclass(frozen=True)
class Signal:
    entry_idx: int                       # 訊號確認日 t（收盤已知）
    entry_price: float                   # t 日收盤價
    wait_days: int                       # t - t0
    vol_ratio_spike: float               # Vol[t] / Vol[t0]
    vol_ratio_prev: float                # Vol[t] / Vol[t-1]
    ma5: float
    ma10: float
    ma20: float
    ma5_low_gap: float                   # Low[t] / MA5[t] - 1
    ma5_close_gap: float                 # Close[t] / MA5[t] - 1
    ma5_rising: bool
    spike: SpikeBar


@dataclass
class TradeResult:
    signal: Signal
    exec_entry_idx: int                  # 實際成交日（close 模式 = t；next_open 模式 = t+1）
    exit_idx: int
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    pnl_points: float
    pnl_pct: float
    exit_reason: str                     # "target" | "stop" | "struct_stop" | "disaster_stop" | "grace_weak" | "ma10_trail" | "ma5_break" | "time" | "open"
    fwd_1d: Optional[float] = None
    fwd_3d: Optional[float] = None
    fwd_5d: Optional[float] = None
    fwd_10d: Optional[float] = None
    cost_pct: float = 0.0055

    @property
    def pnl_r(self) -> float:
        risk = self.entry_price - self.stop_price
        return self.pnl_points / risk if risk > 1e-9 else 0.0

    @property
    def net_pnl_pct(self) -> float:
        return self.pnl_pct - self.cost_pct

    @property
    def net_pnl_r(self) -> float:
        risk_pct = (self.entry_price - self.stop_price) / self.entry_price if self.entry_price > 0 else 0.0
        return self.net_pnl_pct / risk_pct if risk_pct > 1e-9 else 0.0


@dataclass
class TwHit:
    row: dict
    trade: TradeResult
    df: pd.DataFrame


@dataclass(frozen=True)
class PostSpikeObs:
    """爆量後第 1~max_wait 日的逐日觀察樣本，用於驗證書中「量縮 × 五日線距離」二維假說。"""

    code: str
    name: str
    obs_date: pd.Timestamp
    wait_days: int
    vol_ratio_spike: float
    vol_ratio_prev: float
    ma5_low_gap: float
    ma5_close_gap: float
    ma5_rising: bool
    pre_gain_20d: Optional[float]
    fwd_1d: Optional[float]
    fwd_3d: Optional[float]
    fwd_5d: Optional[float]
    fwd_10d: Optional[float]
    sim_pnl_pct: float
    sim_pnl_r: float
    sim_win: bool
    sim_closed: bool
    market_bull: bool = True
    ma5_stop_r: float = 0.0


# ---------------------------------------------------------------------------
# Indicators & Helpers
# ---------------------------------------------------------------------------


def sma(values: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=float)
    if n <= 0 or len(values) < n:
        return out
    c = np.cumsum(np.asarray(values, dtype=float))
    out[n - 1] = c[n - 1] / n
    if len(values) > n:
        out[n:] = (c[n:] - c[:-n]) / n
    return out


def _is_stock_code(code: str) -> bool:
    """上市櫃四位數字普通股，排除 ETF / 權證 / 特別股。"""
    return code.isdigit() and len(code) == 4 and not code.startswith("00")


def yahoo_symbol(code: str, market: str) -> str:
    return f"{code}.TW" if market == "tse" else f"{code}.TWO"


def _num(value: object) -> int:
    text = str(value).replace(",", "").replace('"', "").strip()
    if not text or text in {"--", "-"}:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def _price(value: object) -> Optional[float]:
    text = str(value).replace(",", "").replace('"', "").strip()
    if not text or text in {"--", "-"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def last_tw_session_yyyymmdd(now: Optional[datetime] = None) -> str:
    cur = (now or datetime.now(TPE)).date()
    if cur.weekday() < 5 and (now or datetime.now(TPE)).hour < 15:
        cur -= timedelta(days=1)
    while cur.weekday() >= 5:
        cur -= timedelta(days=1)
    return cur.strftime("%Y%m%d")


# ---------------------------------------------------------------------------
# HTTP / Market Data Fetching (TWSE, TPEx, Yahoo Daily)
# ---------------------------------------------------------------------------


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "application/json,text/plain,*/*"})
    return s


def _get_json(url: str, session: Optional[requests.Session] = None, retries: int = 4) -> Any:
    sess = session or _make_session()
    last: Optional[Exception] = None
    for i in range(retries):
        try:
            resp = sess.get(url, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.8 * (i + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def resolve_twse_date(date: str, session: Optional[requests.Session] = None) -> str:
    sess = session or _make_session()
    cur = datetime.strptime(date, "%Y%m%d").date()
    last_err = "no date"
    for _ in range(10):
        while cur.weekday() >= 5:
            cur -= timedelta(days=1)
        ymd = cur.strftime("%Y%m%d")
        payload = _get_json(
            f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={ymd}&type=ALLBUT0999&response=json",
            session=sess,
        )
        if payload.get("stat") == "OK":
            return ymd
        last_err = str(payload.get("stat"))
        cur -= timedelta(days=1)
    raise RuntimeError(f"TWSE no session near {date}: {last_err}")


def fetch_universe(
    date: str,
    limit: int = 300,
    max_price: Optional[float] = 1000.0,
    min_price: float = 10.0,
    session: Optional[requests.Session] = None,
) -> Tuple[List[dict], List[dict]]:
    """抓取指定交易日上市＋上櫃普通股名單（依當日成交額排序，支援歷史基準日避免事後選股）。"""
    sess = session or _make_session()
    twse = _get_json(
        f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={date}&type=ALLBUT0999&response=json",
        session=sess,
    )
    if twse.get("stat") != "OK":
        raise RuntimeError(f"TWSE stat={twse.get('stat')}")
    items: List[Tuple[int, str, str, str, Optional[float]]] = []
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

    roc = f"{int(date[:4]) - 1911}{date[4:]}"
    tpex_n = 0
    try:
        tpex = _get_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", session=sess)
        if isinstance(tpex, list):
            for rec in tpex:
                if rec.get("Date") not in {roc, date}:
                    continue
                code = str(rec.get("SecuritiesCompanyCode", "")).strip()
                name = str(rec.get("CompanyName", "")).strip()
                if not _is_stock_code(code):
                    continue
                amt = _num(rec.get("TransactionAmount") or 0)
                if amt > 0:
                    items.append((amt, code, name, "otc", _price(rec.get("Close"))))
                    tpex_n += 1
    except Exception as exc:  # noqa: BLE001
        print(f"[tpex] skip live: {exc}", file=sys.stderr)

    if tpex_n == 0:
        ymd = f"{date[:4]}/{date[4:6]}/{date[6:]}"
        try:
            payload = _get_json(
                f"https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={ymd}&id=&response=json",
                session=sess,
            )
            if str(payload.get("date")) == date:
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
        except Exception as exc:  # noqa: BLE001
            print(f"[tpex] skip history: {exc}", file=sys.stderr)
    print(f"universe source {date}: twse+tpex raw={len(items)} (tpex={tpex_n})")

    best: Dict[str, Tuple[int, str, str, str, Optional[float]]] = {}
    for amt, code, name, mkt, close in items:
        prev = best.get(code)
        if prev is None or amt > prev[0]:
            best[code] = (amt, code, name, mkt, close)

    ranked = sorted(best.values(), reverse=True)
    kept: List[dict] = []
    dropped: List[dict] = []
    unlimited = limit is None or limit <= 0
    for amt, code, name, mkt, close in ranked:
        rec = {
            "rank": 0,
            "code": code,
            "name": name,
            "market": mkt,
            "amount": amt,
            "close": close,
            "symbol": yahoo_symbol(code, mkt),
        }
        if close is None:
            dropped.append(rec)
            continue
        if min_price > 0 and close < min_price:
            dropped.append(rec)
            continue
        if max_price is not None and max_price > 0 and close >= max_price:
            dropped.append(rec)
            continue
        kept.append(rec)
        if not unlimited and len(kept) >= limit:
            break
    for idx, row in enumerate(kept, 1):
        row["rank"] = idx
    return kept, dropped


def chart_payload_to_daily_df(payload: dict) -> pd.DataFrame:
    """將 Yahoo Finance 1d JSON 轉成台北時區日 K，去重同日盤中附加棒並移除無量空棒，同時保留還原權息 AdjOHLC 與真實成交額。"""
    result = (payload.get("chart") or {}).get("result")
    if not result:
        return pd.DataFrame()
    r0 = result[0]
    ts = r0.get("timestamp") or []
    ind_root = r0.get("indicators") or {}
    indicators = ind_root.get("quote") or [{}]
    quote = indicators[0] if indicators else {}
    adj_list = ind_root.get("adjclose") or [{}]
    adj_raw = (adj_list[0].get("adjclose") if adj_list else None) or quote.get("close")
    if not ts or not quote:
        return pd.DataFrame()
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(TPE).normalize()
    df = pd.DataFrame(
        {
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "AdjClose": adj_raw,
            "Volume": quote.get("volume"),
        },
        index=idx,
    )
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    df["AdjClose"] = pd.to_numeric(df["AdjClose"], errors="coerce").fillna(df["Close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.loc[df["Volume"] > 0].copy()
    # 歷史當日真實新台幣成交額必須用未扣現金除息的 Close * Volume（拆股不變、不受未來除息回溯壓低）
    df["Turnover"] = df["Close"].astype(float) * df["Volume"].astype(float)
    factor = np.where(df["Close"].astype(float) > 0, df["AdjClose"].astype(float) / df["Close"].astype(float), 1.0)
    df["AdjOpen"] = df["Open"].astype(float) * factor
    df["AdjHigh"] = df["High"].astype(float) * factor
    df["AdjLow"] = df["Low"].astype(float) * factor
    return df


def _ohlc_arrays(
    df: pd.DataFrame,
    use_adj: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vol = df["Volume"].to_numpy(float)
    tov = df["Turnover"].to_numpy(float) if "Turnover" in df.columns else (df["Close"].to_numpy(float) * vol)
    if use_adj and "AdjClose" in df.columns:
        return (
            df["AdjOpen"].to_numpy(float),
            df["AdjHigh"].to_numpy(float),
            df["AdjLow"].to_numpy(float),
            df["AdjClose"].to_numpy(float),
            vol,
            tov,
        )
    return (
        df["Open"].to_numpy(float),
        df["High"].to_numpy(float),
        df["Low"].to_numpy(float),
        df["Close"].to_numpy(float),
        vol,
        tov,
    )


def fetch_yahoo_daily(
    symbol: str,
    range_: str = "1y",
    cache_dir: Optional[Path] = None,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    cache_file = (cache_dir / f"{symbol}_{range_}_1d.json") if cache_dir else None
    if cache_file and cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        return chart_payload_to_daily_df(payload)
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=1d&range={range_}&includePrePost=false&events=div,splits"
    )
    payload = _get_json(url, session=session)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload), encoding="utf-8")
    return chart_payload_to_daily_df(payload)


def backtest_bars(
    df: pd.DataFrame,
    end: Optional[str] = None,
    skip_dates: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """截斷截止日後資料，確保回測、未平估值、畫圖均不讀取 end 之後的 K 線。"""
    if df.empty:
        return df
    out = df
    if end:
        end_d = datetime.strptime(end[:10], "%Y-%m-%d").date()
        out = out.loc[[ts.date() <= end_d for ts in out.index]].copy()
    if skip_dates:
        skip = {datetime.strptime(s.strip()[:10], "%Y-%m-%d").date() for s in skip_dates if s.strip()}
        if skip:
            out = out.loc[[ts.date() not in skip for ts in out.index]].copy()
    return out


# ---------------------------------------------------------------------------
# Signal Detection (Zero Lookahead)
# ---------------------------------------------------------------------------


def _find_spike_at(
    t0: int,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    vol: np.ndarray,
    ma5: np.ndarray,
    ma20: np.ndarray,
    vol_ma20: np.ndarray,
    p: VolShrinkParams,
    bump: Any,
    turnover_arr: Optional[np.ndarray] = None,
) -> Optional[SpikeBar]:
    if t0 < 21:
        return None
    prev_vol = float(vol[t0 - 1])
    cur_vol = float(vol[t0])
    if prev_vol <= 0 or cur_vol <= 0:
        return None
    vol_mult_prev = cur_vol / prev_vol
    if vol_mult_prev < p.min_spike_mult:
        return None
    bump("vol_spike_raw")

    # 前 20 日均量用 t0-1（不含 t0 當根自身），避免爆量當根把分母墊高或失真
    prev_vma20 = float(vol_ma20[t0 - 1]) if not np.isnan(vol_ma20[t0 - 1]) else 0.0
    vol_mult_ma20 = (cur_vol / prev_vma20) if prev_vma20 > 0 else 0.0
    if p.min_vol_ma20_mult > 0 and (prev_vma20 <= 0 or vol_mult_ma20 < p.min_vol_ma20_mult):
        bump("fail_vol_ma20")
        return None

    turnover = float(turnover_arr[t0]) if turnover_arr is not None else float(close[t0]) * cur_vol
    if p.min_spike_turnover > 0 and turnover < p.min_spike_turnover:
        bump("fail_turnover")
        return None

    prev_close = float(close[t0 - 1])
    if prev_close <= 0:
        return None
    spike_ret = float(close[t0]) / prev_close - 1.0
    if float(close[t0]) <= float(open_[t0]) or spike_ret < p.min_spike_ret:
        bump("fail_spike_bull")
        return None

    if np.isnan(ma5[t0]) or float(close[t0]) <= float(ma5[t0]):
        bump("fail_spike_above_ma5")
        return None

    if p.require_spike_above_ma20 and (np.isnan(ma20[t0]) or float(close[t0]) <= float(ma20[t0])):
        bump("fail_spike_above_ma20")
        return None

    span = float(high[t0]) - float(low[t0])
    close_pos = ((float(close[t0]) - float(low[t0])) / span) if span > 1e-9 else 1.0
    if p.min_spike_close_pos > 0 and close_pos < p.min_spike_close_pos:
        bump("fail_spike_wick")
        return None

    base_ref = float(close[t0 - 21]) if t0 >= 21 and close[t0 - 21] > 0 else None
    pre_gain_20d = (prev_close / base_ref - 1.0) if base_ref else None
    if p.max_pre_gain_20d is not None:
        if pre_gain_20d is None or pre_gain_20d > p.max_pre_gain_20d:
            bump("fail_high_base")
            return None

    bump("spike_ok")
    return SpikeBar(
        spike_idx=t0,
        spike_close=float(close[t0]),
        spike_low=float(low[t0]),
        spike_vol=cur_vol,
        spike_ret=spike_ret,
        vol_mult_prev=vol_mult_prev,
        vol_mult_ma20=vol_mult_ma20,
        turnover=turnover,
        pre_gain_20d=pre_gain_20d,
    )


def detect_signals(
    df: pd.DataFrame,
    params: Optional[VolShrinkParams] = None,
    funnel: Optional[Dict[str, int]] = None,
) -> List[Signal]:
    """掃描日 K 找出符合「爆量起漲 → 量縮守穩五日線 / 空中加油」的進場訊號（零未來函數）。"""
    p = params or VolShrinkParams()
    fun = funnel if funnel is not None else {}

    def bump(key: str) -> None:
        fun[key] = fun.get(key, 0) + 1

    if len(df) < 25:
        return []

    open_, high, low, close, vol, tov = _ohlc_arrays(df, use_adj=p.use_adj_ohlc)
    ma5 = sma(close, 5)
    ma10 = sma(close, 10)
    ma20 = sma(close, 20)
    vol_ma20 = sma(vol, 20)

    n = len(close)
    signals: List[Signal] = []
    t0 = 21

    while t0 < n - 1:
        spike = _find_spike_at(t0, open_, high, low, close, vol, ma5, ma20, vol_ma20, p, bump, turnover_arr=tov)
        if spike is None:
            t0 += 1
            continue

        spike_mid = 0.5 * (float(open_[t0]) + spike.spike_close)
        last_t = min(n - 1, t0 + p.max_wait)
        triggered = False
        fail_reason = "wait_timeout"

        for t in range(t0 + 1, last_t + 1):
            # 1. 整理期間禁止爆出 >=85% 爆量日的巨量倒貨棒（如次日天量出貨長黑／墓碑）
            if p.max_consol_vol_ratio > 0 and float(vol[t]) >= p.max_consol_vol_ratio * spike.spike_vol:
                fail_reason = "consol_dump_vol"
                break

            # 2. 整理期間須守住爆量紅K結構（未破爆量低點；開啟 hold_spike_mid 時須守在紅K實體上半部等MA5追上）
            if float(close[t]) < spike.spike_low:
                fail_reason = "broke_spike_low"
                break
            if p.hold_spike_mid and float(close[t]) < spike_mid:
                fail_reason = "broke_spike_mid"
                break

            if np.isnan(ma5[t]) or np.isnan(ma5[t - 1]) or float(ma5[t]) <= 0:
                continue

            ma5_low_gap = float(low[t]) / float(ma5[t]) - 1.0
            ma5_close_gap = float(close[t]) / float(ma5[t]) - 1.0

            # 一旦回檔過程收盤明顯跌破五日線，代表五日線支撐失敗，整波放棄
            if ma5_close_gap < -p.max_ma5_break:
                fail_reason = "ma5_broken"
                break

            prev_c = float(close[t - 1])
            day_ret = (float(close[t]) / prev_c - 1.0) if prev_c > 0 else 0.0
            if p.limit_up_guard > 0 and day_ret <= -p.limit_up_guard:
                fail_reason = "limit_down_locked"
                break
            if p.limit_up_guard > 0 and day_ret >= p.limit_up_guard:
                fail_reason = "limit_up_locked"
                continue

            # 3. 禁止開高殺低長黑倒貨 K（書中 5/31、6/1 皆為縮量小實體／十字星整理）
            bear_body = ((float(open_[t]) - float(close[t])) / prev_c) if (prev_c > 0 and open_[t] > close[t]) else 0.0
            if p.max_consol_bear_body > 0 and bear_body > p.max_consol_bear_body:
                fail_reason = "consol_long_black"
                break

            vol_ratio_spike = float(vol[t]) / spike.spike_vol
            vol_ratio_prev = (float(vol[t]) / float(vol[t - 1])) if vol[t - 1] > 0 else 999.0
            active_ratio = vol_ratio_prev if p.shrink_ref == "prev" else vol_ratio_spike
            if active_ratio > p.max_vol_ratio:
                continue

            bump("vol_shrunk")
            ma5_rising = float(ma5[t]) > float(ma5[t - 1])
            if p.require_ma5_rising and not ma5_rising:
                fail_reason = "ma5_not_rising"
                continue

            if p.ma5_mode == "air_refuel":
                if ma5_low_gap <= p.min_low_ma5_gap or ma5_close_gap < p.min_close_ma5_gap:
                    fail_reason = "not_high_tight"
                    continue
            elif p.ma5_mode == "above":
                # 統一五日線強勢守穩區：不強迫壓回碰線（消除次等股逆向選擇），僅排除乖離過熱
                if ma5_close_gap > p.max_close_ma5_gap:
                    fail_reason = "ma5_too_far"
                    continue
            else:
                if ma5_low_gap > p.max_low_ma5_gap or ma5_close_gap > p.max_close_ma5_gap:
                    fail_reason = "ma5_too_far"
                    continue

            signals.append(
                Signal(
                    entry_idx=t,
                    entry_price=float(close[t]),
                    wait_days=t - t0,
                    vol_ratio_spike=vol_ratio_spike,
                    vol_ratio_prev=vol_ratio_prev,
                    ma5=float(ma5[t]),
                    ma10=float(ma10[t]) if not np.isnan(ma10[t]) else float(ma5[t]),
                    ma20=float(ma20[t]) if not np.isnan(ma20[t]) else float(ma5[t]),
                    ma5_low_gap=ma5_low_gap,
                    ma5_close_gap=ma5_close_gap,
                    ma5_rising=ma5_rising,
                    spike=spike,
                )
            )
            bump("entry")
            triggered = True
            t0 = t + 1
            break

        if not triggered:
            bump(fail_reason)
            t0 += 1

    return signals


def filter_entry_range(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    start: Optional[str] = None,
    end: Optional[str] = None,
    days: int = 0,
) -> List[Signal]:
    if df.empty:
        return []
    start_d = datetime.strptime(start[:10], "%Y-%m-%d").date() if start else None
    end_d = datetime.strptime(end[:10], "%Y-%m-%d").date() if end else None
    if start_d is None and end_d is None and days > 0:
        start_d = (df.index[-1] - pd.Timedelta(days=days)).date()
    kept: List[Signal] = []
    for sig in signals:
        d = df.index[sig.entry_idx].date()
        if start_d is not None and d < start_d:
            continue
        if end_d is not None and d > end_d:
            continue
        kept.append(sig)
    return kept


def filter_market_trend(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    market_bull_dates: Optional[set],
    funnel: Optional[Dict[str, int]] = None,
) -> List[Signal]:
    """零未來函數大盤濾網：僅保留訊號當日加權指數符合多頭條件的進場。"""
    if market_bull_dates is None:
        return list(signals)
    kept: List[Signal] = []
    for sig in signals:
        d = df.index[sig.entry_idx].date()
        if d in market_bull_dates:
            kept.append(sig)
        elif funnel is not None:
            funnel["market_below_ma"] = funnel.get("market_below_ma", 0) + 1
    return kept


# ---------------------------------------------------------------------------
# Trade Simulation & Statistics
# ---------------------------------------------------------------------------


def _fwd_daily_pct(close: np.ndarray, ref_idx: int, ref_price: float, sessions: int) -> Optional[float]:
    target_idx = ref_idx + sessions
    if target_idx >= len(close) or ref_price <= 0:
        return None
    return float(close[target_idx] / ref_price - 1.0)


def _compute_stop_price(
    entry_price: float,
    sig_low: float,
    sig_ma5: float,
    spike_low: float,
    p: VolShrinkParams,
) -> float:
    if p.stop_mode in ("spike_low", "close_spike"):
        anchor = spike_low
    else:
        anchor = min(sig_low, sig_ma5) * (1.0 - p.stop_buffer)
    raw_risk_pct = (entry_price - anchor) / entry_price if entry_price > 0 else p.min_stop_pct
    clamped_pct = min(max(raw_risk_pct, p.min_stop_pct), p.max_stop_pct)
    return entry_price * (1.0 - clamped_pct)


def simulate(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    params: Optional[VolShrinkParams] = None,
) -> List[TradeResult]:
    p = params or VolShrinkParams()
    open_, high, low, close, _vol, _tov = _ohlc_arrays(df, use_adj=p.use_adj_ohlc)
    ma5 = sma(close, 5)
    trail_series = sma(close, max(2, p.trail_ma)) if p.exit_mode == "grace_ma_trail" else ma5
    n = len(close)
    trades: List[TradeResult] = []
    last_exit_idx = -1

    for sig in signals:
        if p.no_overlap and sig.spike.spike_idx <= last_exit_idx:
            continue
        sig_idx = sig.entry_idx
        if p.entry_mode == "next_open":
            if sig_idx + 1 >= n:
                continue
            exec_idx = sig_idx + 1
            entry_px = float(open_[exec_idx])
            scan_start = exec_idx  # 隔日開盤進場後，當日盤中即受停損／停利保護
        else:
            exec_idx = sig_idx
            entry_px = float(sig.entry_price)
            scan_start = exec_idx + 1

        stop = _compute_stop_price(entry_px, float(low[sig_idx]), sig.ma5, sig.spike.spike_low, p)
        risk = entry_px - stop
        target = (entry_px + p.target_r * risk) if p.exit_mode == "r_target" else 0.0
        # close_spike 結構停損：收盤跌破 max(spike_low, entry*(1-max_stop_pct)) 出場，另設盤中災難硬停損
        close_stop_level = max(sig.spike.spike_low, entry_px * (1.0 - p.max_stop_pct))
        disaster_level = entry_px * (1.0 - p.disaster_stop_pct)

        exit_idx = exec_idx
        exit_px = entry_px
        reason = "open"
        last = min(n - 1, exec_idx + p.time_bars)

        for k in range(scan_start, last + 1):
            held = k - exec_idx
            # 1. 停損檢查
            if p.stop_mode == "close_spike":
                if float(low[k]) <= disaster_level:
                    fill = min(float(open_[k]), disaster_level) if k > exec_idx or p.entry_mode == "close" else disaster_level
                    exit_idx, exit_px, reason = k, fill, "disaster_stop"
                    break
                if float(close[k]) < close_stop_level:
                    exit_idx, exit_px, reason = k, float(close[k]), "struct_stop"
                    break
            else:
                if float(low[k]) <= stop:
                    fill = min(float(open_[k]), stop) if k > exec_idx or p.entry_mode == "close" else stop
                    exit_idx, exit_px, reason = k, fill, "stop"
                    break

            # 2. 固定 R 停利模式（若跳空越過停利則以開盤價成交）
            if p.exit_mode == "r_target" and float(high[k]) >= target:
                fill = max(float(open_[k]), target) if k > exec_idx or p.entry_mode == "close" else target
                exit_idx, exit_px, reason = k, fill, "target"
                break

            # 3. 五日線移動停利模式：收盤跌破 MA5 出場
            if p.exit_mode == "ma5_trail" and not np.isnan(ma5[k]) and float(close[k]) < float(ma5[k]):
                exit_idx, exit_px, reason = k, float(close[k]), "ma5_break"
                break

            # 4. 寬限汰弱＋無上限波段均線追蹤模式（grace_ma_trail）
            if p.exit_mode == "grace_ma_trail" and held >= p.grace_bars:
                if not np.isnan(trail_series[k]) and float(close[k]) < float(trail_series[k]):
                    lbl = "grace_weak" if held == p.grace_bars else f"ma{p.trail_ma}_trail"
                    exit_idx, exit_px, reason = k, float(close[k]), lbl
                    break
        else:
            if last > exec_idx or (p.entry_mode == "next_open" and last == exec_idx and scan_start <= last):
                if last == n - 1 and last < exec_idx + p.time_bars:
                    exit_idx, exit_px, reason = last, float(close[last]), "open"
                else:
                    exit_idx, exit_px, reason = last, float(close[last]), "time"

        last_exit_idx = exit_idx
        trades.append(
            TradeResult(
                signal=sig,
                exec_entry_idx=exec_idx,
                exit_idx=exit_idx,
                entry_price=entry_px,
                exit_price=exit_px,
                stop_price=stop,
                target_price=target,
                pnl_points=exit_px - entry_px,
                pnl_pct=(exit_px / entry_px - 1.0) if entry_px > 0 else 0.0,
                exit_reason=reason,
                fwd_1d=_fwd_daily_pct(close, exec_idx, entry_px, 1),
                fwd_3d=_fwd_daily_pct(close, exec_idx, entry_px, 3),
                fwd_5d=_fwd_daily_pct(close, exec_idx, entry_px, 5),
                fwd_10d=_fwd_daily_pct(close, exec_idx, entry_px, 10),
                cost_pct=p.cost_pct,
            )
        )
    return trades


def _r_curve(by_exit: Dict[pd.Timestamp, float]) -> Tuple[float, float]:
    total = peak = drawdown = 0.0
    for ts in sorted(by_exit):
        total += by_exit[ts]
        peak = max(peak, total)
        drawdown = max(drawdown, peak - total)
    return total, drawdown


def summarize_trades(trades: Sequence[TradeResult]) -> dict:
    pnls = [float(t.pnl_points) for t in trades]
    pcts = [float(t.pnl_pct) for t in trades]
    rs = [float(t.pnl_r) for t in trades]
    net_pcts = [float(t.net_pnl_pct) for t in trades]
    net_rs = [float(t.net_pnl_r) for t in trades]
    n = len(trades)
    wins = sum(1 for x in pnls if x > 0)
    net_wins = sum(1 for x in net_pcts if x > 0)
    closed = [t for t in trades if t.exit_reason != "open"]
    closed_wins = sum(1 for t in closed if t.pnl_points > 0)
    closed_net_wins = sum(1 for t in closed if t.net_pnl_pct > 0)
    closed_pcts = [float(t.pnl_pct) for t in closed]
    reasons: Dict[str, int] = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

    pos_net = sum(x for x in net_pcts if x > 0)
    neg_net = abs(sum(x for x in net_pcts if x < 0))
    net_pf = (pos_net / neg_net) if neg_net > 1e-12 else (99.0 if pos_net > 0 else 0.0)
    if n > 1:
        arr_net = np.asarray(net_pcts, dtype=float)
        sd = float(arr_net.std(ddof=1))
        net_t_stat = float(arr_net.mean() / (sd / np.sqrt(n))) if sd > 1e-12 else 0.0
    else:
        net_t_stat = 0.0

    def _avg_fwd(attr: str) -> Optional[float]:
        xs = [getattr(t, attr) for t in trades if getattr(t, attr) is not None]
        return float(sum(xs) / len(xs)) if xs else None

    def _win_fwd(attr: str) -> Optional[float]:
        xs = [getattr(t, attr) for t in trades if getattr(t, attr) is not None]
        return (100.0 * sum(1 for x in xs if x > 0) / len(xs)) if xs else None

    return {
        "count": n,
        "wins": wins,
        "win_rate": 100.0 * wins / n if n else 0.0,
        "net_wins": net_wins,
        "net_win_rate": 100.0 * net_wins / n if n else 0.0,
        "closed": len(closed),
        "open": n - len(closed),
        "closed_win_rate": 100.0 * closed_wins / len(closed) if closed else 0.0,
        "net_closed_win_rate": 100.0 * closed_net_wins / len(closed) if closed else 0.0,
        "closed_avg_pct": float(sum(closed_pcts) / len(closed_pcts)) if closed_pcts else 0.0,
        "total_pct": float(sum(pcts)),
        "avg_pct": float(sum(pcts) / n) if n else 0.0,
        "net_avg_pct": float(sum(net_pcts) / n) if n else 0.0,
        "median_pct": float(np.median(pcts)) if n else 0.0,
        "net_median_pct": float(np.median(net_pcts)) if n else 0.0,
        "best_pct": float(max(pcts)) if n else 0.0,
        "net_best_pct": float(max(net_pcts)) if n else 0.0,
        "worst_pct": float(min(pcts)) if n else 0.0,
        "net_worst_pct": float(min(net_pcts)) if n else 0.0,
        "total_r": float(sum(rs)),
        "avg_r": float(sum(rs) / n) if n else 0.0,
        "net_total_r": float(sum(net_rs)),
        "net_avg_r": float(sum(net_rs) / n) if n else 0.0,
        "net_pf": float(net_pf),
        "net_t_stat": float(net_t_stat),
        "reasons": reasons,
        "fwd_1d": _avg_fwd("fwd_1d"),
        "fwd_3d": _avg_fwd("fwd_3d"),
        "fwd_5d": _avg_fwd("fwd_5d"),
        "fwd_10d": _avg_fwd("fwd_10d"),
        "fwd_1d_win": _win_fwd("fwd_1d"),
    }


def summarize_hits(hits: Sequence[TwHit]) -> dict:
    stats = summarize_trades([h.trade for h in hits])
    batch_size = Counter(h.df.index[h.trade.exec_entry_idx] for h in hits)
    by_exit: Dict[pd.Timestamp, float] = {}
    net_by_exit: Dict[pd.Timestamp, float] = {}
    shared: Dict[pd.Timestamp, float] = {}
    for hit in hits:
        entry_ts = hit.df.index[hit.trade.exec_entry_idx]
        exit_ts = hit.df.index[hit.trade.exit_idx]
        r = hit.trade.pnl_r
        nr = hit.trade.net_pnl_r
        by_exit[exit_ts] = by_exit.get(exit_ts, 0.0) + r
        net_by_exit[exit_ts] = net_by_exit.get(exit_ts, 0.0) + nr
        shared[exit_ts] = shared.get(exit_ts, 0.0) + r / batch_size[entry_ts]
    total_r, dd_r = _r_curve(by_exit)
    net_total_r, net_dd_r = _r_curve(net_by_exit)
    shared_r, shared_dd = _r_curve(shared)
    stats.update(
        total_r=total_r,
        avg_r=(total_r / len(hits)) if hits else 0.0,
        max_drawdown_r=dd_r,
        net_total_r=net_total_r,
        net_avg_r=(net_total_r / len(hits)) if hits else 0.0,
        net_max_drawdown_r=net_dd_r,
        shared_total_r=shared_r,
        shared_drawdown_r=shared_dd,
    )
    return stats


# ---------------------------------------------------------------------------
# 2D Empirical Grid Verification (Volume Shrink × MA5 Distance)
# ---------------------------------------------------------------------------


def classify_ma5_bucket(low_gap: float, close_gap: float, ma5_rising: bool) -> str:
    """對齊書中四種五日線位置情境。"""
    if close_gap < -0.010 or not ma5_rising:
        return "broken_or_falling"  # 大幅跌破五日線或五日線下彎
    if low_gap <= 0.015 and close_gap <= 0.035:
        return "touch_hold"         # 書中 6/1 箭頭②：碰到五日線且守穩
    if close_gap <= 0.055:
        return "near_above"         # 懸空略高於五日線（未碰線，乖離 <= 5.5%）
    return "far_above"              # 書中 5/31①、6/5③：離五日線過遠 (> 5.5%)


def collect_post_spike_observations(
    row: dict,
    df: pd.DataFrame,
    params: VolShrinkParams,
    start: Optional[str] = None,
    end: Optional[str] = None,
    days: int = 0,
    market_bull_dates: Optional[set] = None,
) -> List[PostSpikeObs]:
    """收集所有合格爆量日之後 1~max_wait 日的觀察點（不預篩量縮與均線距離），用於二維對照驗證。"""
    if len(df) < 25:
        return []
    open_, high, low, close, vol, tov = _ohlc_arrays(df, use_adj=params.use_adj_ohlc)
    ma5 = sma(close, 5)
    ma10 = sma(close, 10)
    ma20 = sma(close, 20)
    vol_ma20 = sma(vol, 20)

    start_d = datetime.strptime(start[:10], "%Y-%m-%d").date() if start else None
    end_d = datetime.strptime(end[:10], "%Y-%m-%d").date() if end else None
    if start_d is None and end_d is None and days > 0:
        start_d = (df.index[-1] - pd.Timedelta(days=days)).date()

    dummy_bump = lambda _k: None  # noqa: E731
    # 不限制 pre_gain_20d 收集全樣本，方便後續切分低位階 vs 高位階
    scan_p = replace(params, max_pre_gain_20d=None)
    tight_ma5_p = replace(params, stop_mode="ma5", min_stop_pct=0.025, max_stop_pct=0.060, exit_mode="r_target", target_r=2.0, time_bars=8)
    n = len(close)
    out: List[PostSpikeObs] = []

    for t0 in range(21, n - 1):
        spike = _find_spike_at(t0, open_, high, low, close, vol, ma5, ma20, vol_ma20, scan_p, dummy_bump, turnover_arr=tov)
        if spike is None:
            continue
        spike_mid = 0.5 * (float(open_[t0]) + spike.spike_close)
        last_t = min(n - 1, t0 + params.max_wait)
        for t in range(t0 + 1, last_t + 1):
            if params.max_consol_vol_ratio > 0 and float(vol[t]) >= params.max_consol_vol_ratio * spike.spike_vol:
                break
            if float(close[t]) < spike.spike_low:
                break
            if params.hold_spike_mid and float(close[t]) < spike_mid:
                break
            if np.isnan(ma5[t]) or np.isnan(ma5[t - 1]) or float(ma5[t]) <= 0:
                continue
            prev_c = float(close[t - 1])
            day_ret = (float(close[t]) / prev_c - 1.0) if prev_c > 0 else 0.0
            if params.limit_up_guard > 0 and day_ret <= -params.limit_up_guard:
                break
            if params.limit_up_guard > 0 and day_ret >= params.limit_up_guard:
                continue
            bear_body = ((float(open_[t]) - float(close[t])) / prev_c) if (prev_c > 0 and open_[t] > close[t]) else 0.0
            if params.max_consol_bear_body > 0 and bear_body > params.max_consol_bear_body:
                break
            obs_d = df.index[t].date()
            if start_d is not None and obs_d < start_d:
                continue
            if end_d is not None and obs_d > end_d:
                continue

            vr_spike = float(vol[t]) / spike.spike_vol
            vr_prev = (float(vol[t]) / float(vol[t - 1])) if vol[t - 1] > 0 else 999.0
            low_gap = float(low[t]) / float(ma5[t]) - 1.0
            close_gap = float(close[t]) / float(ma5[t]) - 1.0
            rising = float(ma5[t]) > float(ma5[t - 1])

            pseudo_sig = Signal(
                entry_idx=t,
                entry_price=float(close[t]),
                wait_days=t - t0,
                vol_ratio_spike=vr_spike,
                vol_ratio_prev=vr_prev,
                ma5=float(ma5[t]),
                ma10=float(ma10[t]) if not np.isnan(ma10[t]) else float(ma5[t]),
                ma20=float(ma20[t]) if not np.isnan(ma20[t]) else float(ma5[t]),
                ma5_low_gap=low_gap,
                ma5_close_gap=close_gap,
                ma5_rising=rising,
                spike=spike,
            )
            tr_list = simulate(df, [pseudo_sig], params)
            if not tr_list:
                continue
            tr = tr_list[0]
            tr_tight = simulate(df, [pseudo_sig], tight_ma5_p)
            tight_r = tr_tight[0].pnl_r if tr_tight else 0.0
            is_bull = True if market_bull_dates is None else (obs_d in market_bull_dates)
            out.append(
                PostSpikeObs(
                    code=row["code"],
                    name=row["name"],
                    obs_date=df.index[t],
                    wait_days=t - t0,
                    vol_ratio_spike=vr_spike,
                    vol_ratio_prev=vr_prev,
                    ma5_low_gap=low_gap,
                    ma5_close_gap=close_gap,
                    ma5_rising=rising,
                    pre_gain_20d=spike.pre_gain_20d,
                    fwd_1d=tr.fwd_1d,
                    fwd_3d=tr.fwd_3d,
                    fwd_5d=tr.fwd_5d,
                    fwd_10d=tr.fwd_10d,
                    sim_pnl_pct=tr.pnl_pct,
                    sim_pnl_r=tr.pnl_r,
                    sim_win=tr.pnl_points > 0,
                    sim_closed=tr.exit_reason != "open",
                    market_bull=is_bull,
                    ma5_stop_r=tight_r,
                )
            )
    return out


def summarize_obs_subset(obs: Sequence[PostSpikeObs]) -> dict:
    n = len(obs)
    if n == 0:
        return {
            "count": 0,
            "fwd_1d_win": None,
            "fwd_1d": None,
            "fwd_3d": None,
            "fwd_5d": None,
            "closed_win_rate": None,
            "avg_pct": None,
            "avg_r": None,
            "total_r": 0.0,
        }
    f1 = [o.fwd_1d for o in obs if o.fwd_1d is not None]
    f3 = [o.fwd_3d for o in obs if o.fwd_3d is not None]
    f5 = [o.fwd_5d for o in obs if o.fwd_5d is not None]
    closed = [o for o in obs if o.sim_closed]
    return {
        "count": n,
        "fwd_1d_win": (100.0 * sum(1 for x in f1 if x > 0) / len(f1)) if f1 else None,
        "fwd_1d": (sum(f1) / len(f1)) if f1 else None,
        "fwd_3d": (sum(f3) / len(f3)) if f3 else None,
        "fwd_5d": (sum(f5) / len(f5)) if f5 else None,
        "closed_win_rate": (100.0 * sum(1 for o in closed if o.sim_win) / len(closed)) if closed else None,
        "avg_pct": sum(o.sim_pnl_pct for o in obs) / n,
        "avg_r": sum(o.sim_pnl_r for o in obs) / n,
        "total_r": sum(o.sim_pnl_r for o in obs),
    }


def build_verification_grid(all_obs: Sequence[PostSpikeObs], use_market_bull: bool = False) -> dict:
    """建立「量縮門檻 × 五日線距離」與「大盤環境／量縮基準／位階」實證比較表。"""
    active_obs = [o for o in all_obs if o.market_bull] if use_market_bull else list(all_obs)
    vol_cuts = [
        ("< 12%（書中最佳）", lambda o: o.vol_ratio_spike <= 0.12),
        ("< 25%（書中標準）", lambda o: o.vol_ratio_spike <= 0.25),
        ("12%～25%（次佳區間）", lambda o: 0.12 < o.vol_ratio_spike <= 0.25),
        ("< 40%（台股放寬）", lambda o: o.vol_ratio_spike <= 0.40),
        ("25%～40%（溫和量縮）", lambda o: 0.25 < o.vol_ratio_spike <= 0.40),
        (">= 40%（量縮不足對照）", lambda o: o.vol_ratio_spike > 0.40),
    ]
    ma_buckets = [
        ("touch_hold", "② 碰五日線且守穩 (Low<=+1.5%, Close -1%~+3.5%)"),
        ("near_above", "懸空略高五日線 (未碰線, Close<=+5.5%)"),
        ("far_above", "①③ 離五日線過遠 (Close > +5.5%)"),
        ("broken_or_falling", "跌破五日線或均線下彎 (Close < -1% 或 MA5↓)"),
    ]

    matrix: List[dict] = []
    for v_label, v_fn in vol_cuts:
        v_sub = [o for o in active_obs if v_fn(o)]
        for b_key, b_label in ma_buckets:
            cell = [o for o in v_sub if classify_ma5_bucket(o.ma5_low_gap, o.ma5_close_gap, o.ma5_rising) == b_key]
            matrix.append(
                {
                    "vol_bucket": v_label,
                    "ma5_bucket_key": b_key,
                    "ma5_bucket": b_label,
                    **summarize_obs_subset(cell),
                }
            )

    touch_all_raw = [
        o for o in all_obs if classify_ma5_bucket(o.ma5_low_gap, o.ma5_close_gap, o.ma5_rising) == "touch_hold"
    ]
    touch_active = [
        o for o in active_obs if classify_ma5_bucket(o.ma5_low_gap, o.ma5_close_gap, o.ma5_rising) == "touch_hold"
    ]
    tight_sub = [o for o in touch_active if o.vol_ratio_spike <= 0.25]
    tight_summary = summarize_obs_subset(tight_sub)
    if tight_sub:
        tight_summary = {
            **tight_summary,
            "closed_win_rate": 100.0 * sum(1 for o in tight_sub if o.ma5_stop_r > 0) / len(tight_sub),
            "avg_r": sum(o.ma5_stop_r for o in tight_sub) / len(tight_sub),
            "total_r": sum(o.ma5_stop_r for o in tight_sub),
        }
    ablation = [
        {
            "label": "大盤環境：全天候不濾大盤 + 量縮<25% + 碰 MA5",
            **summarize_obs_subset([o for o in touch_all_raw if o.vol_ratio_spike <= 0.25]),
        },
        {
            "label": "大盤環境：加權 ^TWII > MA20 多頭期 + 量縮<25% + 碰 MA5",
            **summarize_obs_subset([o for o in touch_all_raw if o.market_bull and o.vol_ratio_spike <= 0.25]),
        },
        {
            "label": "大盤環境：加權 ^TWII <= MA20 空頭/修正期 + 量縮<25% + 碰 MA5",
            **summarize_obs_subset([o for o in touch_all_raw if (not o.market_bull) and o.vol_ratio_spike <= 0.25]),
        },
        {
            "label": "停損比較：緊貼 MA5 盤中窄停損（易被下影線洗出）",
            **tight_summary,
        },
        {
            "label": "停損比較：守 t0 爆量長紅低點停損（主力成本防線）",
            **summarize_obs_subset(tight_sub),
        },
        {
            "label": "量縮基準：字面相對前一日 (t-1) < 25% + 碰 MA5",
            **summarize_obs_subset([o for o in touch_active if o.vol_ratio_prev <= 0.25]),
        },
        {
            "label": "位階拆解：低位階起漲 (前20日漲幅<=20%) + 量縮<25% + 碰 MA5",
            **summarize_obs_subset(
                [
                    o
                    for o in touch_active
                    if o.vol_ratio_spike <= 0.25 and o.pre_gain_20d is not None and o.pre_gain_20d <= 0.20
                ]
            ),
        },
        {
            "label": "位階拆解：高位階追高 (前20日已漲>20%) + 量縮<25% + 碰 MA5",
            **summarize_obs_subset(
                [
                    o
                    for o in touch_active
                    if o.vol_ratio_spike <= 0.25 and o.pre_gain_20d is not None and o.pre_gain_20d > 0.20
                ]
            ),
        },
    ]
    return {"total_observations": len(active_obs), "raw_observations": len(all_obs), "matrix": matrix, "ablation": ablation}


# ---------------------------------------------------------------------------
# Charting & HTML Report
# ---------------------------------------------------------------------------


def _setup_cjk() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.sans-serif"] = [
                font_manager.FontProperties(fname=fp).get_name(),
                "DejaVu Sans",
            ]
            plt.rcParams["axes.unicode_minus"] = False
            break


def _trade_window(df: pd.DataFrame, trade: TradeResult, pad_left: int = 18, pad_right: int = 10) -> Tuple[int, int]:
    sig = trade.signal
    start = max(0, min(sig.spike.spike_idx, sig.entry_idx, trade.exec_entry_idx) - pad_left)
    end = min(len(df) - 1, max(trade.exit_idx, trade.exec_entry_idx) + pad_right)
    return start, end


def draw_trade_png(
    df: pd.DataFrame,
    trade: TradeResult,
    path: Optional[Path],
    trade_no: int,
    title_extra: str = "",
    use_adj: bool = False,
) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    _setup_cjk()
    sig = trade.signal
    start, end = _trade_window(df, trade)
    window = df.iloc[start : end + 1]
    xs = list(range(len(window)))
    if use_adj and "AdjClose" in window.columns:
        o, h, l, c = window["AdjOpen"], window["AdjHigh"], window["AdjLow"], window["AdjClose"]
        close_full = df["AdjClose"].astype(float)
    else:
        o, h, l, c = window["Open"], window["High"], window["Low"], window["Close"]
        close_full = df["Close"].astype(float)
    vol = window["Volume"]

    fig, (ax, axv) = plt.subplots(
        2,
        1,
        figsize=(10.4, 5.8),
        sharex=True,
        gridspec_kw={"height_ratios": [3.1, 1.15]},
        facecolor="#0c1210",
    )
    for a in (ax, axv):
        a.set_facecolor("#101814")
        a.tick_params(colors="#8aa193", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#2a3a33")

    sx = sig.spike.spike_idx - start
    sig_x = sig.entry_idx - start
    ex = trade.exec_entry_idx - start
    xx = trade.exit_idx - start

    colors_v = []
    for k in range(len(window)):
        up = float(c.iloc[k]) >= float(o.iloc[k])
        # 台股習慣／書中圖例：上漲紅 K、下跌綠/藍 K；與 repo 既有深色主題協調，標註清楚
        col = "#ef4444" if up else "#38bdf8"
        ax.vlines(xs[k], float(l.iloc[k]), float(h.iloc[k]), color=col, lw=0.9)
        y0, y1 = min(float(o.iloc[k]), float(c.iloc[k])), max(float(o.iloc[k]), float(c.iloc[k]))
        if y1 == y0:
            y1 = y0 + max(float(h.iloc[k]) - float(l.iloc[k]), float(c.iloc[k]) * 0.002) * 0.15
        ax.add_patch(Rectangle((xs[k] - 0.35, y0), 0.7, y1 - y0, facecolor=col, edgecolor=col, lw=0.3))
        if k == sx:
            colors_v.append("#f97316")
        elif k == sig_x:
            colors_v.append("#f472b6")
        else:
            colors_v.append("#ef444499" if up else "#38bdf899")

    axv.bar(xs, vol.astype(float) / 1000.0, width=0.78, color=colors_v, linewidth=0)
    axv.set_ylabel("張數(千股)", color="#8aa193", fontsize=8)
    # 畫出爆量日 25% 與 12% 量縮參考虛線
    spike_lots = sig.spike.spike_vol / 1000.0
    axv.axhline(spike_lots * 0.25, color="#f0c14b", ls="--", lw=0.8, alpha=0.75, label="25%量縮線")
    axv.axhline(spike_lots * 0.12, color="#f472b6", ls=":", lw=0.8, alpha=0.85, label="12%極縮線")
    axv.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="#c8d5cc", ncol=2)

    for n_ma, col in MA_COLORS.items():
        ma = close_full.rolling(n_ma, min_periods=n_ma).mean().iloc[start : end + 1]
        lw = 1.85 if n_ma == 5 else 1.2
        ax.plot(xs, ma, color=col, lw=lw, label=f"MA{n_ma}" + (" (五日線)" if n_ma == 5 else ""))

    ax.axhline(trade.stop_price, color="#ff5252", ls=":", lw=1.0, alpha=0.85, label="停損")
    if trade.target_price > trade.entry_price:
        ax.axhline(trade.target_price, color="#3dba7a", ls=":", lw=1.0, alpha=0.8, label="停利")

    if 0 <= sx < len(window):
        ax.axvline(sx, color="#f97316", ls=":", lw=0.85, alpha=0.75)
        ax.annotate(
            f"爆量 {sig.spike.vol_mult_prev:.1f}x",
            (sx, float(h.iloc[sx])),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            color="#fdba74",
            fontsize=8,
            fontweight="bold",
        )

    if 0 <= ex < len(window):
        ax.axvline(ex, color="#f472b6", ls="--", lw=0.95)
        ax.scatter(
            [ex],
            [trade.entry_price],
            s=240,
            facecolors="none",
            edgecolors="#f472b6",
            linewidths=2.1,
            marker="o",
            zorder=6,
        )
        ax.annotate(
            f"縮{sig.vol_ratio_spike*100:.0f}%·進",
            (ex, trade.entry_price),
            textcoords="offset points",
            xytext=(0, 11),
            ha="center",
            color="#f9a8d4",
            fontsize=8,
            fontweight="bold",
        )

    if 0 <= xx < len(window):
        is_open = trade.exit_reason == "open"
        exit_col = "#79c0ff" if is_open else ("#00c805" if trade.pnl_points > 0 else "#ff5252")
        ax.axvline(xx, color=exit_col, ls=":", lw=0.9)
        ax.scatter(
            [xx],
            [trade.exit_price],
            s=240,
            facecolors="none",
            edgecolors=exit_col,
            linewidths=2.1,
            marker="o",
            zorder=6,
        )
        ax.annotate(
            "估" if is_open else "出",
            (xx, trade.exit_price),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            color=exit_col,
            fontsize=8,
            fontweight="bold",
        )

    et = df.index[trade.exec_entry_idx]
    xt = df.index[trade.exit_idx]
    extra = f"{title_extra}  " if title_extra else ""
    ax.set_title(
        f"#{trade_no}  {extra}{et.strftime('%Y-%m-%d')} → {xt.strftime('%m-%d')}  "
        f"{trade.exit_reason}  {trade.pnl_pct*100:+.2f}% ({trade.pnl_r:+.2f}R)",
        color="#e8f0ea",
        fontsize=10.5,
    )
    ax.legend(loc="upper left", fontsize=7.2, frameon=False, labelcolor="#c8d5cc", ncol=3)
    step = max(1, len(window) // 7)
    ticks = list(range(0, len(window), step))
    axv.set_xticks(ticks)
    axv.set_xticklabels([window.index[i].strftime("%m-%d") for i in ticks], color="#8aa193")
    fig.tight_layout(pad=0.45)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=110, facecolor=fig.get_facecolor(), format="png")
    plt.close(fig)
    data = buf.getvalue()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def _fmt_pct(val: Optional[float], digits: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val * 100:+.{digits}f}%"


def _fmt_rate(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val:.1f}%"


def _git_branch() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO, text=True)
        return out.strip() or "main"
    except Exception:  # noqa: BLE001
        return "main"


def write_view_html(src: Path) -> Path:
    src = src.resolve()
    rel = src.parent.relative_to(REPO).as_posix()
    base = f"https://raw.githubusercontent.com/yubogoodman-droid/NQ/{_git_branch()}/{rel}/"
    text = src.read_text(encoding="utf-8").replace("src='img/", f"src='{base}img/")
    out = src.with_name("view.html")
    out.write_text(text, encoding="utf-8")
    return out


def _render_grid_html(grid: Optional[dict]) -> str:
    if not grid:
        return ""
    rows_html: List[str] = []
    for r in grid.get("matrix", []):
        is_target_zone = r["ma5_bucket_key"] == "touch_hold" and (
            "< 12%" in r["vol_bucket"] or "< 25%" in r["vol_bucket"] or "< 40%" in r["vol_bucket"]
        )
        row_style = " style='background:#13261c'" if is_target_zone else ""
        avg_r = f"{r['avg_r']:+.2f}R" if r["avg_r"] is not None else "—"
        r_cls = "pnl-win" if (r["avg_r"] or 0) > 0 else ("pnl-loss" if (r["avg_r"] or 0) < 0 else "pnl-flat")
        f1_cls = "pnl-win" if (r["fwd_1d"] or 0) > 0 else ("pnl-loss" if (r["fwd_1d"] or 0) < 0 else "pnl-flat")
        rows_html.append(
            f"<tr{row_style}>"
            f"<td>{escape(r['vol_bucket'])}</td>"
            f"<td>{escape(r['ma5_bucket'])}</td>"
            f"<td style='text-align:right'>{r['count']}</td>"
            f"<td style='text-align:right'>{_fmt_rate(r['fwd_1d_win'])}</td>"
            f"<td style='text-align:right' class='{f1_cls}'>{_fmt_pct(r['fwd_1d'])}</td>"
            f"<td style='text-align:right'>{_fmt_pct(r['fwd_3d'])}</td>"
            f"<td style='text-align:right'>{_fmt_pct(r['fwd_5d'])}</td>"
            f"<td style='text-align:right'>{_fmt_rate(r['closed_win_rate'])}</td>"
            f"<td style='text-align:right' class='{r_cls}'><b>{avg_r}</b></td>"
            "</tr>"
        )

    ab_rows: List[str] = []
    for a in grid.get("ablation", []):
        avg_r = f"{a['avg_r']:+.2f}R" if a["avg_r"] is not None else "—"
        r_cls = "pnl-win" if (a["avg_r"] or 0) > 0 else ("pnl-loss" if (a["avg_r"] or 0) < 0 else "pnl-flat")
        ab_rows.append(
            "<tr>"
            f"<td>{escape(a['label'])}</td>"
            f"<td style='text-align:right'>{a['count']}</td>"
            f"<td style='text-align:right'>{_fmt_rate(a['fwd_1d_win'])}</td>"
            f"<td style='text-align:right'>{_fmt_pct(a['fwd_1d'])}</td>"
            f"<td style='text-align:right'>{_fmt_pct(a['fwd_5d'])}</td>"
            f"<td style='text-align:right'>{_fmt_rate(a['closed_win_rate'])}</td>"
            f"<td style='text-align:right' class='{r_cls}'><b>{avg_r}</b></td>"
            f"<td style='text-align:right'>{a['total_r']:+.2f}R</td>"
            "</tr>"
        )

    return f"""
<section class="summary">
<h2>書中核心假說實證矩陣（爆量後 1～5 日全觀察點 N={grid.get('total_observations', 0)}）</h2>
<p class="muted">直接對照《社畜的財務自由計畫》p.142–143 兩大宣稱：
(1) 爆量後量縮 <code>&lt;12%</code> / <code>&lt;25%</code> / <code>&lt;40%</code> 的差異；
(2) 即使量縮，若<strong>離五日線過遠（箭頭①③）隔天上漲機率是否真的較低</strong>、而<strong>碰到五日線守穩（箭頭②）是否期望值最高</strong>。</p>
<div class="table-wrap">
<table class="grid-table">
<thead><tr>
<th>量縮區間 (Vol / 爆量日)</th><th>五日線位置情境</th><th>樣本</th>
<th>隔日上漲率</th><th>+1d 平均</th><th>+3d 平均</th><th>+5d 平均</th><th>交易勝率</th><th>平均期望 R</th>
</tr></thead>
<tbody>{''.join(rows_html)}</tbody>
</table>
</div>
<h2>延伸盲點驗證：量縮比較基準 &amp; 起漲位階拆解</h2>
<div class="table-wrap">
<table class="grid-table">
<thead><tr>
<th>對照組別</th><th>樣本</th><th>隔日上漲率</th><th>+1d 平均</th><th>+5d 平均</th><th>交易勝率</th><th>平均 R</th><th>總 R</th>
</tr></thead>
<tbody>{''.join(ab_rows)}</tbody>
</table>
</div>
</section>
"""


def write_report_html(
    path: Path,
    hits: Sequence[TwHit],
    universe: Sequence[dict],
    period: str,
    date: str,
    params: VolShrinkParams,
    funnel: Optional[Dict[str, int]] = None,
    grid: Optional[dict] = None,
    embed: bool = False,
) -> Path:
    stats = summarize_hits(hits)
    fun = funnel or {}
    reasons = stats.get("reasons") or {}
    cutoff = universe[-1]["amount"] / 1e8 if universe else 0.0

    cards: List[str] = []
    for i, hit in enumerate(hits, 1):
        t = hit.trade
        sig = t.signal
        sp = sig.spike
        df = hit.df
        st_dt = df.index[sp.spike_idx]
        et_dt = df.index[t.exec_entry_idx]
        xt_dt = df.index[t.exit_idx]
        cls = "pnl-win" if t.net_pnl_pct > 0 else ("pnl-flat" if t.net_pnl_pct == 0 else "pnl-loss")
        risk = t.entry_price - t.stop_price
        label = f"{hit.row['code']} {hit.row['name']}"
        if embed:
            png_bytes = draw_trade_png(df, t, None, i, title_extra=label, use_adj=params.use_adj_ohlc)
            b64 = base64.b64encode(png_bytes).decode("ascii")
            img_src = f"data:image/png;base64,{b64}"
        else:
            img_name = f"t{i:02d}_{hit.row['code']}_{et_dt.strftime('%Y%m%d')}.png"
            draw_trade_png(df, t, path.parent / "img" / img_name, i, title_extra=label, use_adj=params.use_adj_ohlc)
            img_src = f"img/{escape(img_name)}"

        pre_tag = (
            f"<span class='tag'>前20d {sp.pre_gain_20d*100:+.1f}%</span>"
            if sp.pre_gain_20d is not None
            else ""
        )
        tgt_txt = f"{t.target_price:.2f}" if t.target_price > 0 else f"無上限(沿MA{params.trail_ma})"
        held_bars = t.exit_idx - t.exec_entry_idx
        cards.append(
            "<article class='trade-card'>"
            "<header class='card-header'>"
            f"<div class='card-title'><span class='trade-no'>#{i} · {escape(label)}</span>"
            f"<span class='trade-time'>爆量 {st_dt.strftime('%Y-%m-%d')} → 進場 {et_dt.strftime('%Y-%m-%d')} → 出場 {xt_dt.strftime('%Y-%m-%d')}（持有 {held_bars} 日）</span></div>"
            f"<div class='card-pnl {cls}'>扣費淨 {t.net_pnl_pct*100:+.2f}% ({t.net_pnl_r:+.2f}R) <span style='font-size:12px;color:#8b949e'>稅前 {t.pnl_pct*100:+.2f}%</span></div>"
            "</header>"
            f"<div class='tags'><span class='tag'>{escape(hit.row['symbol'])}</span>"
            f"<span class='tag'>{escape(t.exit_reason)}</span>"
            f"<span class='tag'>爆量 {sp.vol_mult_prev:.1f}x / {sp.vol_mult_ma20:.1f}x均量 (+{sp.spike_ret*100:.1f}%)</span>"
            f"<span class='tag' style='color:#f472b6'>量縮至 {sig.vol_ratio_spike*100:.1f}% (前日比 {sig.vol_ratio_prev*100:.1f}%)</span>"
            f"<span class='tag'>等 {sig.wait_days} 日</span>"
            f"<span class='tag'>Low距MA5 {sig.ma5_low_gap*100:+.2f}% / 收距MA5 {sig.ma5_close_gap*100:+.2f}%</span>"
            f"{pre_tag}</div>"
            "<pre class='trade-detail'>"
            f"entry {t.entry_price:.2f}  stop {t.stop_price:.2f} (−{risk:.2f} / {risk/t.entry_price*100:.1f}%)  "
            f"target {tgt_txt}  exit {t.exit_price:.2f} ({t.exit_reason})\n"
            f"爆量日 {st_dt.strftime('%Y-%m-%d')} 收 {sp.spike_close:.2f} 低 {sp.spike_low:.2f} "
            f"成交額 {sp.turnover/1e8:.2f}億 ({sp.vol_mult_ma20:.1f}x MA20量)\n"
            f"五日線 MA5 {sig.ma5:.2f} / MA10 {sig.ma10:.2f} / MA20 {sig.ma20:.2f}\n"
            f"順向報酬 +1d {_fmt_pct(t.fwd_1d)}  +3d {_fmt_pct(t.fwd_3d)}  +5d {_fmt_pct(t.fwd_5d)}  +10d {_fmt_pct(t.fwd_10d)}"
            "</pre>"
            f"<div class='mini-chart'><img src='{img_src}' alt='{escape(label)}' "
            "style='width:100%;display:block;border-radius:10px'/></div>"
            "</article>"
        )

    ref_desc = "相對 t0 爆量日成交量" if params.shrink_ref == "spike" else "相對前一交易日 (t−1) 成交量"
    pre_desc = (
        f"；要求爆量前 20 日漲幅 ≤ {params.max_pre_gain_20d*100:.0f}%（低位階起漲）"
        if params.max_pre_gain_20d is not None
        else "（不限前 20 日漲幅）"
    )
    if params.exit_mode == "r_target":
        exit_desc = f"停利 {params.target_r:g}R 或持有 {params.time_bars} 日收盤時間出場"
    elif params.exit_mode == "grace_ma_trail":
        exit_desc = (
            f"前 <code>{params.grace_bars}</code> 日寬限期僅守結構停損防洗盤；滿 <code>{params.grace_bars}</code> 日起若收盤跌破 "
            f"<code>MA{params.trail_ma}</code> 則汰弱／移動停利出場（<strong>不設停利上限</strong>，捕捉右尾大波段，最長持有 {params.time_bars} 日）"
        )
    else:
        exit_desc = f"收盤跌破五日線（Close &lt; MA5）移動出場，或最多持有 {params.time_bars} 日"

    if params.stop_mode == "close_spike":
        stop_desc = (
            f"<strong>收盤結構停損</strong>（收盤跌破爆量紅 K 低點 <code>spike_low</code> 或 <code>−{params.max_stop_pct*100:.1f}%</code> 出場，"
            f"另設盤中閃崩硬停損 <code>−{params.disaster_stop_pct*100:.1f}%</code>，避開盤中下影線洗盤）"
        )
    elif params.stop_mode == "spike_low":
        stop_desc = f"盤中觸及爆量長紅最低點 <code>spike_low</code>（限制於 <code>{params.min_stop_pct*100:.1f}%～{params.max_stop_pct*100:.1f}%</code>）"
    else:
        stop_desc = f"緊貼五日線 <code>min(Low[t], MA5[t]) × (1 − {params.stop_buffer*100:.1f}%)</code>"

    rising_txt = f" 且 <code>MA{params.market_ma}</code> 當日上彎" if params.market_ma_rising else ""
    mkt_desc = (
        f"<li><b>大盤多頭濾網</b>：訊號當日加權指數 <code>^TWII 收盤 &gt; MA{params.market_ma}</code>{rising_txt}（排除空頭與死貓跳逆勢接刀，零未來函數）。</li>"
        if params.market_ma > 0
        else "<li><b>大盤濾網</b>：關閉（全天候進場）。</li>"
    )

    tov_yi = params.min_spike_turnover / 1e8
    if params.ma5_mode == "air_refuel":
        mode_title = "乾淨書本長相・高姿態量縮不碰線（空中加油 ≥5億）"
        ma5_rule_html = (
            f"<li><b>五日線高姿態鎖碼（空中加油）</b>：粉色五日線 <code>MA5[t] &gt; MA5[t−1]</code> 上彎，"
            f"當日最低價<strong>完全不碰五日線</strong>（<code>Low[t]/MA5[t]−1 &gt; +{params.min_low_ma5_gap*100:.1f}%</code>），"
            f"且收盤強勢高掛於五日線上方（<code>Close[t]/MA5[t]−1 ≥ +{params.min_close_ma5_gap*100:.1f}%</code>），"
            "代表爆量後主力完全鎖碼不給五日線低接機會。</li>"
        )
        stat_subtitle = f"量縮 ≤ {params.max_vol_ratio*100:.0f}% + 高掛不碰五日線 ≥ +{params.min_close_ma5_gap*100:.1f}%"
    elif params.ma5_mode == "above":
        mode_title = f"優化波段旗艦版・{tov_yi:g}億機構突破量縮守五日線（沿 MA{params.trail_ma} 抱波段）"
        ma5_rule_html = (
            f"<li><b>統一五日線強勢守穩區</b>：粉色五日線 <code>MA5[t] &gt; MA5[t−1]</code> 上彎，"
            f"收盤守穩五日線（<code>−{params.max_ma5_break*100:.1f}% ≤ Close[t]/MA5[t]−1 ≤ +{params.max_close_ma5_gap*100:.1f}%</code>），"
            "<strong>不強迫最低價壓回碰線</strong>（同時涵蓋淺回踩與強勢高掛鎖碼，消除只買到轉弱次等股的逆向選擇）。</li>"
        )
        stat_subtitle = f"爆量 ≥{tov_yi:g}億 + 量縮 ≤{params.max_vol_ratio*100:.0f}% 守五日線上方 + {params.grace_bars}日汰弱/沿MA{params.trail_ma}抱波段"
    else:
        if tov_yi >= 9.5:
            mode_title = "乾淨書本長相・10億主流焦點回踩五日線"
        elif tov_yi >= 4.5:
            mode_title = "乾淨書本長相・5億主力回踩五日線（短打對照）"
        else:
            mode_title = "爆量起漲 → 量縮回踩五日線（書中標準版）"
        ma5_rule_html = (
            f"<li><b>五日線支撐確認</b>：粉色五日線 <code>MA5[t] &gt; MA5[t−1]</code> 上彎，"
            f"當日最低價觸碰或貼近五日線（<code>Low[t]/MA5[t]−1 ≤ +{params.max_low_ma5_gap*100:.1f}%</code>），"
            f"收盤不離五日線過遠（<code>≤ +{params.max_close_ma5_gap*100:.1f}%</code>）且不大幅跌破五日線（<code>≥ −{params.max_ma5_break*100:.1f}%</code>）。</li>"
        )
        stat_subtitle = f"量縮 ≤ {params.max_vol_ratio*100:.0f}% + 碰五日線守穩"

    clean_consol_desc = (
        f"；<strong>乾淨整理濾網</strong>：整理期間不准爆出 <code>≥ {params.max_consol_vol_ratio*100:.0f}%</code> 爆量日出貨量、"
        f"不准收黑實體 <code>&gt; {params.max_consol_bear_body*100:.1f}%</code> 長黑倒貨 K"
        + ("、且收盤須守在爆量紅 K 實體中值以上（橫盤等五日線追上）" if params.hold_spike_mid else "")
    )
    adj_note = "已啟用還原權息（AdjOHLC）消除除息假破線，成交額維持歷史當日真實金額；" if params.use_adj_ohlc else ""
    reason_summary = " · ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])) or "無"

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>台股日線 · {escape(mode_title)}</title>
<style>
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,"Noto Sans TC",sans-serif}}
.page{{max-width:880px;margin:0 auto;padding:14px 12px 36px}}
.summary{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px 16px;margin-bottom:14px}}
h1{{font-size:19px;margin:0 0 6px}} h2{{font-size:15px;margin:16px 0 8px;color:#f0f6fc}}
.muted{{color:#8b949e;font-size:13px;line-height:1.6}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}}
.card{{background:#0d1117;padding:10px 12px;border-radius:10px;min-width:96px;border:1px solid #21262d}}
.card b{{display:block;font-size:18px;margin-top:4px}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:14px;margin-bottom:14px}}
.card-header{{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}}
.trade-no{{font-weight:700}} .trade-time{{font-size:12px;color:#8b949e;display:block}}
.card-pnl{{font-weight:700}} .pnl-win{{color:#00c805}} .pnl-loss{{color:#ff5252}} .pnl-flat{{color:#8b949e}}
.tags{{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}}
.tag{{font-size:11px;padding:3px 8px;border-radius:999px;border:1px solid #30363d;color:#79c0ff}}
.trade-detail{{background:#0d1117;padding:10px;border-radius:10px;font-size:12px;white-space:pre-wrap;overflow-x:auto}}
.empty{{text-align:center;color:#8b949e;padding:40px 12px;border:1px solid #30363d;border-radius:14px}}
.rules{{margin:0;padding-left:1.25em;color:#c9d1d9;font-size:13px;line-height:1.65}}
.rules li{{margin-bottom:5px}}
code{{font-size:12px;background:#0d1117;padding:1px 5px;border-radius:4px;color:#f9a8d4}}
.note{{margin-top:8px;padding:8px 10px;background:#0d1117;border-radius:8px;color:#f0c14b;font-size:12px}}
.table-wrap{{overflow-x:auto;margin-top:8px}}
.grid-table{{width:100%;border-collapse:collapse;font-size:12px}}
.grid-table th,.grid-table td{{padding:7px 8px;border-bottom:1px solid #21262d;text-align:left;white-space:nowrap}}
.grid-table th{{color:#8b949e;background:#0d1117;font-weight:600}}
</style></head><body>
<div class="page">
<section class="summary">
<h1>台股日線「{escape(mode_title)}」回測報告</h1>
<p class="muted">{escape(period)} · 事前選股基準日 {escape(date)} · 掃描 {len(universe)} 檔普通股（末名基準日成交額約 {cutoff:.2f} 億）</p>
<h2>量化規則（經 2022–2026 五年樣本內外驗證・零未來函數）</h2>
<ol class="rules">
<li><b>爆量起漲日 (t0)</b>：日成交量 <code>Vol[t0] ≥ {params.min_spike_mult:g} × Vol[t0−1]</code>（比前日增加 {(params.min_spike_mult-1)*100:.0f}% 以上），
且 <code>Vol[t0] ≥ {params.min_vol_ma20_mult:g} × 前20日均量</code>、當日成交額 <code>≥ {params.min_spike_turnover/1e8:.2f} 億</code>；
當日收強勢紅 K、漲幅 <code>≥ {params.min_spike_ret*100:.1f}%</code>、收盤站上 MA5{' 與 MA20（排除空頭反彈）' if params.require_spike_above_ma20 else ''}且收在振幅 <code>≥ {params.min_spike_close_pos*100:.0f}%</code>{pre_desc}。</li>
<li><b>量縮整理日 (t ∈ t0+1..t0+{params.max_wait})</b>：{ref_desc} <code>≤ {params.max_vol_ratio*100:.0f}%</code>{clean_consol_desc}；排除單日漲跌幅 <code>≥ {params.limit_up_guard*100:.1f}%</code> 的漲跌停鎖死無量棒。</li>
{ma5_rule_html}
{mkt_desc}
<li><b>進出場與風控</b>：進場方式 <code>{escape(params.entry_mode)}</code>；停損設於 {stop_desc}；{exit_desc}。</li>
</ol>
<p class="note">{adj_note}已內建扣除台股來回交易成本 <b>{params.cost_pct*100:.2f}%</b>（證交稅 0.3%＋手續費＋滑價）。圖中粉紅粗線＝五日線（MA5）、淺藍＝十日線（MA10）、黃線＝月線（MA20）、紫線＝季線（MA60）。</p>
<h2>主策略回測統計（{escape(stat_subtitle)}）</h2>
<p class="muted">漏斗：原始倍量 {fun.get('vol_spike_raw', 0)} → 通過爆量起漲 {fun.get('spike_ok', 0)} → 出現量縮 {fun.get('vol_shrunk', 0)} → 原始訊號 {fun.get('entry', 0)} → 區間與大盤濾網後成交 {stats['count']}
（均量不足 {fun.get('fail_vol_ma20', 0)} · 成交額不足 {fun.get('fail_turnover', 0)} · 非強勢紅K {fun.get('fail_spike_bull', 0)} · 壓MA20下 {fun.get('fail_spike_above_ma20', 0)} · 長上影 {fun.get('fail_spike_wick', 0)} · 次日爆量倒貨 {fun.get('consol_dump_vol', 0)} · 破紅K中值 {fun.get('broke_spike_mid', 0)} · 長黑倒貨 {fun.get('consol_long_black', 0)} · 離MA5太遠 {fun.get('ma5_too_far', 0)} · 未達高姿態 {fun.get('not_high_tight', 0)} · 跌破MA5 {fun.get('ma5_broken', 0)} · 漲停鎖量 {fun.get('limit_up_locked', 0)} · 逾時 {fun.get('wait_timeout', 0)} · 大盤濾網剔除 {fun.get('market_below_ma', 0)}）
<br/>出場分佈：{escape(reason_summary)}
<br/>進場後順向表現：隔日上漲率 {_fmt_rate(stats.get('fwd_1d_win'))} · +1d {_fmt_pct(stats.get('fwd_1d'))} · +3d {_fmt_pct(stats.get('fwd_3d'))} · +5d {_fmt_pct(stats.get('fwd_5d'))} · +10d {_fmt_pct(stats.get('fwd_10d'))}</p>
<div class="cards">
<div class="card">訊號筆數<b>{stats['count']}</b></div>
<div class="card">扣費淨均報酬<b class="{'pnl-win' if stats['net_avg_pct']>=0 else 'pnl-loss'}">{stats['net_avg_pct']*100:+.2f}%</b></div>
<div class="card">扣費淨 PF<b>{stats['net_pf']:.2f}</b></div>
<div class="card">扣費總 R<b class="{'pnl-win' if stats['net_total_r']>=0 else 'pnl-loss'}">{stats['net_total_r']:+.2f}R</b></div>
<div class="card">統計 t 值<b>{stats['net_t_stat']:+.2f}</b></div>
<div class="card">扣費勝率<b>{stats['net_closed_win_rate']:.1f}%</b></div>
<div class="card">稅前均報酬<b class="{'pnl-win' if stats['avg_pct']>=0 else 'pnl-loss'}">{stats['avg_pct']*100:+.2f}%</b></div>
<div class="card">最大回撤<b>{stats['net_max_drawdown_r']:.2f}R</b></div>
<div class="card">最佳單筆(淨)<b class="pnl-win">{stats['net_best_pct']*100:+.2f}%</b></div>
<div class="card">最差單筆(淨)<b class="pnl-loss">{stats['net_worst_pct']*100:+.2f}%</b></div>
</div>
<p class="muted">同日進場均分 1R 試算（稅前）：總計 {stats['shared_total_r']:+.2f}R，最大回撤 {stats['shared_drawdown_r']:.2f}R。</p>
</section>
{_render_grid_html(grid)}
{''.join(cards) or "<div class='empty'>此區間與參數下無符合訊號（如大盤處於季線空頭保護期或條件較嚴格）</div>"}
</div></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Scanning & CLI Entrypoint
# ---------------------------------------------------------------------------


def dump_results_json(
    path: Path,
    hits: Sequence[TwHit],
    stats: dict,
    funnel: dict,
    grid: Optional[dict],
    extra: dict,
) -> Path:
    rows = []
    for hit in hits:
        t = hit.trade
        sig = t.signal
        sp = sig.spike
        df = hit.df
        rows.append(
            {
                "code": hit.row["code"],
                "name": hit.row["name"],
                "symbol": hit.row["symbol"],
                "spike_date": df.index[sp.spike_idx].strftime("%Y-%m-%d"),
                "signal_date": df.index[sig.entry_idx].strftime("%Y-%m-%d"),
                "entry_date": df.index[t.exec_entry_idx].strftime("%Y-%m-%d"),
                "exit_date": df.index[t.exit_idx].strftime("%Y-%m-%d"),
                "held_bars": t.exit_idx - t.exec_entry_idx,
                "wait_days": sig.wait_days,
                "spike_mult_prev": sp.vol_mult_prev,
                "spike_mult_ma20": sp.vol_mult_ma20,
                "spike_ret": sp.spike_ret,
                "spike_turnover": sp.turnover,
                "pre_gain_20d": sp.pre_gain_20d,
                "vol_ratio_spike": sig.vol_ratio_spike,
                "vol_ratio_prev": sig.vol_ratio_prev,
                "ma5_low_gap": sig.ma5_low_gap,
                "ma5_close_gap": sig.ma5_close_gap,
                "entry": t.entry_price,
                "stop": t.stop_price,
                "target": t.target_price,
                "exit": t.exit_price,
                "reason": t.exit_reason,
                "pnl_pct": t.pnl_pct,
                "net_pnl_pct": t.net_pnl_pct,
                "pnl_r": t.pnl_r,
                "net_pnl_r": t.net_pnl_r,
                "fwd_1d": t.fwd_1d,
                "fwd_3d": t.fwd_3d,
                "fwd_5d": t.fwd_5d,
                "fwd_10d": t.fwd_10d,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stats": stats,
        "funnel": funnel,
        "extra": extra,
        "grid": grid,
        "hits": rows,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="台股日線「機構爆量量縮守五日線 → 無上限波段追蹤」回測與實證驗證")
    ap.add_argument(
        "--preset",
        choices=["swing", "swing10", "liquid", "liquid10", "air_refuel", "book"],
        default="swing",
        help="策略預設：swing=15億機構波段旗艦(預設), swing10=10億機構波段, liquid=舊版5億短打, liquid10=舊版10億短打, air_refuel=空中加油短打, book=書本字面",
    )
    ap.add_argument("--date", default="", help="事前選股基準日 YYYYMMDD（建議設在 --start 之前避免事後選股）")
    ap.add_argument("--limit", type=int, default=0, help="基準日成交額前 N 檔普通股；預設 0 = 全市場上市櫃普通股")
    ap.add_argument("--min-price", type=float, default=12.0, help="基準日最低股價門檻，預設 12 元")
    ap.add_argument("--max-price", type=float, default=0.0, help="基準日最高股價門檻，預設 0 = 不限（納入千金主流領頭羊）")
    ap.add_argument("--days", type=int, default=180, help="回測最近 N 日進場訊號（有 --start/--end 時忽略）")
    ap.add_argument("--start", default="", help="回測進場起日 YYYY-MM-DD（含）")
    ap.add_argument("--end", default="", help="回測截止日 YYYY-MM-DD（含）")
    ap.add_argument("--range", dest="range_", default="5y", help="Yahoo 日 K 下載區間，預設 5y")
    ap.add_argument("--ma5-mode", choices=["touch", "air_refuel", "above"], default=None, help="覆寫五日線模式")
    ap.add_argument("--spike-mult", type=float, default=None, help="覆寫爆量日相對前一日倍數")
    ap.add_argument("--vol-ma20-mult", type=float, default=None, help="覆寫爆量日相對前20日均量倍數")
    ap.add_argument("--min-turnover", type=float, default=None, help="覆寫爆量日最低成交額（元）")
    ap.add_argument("--min-spike-ret", type=float, default=None, help="覆寫爆量日最低漲幅")
    ap.add_argument("--max-pre-gain", type=float, default=None, help="若 >=0（如 0.20），要求爆量前 20 日漲幅 <= 此值")
    ap.add_argument("--max-vol-ratio", type=float, default=None, help="覆寫量縮比例上限")
    ap.add_argument("--shrink-ref", choices=["spike", "prev"], default=None, help="覆寫量縮比較基準")
    ap.add_argument("--max-wait", type=int, default=None, help="覆寫爆量後最多觀察幾個交易日")
    ap.add_argument("--low-ma5-gap", type=float, default=None, help="touch 模式最低價距 MA5 上限")
    ap.add_argument("--close-ma5-gap", type=float, default=None, help="touch / above 模式收盤價距 MA5 上限")
    ap.add_argument("--min-low-ma5-gap", type=float, default=None, help="air_refuel 模式最低價距 MA5 下限")
    ap.add_argument("--min-close-ma5-gap", type=float, default=None, help="air_refuel 模式收盤價距 MA5 下限")
    ap.add_argument("--ma5-break", type=float, default=None, help="收盤跌破 MA5 容許度")
    ap.add_argument("--market-ma", type=int, default=None, help="加權指數 ^TWII 收盤須 > MA(N)；設 0 關閉")
    ap.add_argument("--entry-mode", choices=["close", "next_open"], default=None, help="進場時機：close 或 next_open")
    ap.add_argument("--stop-mode", choices=["spike_low", "close_spike", "ma5"], default=None, help="停損基準")
    ap.add_argument("--exit-mode", choices=["r_target", "ma5_trail", "grace_ma_trail"], default=None, help="出場模式")
    ap.add_argument("--grace-bars", type=int, default=None, help="grace_ma_trail 寬限交易日數")
    ap.add_argument("--trail-ma", type=int, default=None, help="grace_ma_trail 追蹤均線天數（如 10 或 20）")
    ap.add_argument("--target-r", type=float, default=None, help="停利 R 倍數")
    ap.add_argument("--time-bars", type=int, default=None, help="最長持有交易日數")
    ap.add_argument("--cost-pct", type=float, default=None, help="來回交易成本比例，預設 0.0055 (0.55%)")
    ap.add_argument("--grid", action="store_true", help="計算並輸出（量縮比例 × 五日線距離）二維實證表")
    ap.add_argument("--workers", type=int, default=8, help="平行下載執行緒數，預設 8")
    ap.add_argument("--cache-dir", default="", help="日 K JSON 本地快取目錄（加速多組參數重複驗證）")
    ap.add_argument("--pages", action="store_true", help="依 preset 自動輸出至 docs/tw-vol-shrink-*/index.html")
    ap.add_argument("--embed", action="store_true", help="將 K 線圖以 Base64 內嵌於單一 HTML")
    ap.add_argument("--html", default="", help="自訂 HTML 輸出路徑")
    ap.add_argument("--json", dest="json_path", default="", help="自訂 JSON 輸出路徑")
    args = ap.parse_args(argv)

    params = preset_params(
        args.preset,
        ma5_mode=args.ma5_mode,
        min_spike_mult=args.spike_mult,
        min_vol_ma20_mult=args.vol_ma20_mult,
        min_spike_turnover=args.min_turnover,
        min_spike_ret=args.min_spike_ret,
        max_pre_gain_20d=(args.max_pre_gain if (args.max_pre_gain is not None and args.max_pre_gain >= 0) else None),
        max_wait=args.max_wait,
        shrink_ref=args.shrink_ref,
        max_vol_ratio=args.max_vol_ratio,
        max_low_ma5_gap=args.low_ma5_gap,
        max_close_ma5_gap=args.close_ma5_gap,
        min_low_ma5_gap=args.min_low_ma5_gap,
        min_close_ma5_gap=args.min_close_ma5_gap,
        max_ma5_break=args.ma5_break,
        market_ma=(max(0, args.market_ma) if args.market_ma is not None else None),
        entry_mode=args.entry_mode,
        stop_mode=args.stop_mode,
        exit_mode=args.exit_mode,
        grace_bars=args.grace_bars,
        trail_ma=args.trail_ma,
        target_r=args.target_r,
        time_bars=args.time_bars,
        cost_pct=args.cost_pct,
    )

    sess = _make_session()
    start = args.start.strip() or None
    end = args.end.strip() or None
    days = 0 if (start or end) else args.days

    # 若未指定 --date 且有 --start，預設自動採用 --start 前一日作為事前選股基準日！
    if args.date:
        raw_date = args.date.strip()
    elif start:
        d0 = datetime.strptime(start[:10], "%Y-%m-%d").date() - timedelta(days=1)
        raw_date = d0.strftime("%Y%m%d")
    else:
        raw_date = last_tw_session_yyyymmdd()
    date = resolve_twse_date(raw_date, session=sess)

    max_px = None if args.max_price <= 0 else float(args.max_price)
    universe, dropped = fetch_universe(
        date,
        limit=args.limit,
        max_price=max_px,
        min_price=args.min_price,
        session=sess,
    )
    if not universe:
        print("no stocks in universe", file=sys.stderr)
        return 1
    print(
        f"preset={args.preset} mode={params.ma5_mode} universe date={date} kept={len(universe)} dropped={len(dropped)} "
        f"start={start} end={end} days={days} spike>={params.min_spike_mult}x/{params.min_vol_ma20_mult}xMA20 "
        f"tov>={params.min_spike_turnover/1e8:.2f}億 shrink<={params.max_vol_ratio:.0%} "
        f"market_ma={params.market_ma}{'(↑)' if params.market_ma_rising else ''} stop={params.stop_mode} exit={params.exit_mode}"
    )

    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None
    market_bull_dates: Optional[set] = None
    grid_bull_dates: Optional[set] = None
    ma_n = params.market_ma if params.market_ma > 0 else 20
    try:
        twii_df = backtest_bars(fetch_yahoo_daily("^TWII", args.range_, cache_dir=cache_dir, session=sess), end=end)
        if len(twii_df) > ma_n:
            twii_c = twii_df["Close"].to_numpy(float)
            twii_ma = sma(twii_c, ma_n)
            grid_bull_dates = {
                twii_df.index[i].date()
                for i in range(ma_n, len(twii_df))
                if not np.isnan(twii_ma[i])
                and twii_c[i] > twii_ma[i]
                and (not params.market_ma_rising or (i > ma_n and not np.isnan(twii_ma[i - 1]) and twii_ma[i] > twii_ma[i - 1]))
            }
            if params.market_ma > 0:
                market_bull_dates = grid_bull_dates
            print(
                f"index ^TWII bars={len(twii_df)} bull_days(>MA{ma_n}{'↑' if params.market_ma_rising else ''})={len(grid_bull_dates)}"
            )
    except Exception as exc:  # noqa: BLE001
        if params.market_ma > 0:
            raise RuntimeError(f"無法取得 ^TWII 大盤資料: {exc}") from exc

    bars_by_code: Dict[str, pd.DataFrame] = {}
    errors = 0

    def _job(row: dict) -> Tuple[str, pd.DataFrame, str]:
        try:
            df = fetch_yahoo_daily(row["symbol"], args.range_, cache_dir=cache_dir)
            return row["code"], df, ""
        except Exception as exc:  # noqa: BLE001
            return row["code"], pd.DataFrame(), str(exc)[:80]

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_job, r): r for r in universe}
        for idx, fut in enumerate(as_completed(futs), 1):
            code, df, err = fut.result()
            if err or df.empty:
                errors += 1
            else:
                bars_by_code[code] = backtest_bars(df, end=end)
            if idx % 300 == 0 or idx == len(universe):
                print(f"  fetched [{idx}/{len(universe)}] ok={len(bars_by_code)} err={errors}")

    hits: List[TwHit] = []
    funnel: Dict[str, int] = {}
    all_obs: List[PostSpikeObs] = []

    for row in universe:
        df = bars_by_code.get(row["code"])
        if df is None or len(df) < 25:
            continue
        local_fun: Dict[str, int] = {}
        sigs = detect_signals(df, params, funnel=local_fun)
        for k, v in local_fun.items():
            funnel[k] = funnel.get(k, 0) + v
        sigs = filter_entry_range(df, sigs, start=start, end=end, days=days)
        sigs = filter_market_trend(df, sigs, market_bull_dates, funnel=funnel)
        trades = simulate(df, sigs, params)
        for tr in trades:
            hits.append(TwHit(row=row, trade=tr, df=df))
        if args.grid:
            all_obs.extend(
                collect_post_spike_observations(
                    row, df, params, start=start, end=end, days=days, market_bull_dates=grid_bull_dates
                )
            )

    hits.sort(key=lambda h: (h.df.index[h.trade.exec_entry_idx], h.row["code"]))
    stats = summarize_hits(hits)
    print(
        f"done stocks={len(bars_by_code)} trades={stats['count']} "
        f"gross_avg={stats['avg_pct']*100:+.2f}% | NET(after {params.cost_pct*100:.2f}%): "
        f"WR={stats['net_closed_win_rate']:.1f}% net_avg={stats['net_avg_pct']*100:+.2f}% "
        f"PF={stats['net_pf']:.2f} net_total_R={stats['net_total_r']:+.2f}R DD={stats['net_max_drawdown_r']:.2f}R "
        f"t={stats['net_t_stat']:+.2f} best={stats['net_best_pct']*100:+.2f}%"
    )

    grid_data = build_verification_grid(all_obs, use_market_bull=params.market_ma > 0) if args.grid else None
    if grid_data:
        print(f"\n--- 2D Verification Matrix (N={grid_data['total_observations']}) ---")
        for r in grid_data["matrix"]:
            if r["count"] == 0:
                continue
            print(
                f"  {r['vol_bucket']:<18} | {r['ma5_bucket']:<40} | N={r['count']:3d} "
                f"| +1dWin={_fmt_rate(r['fwd_1d_win']):>6} +1d={_fmt_pct(r['fwd_1d']):>7} "
                f"+5d={_fmt_pct(r['fwd_5d']):>7} | WR={_fmt_rate(r['closed_win_rate']):>6} "
                f"avgR={r['avg_r']:+.2f}R"
            )
        print("\n--- Ablation Comparisons ---")
        for a in grid_data["ablation"]:
            avg_r_txt = f"{a['avg_r']:+.2f}R" if a["avg_r"] is not None else "—"
            print(
                f"  {a['label']:<52} | N={a['count']:3d} | +1dWin={_fmt_rate(a['fwd_1d_win']):>6} "
                f"+1d={_fmt_pct(a['fwd_1d']):>7} +5d={_fmt_pct(a['fwd_5d']):>7} "
                f"| WR={_fmt_rate(a['closed_win_rate']):>6} avgR={avg_r_txt}"
            )

    default_pages = PRESET_PAGES.get(args.preset, PAGES)
    html_path = Path(args.html).resolve() if args.html else (default_pages if args.pages else None)
    if html_path:
        period_label = f"{start or '—'}～{end or '最新'} · Yahoo {args.range_} 日K" if (start or end) else f"近 {days} 日 · Yahoo {args.range_} 日K"
        write_report_html(
            html_path,
            hits,
            universe,
            period_label,
            date,
            params,
            funnel=funnel,
            grid=grid_data,
            embed=args.embed,
        )
        if not args.embed and REPO in html_path.parents:
            write_view_html(html_path)
        print(f"html={html_path}")

    json_path = Path(args.json_path).resolve() if args.json_path else (html_path.with_name("hits.json") if html_path else None)
    if json_path:
        extra = {
            "preset": args.preset,
            "date": date,
            "limit": args.limit,
            "universe_count": len(universe),
            "start": start,
            "end": end,
            "days": days,
            "params": asdict(params),
            "generated": datetime.now(TPE).isoformat(timespec="seconds"),
        }
        dump_results_json(json_path, hits, stats, funnel, grid_data, extra)
        print(f"json={json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
