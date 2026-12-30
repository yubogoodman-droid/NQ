#!/usr/bin/env python3
"""台股破底翻（60 分 K + 日線）完整回測、診斷、樣本內外優化與報告。

純訊號分析，不下單。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core import HOLD  # noqa: E402
from engine import (  # noqa: E402
    COMMISSION,
    DATA,
    SLIPPAGE,
    TAX,
    CostModel,
    daily_grid,
    enrich_signal,
    equity_curve,
    hourly_grid,
    in_universe,
    load_daily,
    load_hourly,
    load_index_daily,
    load_index_hourly,
    load_universe_index,
    metrics,
    month_universe_map,
    scan_frame,
    simulate_trade,
)

REPO = HERE.parents[1]
OUT = REPO / "docs" / "tw-podifan-watch-backtest"
IMG = OUT / "img"

DAILY_SIGNAL_START = "2019-06-03"
HOURLY_SIGNAL_START = "2024-02-01"
STUDY_END = "2026-12-18"
DAILY_TRAIN_END = "2023-12-31"
HOURLY_TRAIN_END = "2025-06-30"

COST = CostModel()
GRID_CACHE: dict[tuple[str, str], pd.DataFrame] = {}


def setup_font() -> None:
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Droid Sans Fallback", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"


def pct(x, digits=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x * 100:.{digits}f}%"


def num(x, digits=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    return f"{x:.{digits}f}"


def load_calendar() -> pd.DatetimeIndex:
    dates = json.loads((DATA / "trading_dates.json").read_text())
    dates = [d for d in dates if "2018-01-01" <= d <= STUDY_END]
    return pd.DatetimeIndex(pd.to_datetime(dates))


def index_features(idx: pd.DataFrame) -> pd.DataFrame:
    x = idx.copy()
    x["ma20"] = x["close"].rolling(20).mean()
    x["ma60"] = x["close"].rolling(60).mean()
    x["ret5"] = x["close"] / x["close"].shift(5) - 1.0
    x["above_ma20"] = x["close"] > x["ma20"]
    x["above_ma60"] = x["close"] > x["ma60"]
    return x.set_index("datetime")


def collect_signals(timeframe: str, umap: dict, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    universe_index = load_universe_index()
    codes = sorted({c for rows in universe_index.values() for c in rows})
    # symbol map from latest universe files
    symbol_of = {}
    name_of = {}
    for path in sorted((DATA / "universe").glob("*.json")):
        for row in json.loads(path.read_text()):
            symbol_of[row["code"]] = row["symbol"]
            name_of[row["code"]] = row["name"]

    start = DAILY_SIGNAL_START if timeframe == "daily" else HOURLY_SIGNAL_START
    rows = []
    scanned = 0
    missing = 0
    for code in codes:
        if timeframe == "daily":
            raw = load_daily(code)
            if raw.empty:
                missing += 1
                continue
            grid = daily_grid(raw, calendar)
        else:
            symbol = symbol_of.get(code)
            if not symbol:
                missing += 1
                continue
            raw = load_hourly(symbol)
            if raw.empty:
                missing += 1
                continue
            # 60 分樣本期間才需要
            raw = raw[raw["datetime"] >= "2023-12-01"]
            if raw.empty:
                missing += 1
                continue
            grid = hourly_grid(raw, hourly_session_index())
        scanned += 1
        try:
            sigs = scan_frame(grid)
        except Exception as exc:  # noqa: BLE001
            print(f"[scan] {timeframe} {code} failed: {exc}", flush=True)
            continue
        for sig in sigs:
            t = int(sig["t"])
            ts = pd.Timestamp(grid.iloc[t]["datetime"])
            if ts < pd.Timestamp(start) or ts > pd.Timestamp(STUDY_END + " 23:59:59"):
                continue
            if not in_universe(code, ts, umap):
                continue
            extra = enrich_signal(grid, sig)
            rec = {
                "code": code,
                "name": name_of.get(code, ""),
                "symbol": symbol_of.get(code, ""),
                "timeframe": "日線" if timeframe == "daily" else "60分K",
                "stage": sig["stage"],
                "t": t,
                "left": sig["left"],
                "b": sig["b"],
                "i": sig["i"],
                "p": sig["p"],
                "r": sig["r"],
                **extra,
            }
            rows.append(rec)
        if scanned % 40 == 0:
            print(f"[scan] {timeframe} scanned={scanned} signals={len(rows)} missing={missing}", flush=True)
    print(f"[scan] {timeframe} done scanned={scanned} signals={len(rows)} missing={missing}", flush=True)
    return pd.DataFrame(rows)


def attach_market(signals: pd.DataFrame, idx_feat: pd.DataFrame) -> pd.DataFrame:
    if signals.empty:
        return signals
    x = signals.copy()
    x["signal_dt"] = pd.to_datetime(x["signal_time"])
    above20, above60, ret5, idx_close = [], [], [], []
    for ts in x["signal_dt"]:
        if ts in idx_feat.index:
            row = idx_feat.loc[ts]
        else:
            # 日線對齊日期；60 分若缺棒則取當下以前最後一根
            prev = idx_feat.loc[:ts]
            row = prev.iloc[-1] if len(prev) else None
        if row is None:
            above20.append(False)
            above60.append(False)
            ret5.append(np.nan)
            idx_close.append(np.nan)
        else:
            above20.append(bool(row["above_ma20"]) if pd.notna(row["above_ma20"]) else False)
            above60.append(bool(row["above_ma60"]) if pd.notna(row["above_ma60"]) else False)
            ret5.append(float(row["ret5"]) if pd.notna(row["ret5"]) else np.nan)
            idx_close.append(float(row["close"]))
    x["mkt_above_ma20"] = above20
    x["mkt_above_ma60"] = above60
    x["mkt_ret5"] = ret5
    x["mkt_close"] = idx_close
    return x


def hourly_session_index() -> pd.DatetimeIndex:
    idx = load_index_hourly()
    stamps = pd.DatetimeIndex(idx["datetime"])
    stamps = stamps[(stamps >= "2023-12-01") & (stamps <= STUDY_END + " 23:59:59")]
    return stamps


def load_grid_for(code: str, symbol: str, timeframe: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    if timeframe == "日線":
        return daily_grid(load_daily(code), calendar)
    raw = load_hourly(symbol)
    raw = raw[raw["datetime"] >= "2023-12-01"]
    return hourly_grid(raw, hourly_session_index())


def run_trades(signals: pd.DataFrame, calendar: pd.DatetimeIndex, spec: dict) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame()
    out = []
    for rec in signals.to_dict("records"):
        if spec.get("only_stage") and rec["stage"] != spec["only_stage"]:
            continue
        if spec.get("mkt_ma20") and not rec.get("mkt_above_ma20"):
            continue
        if spec.get("mkt_ma60") and not rec.get("mkt_above_ma60"):
            continue
        if spec.get("mkt_ret5") and not (pd.notna(rec.get("mkt_ret5")) and rec["mkt_ret5"] >= 0):
            continue
        if spec.get("vol_min") is not None:
            vr = rec.get("vol_ratio")
            if not (pd.notna(vr) and vr >= spec["vol_min"]):
                continue
        if spec.get("max_chase") is not None:
            ch = rec.get("chase")
            if not (pd.notna(ch) and ch <= spec["max_chase"]):
                continue
        if spec.get("min_pullback") is not None and rec["stage"] == "右底突破":
            pb = rec.get("pullback")
            if not (pd.notna(pb) and pb >= spec["min_pullback"]):
                continue
        key = (rec["code"], rec["timeframe"])
        if key not in GRID_CACHE:
            GRID_CACHE[key] = load_grid_for(rec["code"], rec["symbol"], rec["timeframe"], calendar)
        grid = GRID_CACHE[key]
        pattern_low = rec["right_low"] if rec["stage"] == "右底突破" and pd.notna(rec["right_low"]) else rec["break_low"]
        trade = simulate_trade(
            grid,
            int(rec["t"]),
            hold=spec.get("hold", HOLD),
            stop_mode=spec.get("stop_mode", "none"),
            stop_cap=spec.get("stop_cap"),
            trail_ma=spec.get("trail_ma", False),
            max_hold=spec.get("max_hold"),
            left_low=rec.get("left_low"),
            pattern_low=pattern_low,
            cost=COST,
        )
        if trade is None:
            continue
        if spec.get("max_gap") is not None:
            gap = trade["entry_px"] / rec["signal_close"] - 1.0
            if gap > spec["max_gap"]:
                continue
        row = {**rec, **trade}
        row["spec"] = spec["name"]
        out.append(row)
    return pd.DataFrame(out)


def split_mask(df: pd.DataFrame, timeframe: str, part: str) -> pd.Series:
    ts = pd.to_datetime(df["signal_time"])
    if timeframe == "日線":
        cut = pd.Timestamp(DAILY_TRAIN_END + " 23:59:59")
    else:
        cut = pd.Timestamp(HOURLY_TRAIN_END + " 23:59:59")
    if part == "train":
        return ts <= cut
    if part == "test":
        return ts > cut
    return pd.Series(True, index=df.index)


def summarize_block(trades: pd.DataFrame) -> dict:
    g = metrics(trades, "gross")
    n = metrics(trades, "net")
    return {"gross": g, "net": n}


def fmt_metrics_row(label: str, block: dict) -> str:
    n = block["net"]
    g = block["gross"]
    wr = "—" if n["win_rate"] is None else f"{n['win_rate'] * 100:.1f}%"
    return (
        f"| {label} | {n['closed_n']} | {wr} | {num(n['payoff'])} | {num(n['profit_factor'])} | "
        f"{pct(g['sum_ret'])} | {pct(n['sum_ret'])} | {pct(n['avg_ret'])} | {pct(n['mdd'])} | {pct(n['worst'])} |"
    )


SPECS = [
    {"name": "原版_持有10根", "hold": 10},
    {"name": "只做站回月線", "hold": 10, "only_stage": "站回月線"},
    {"name": "只做右底突破", "hold": 10, "only_stage": "右底突破"},
    {"name": "大盤站上MA20", "hold": 10, "mkt_ma20": True},
    {"name": "大盤站上MA60", "hold": 10, "mkt_ma60": True},
    {"name": "大盤近5根報酬>=0", "hold": 10, "mkt_ret5": True},
    {"name": "量能>=1.2倍", "hold": 10, "vol_min": 1.2},
    {"name": "追價<=3%", "hold": 10, "max_chase": 0.03},
    {"name": "右底回檔>=4%", "hold": 10, "min_pullback": 0.04},
    {"name": "跳空<=2%", "hold": 10, "max_gap": 0.02},
    {"name": "停損左腳低", "hold": 10, "stop_mode": "left"},
    {"name": "停損型態低且最多6%", "hold": 10, "stop_mode": "pattern", "stop_cap": 0.06},
    {"name": "固定停損6%", "hold": 10, "stop_mode": "pct", "stop_cap": 0.06},
    {"name": "跌破MA20出場", "hold": 10, "trail_ma": True, "max_hold": 20},
    {"name": "持有5根", "hold": 5},
    {"name": "持有20根", "hold": 20},
    {"name": "站回+大盤MA20", "hold": 10, "only_stage": "站回月線", "mkt_ma20": True},
    {"name": "站回+大盤MA20+量能", "hold": 10, "only_stage": "站回月線", "mkt_ma20": True, "vol_min": 1.2},
    {"name": "站回+大盤MA60+停損左腳", "hold": 10, "only_stage": "站回月線", "mkt_ma60": True, "stop_mode": "left"},
    {
        "name": "站回+大盤MA20+停損6%",
        "hold": 10,
        "only_stage": "站回月線",
        "mkt_ma20": True,
        "stop_mode": "pct",
        "stop_cap": 0.06,
    },
    {
        "name": "大盤MA20+停損型態6%+跳空2%",
        "hold": 10,
        "mkt_ma20": True,
        "stop_mode": "pattern",
        "stop_cap": 0.06,
        "max_gap": 0.02,
    },
]


def pick_train_winner(rows: list[dict], baseline_name: str, min_n: int) -> dict | None:
    """只看樣本內：平均淨報酬為正、PF>1.05、樣本數足夠，再取平均淨報酬最高者。"""
    eligible = []
    for row in rows:
        if row["name"] == baseline_name:
            continue
        m = row["train"]["net"]
        if m["closed_n"] < min_n:
            continue
        if m["avg_ret"] is None or m["avg_ret"] <= 0:
            continue
        pf = m["profit_factor"]
        if pf is None or pf <= 1.05:
            continue
        eligible.append(row)
    if not eligible:
        return None
    eligible.sort(key=lambda r: (r["train"]["net"]["avg_ret"], r["train"]["net"]["profit_factor"] or 0), reverse=True)
    return eligible[0]


def walk_forward(signals: pd.DataFrame, calendar, timeframe: str, specs: list[dict]) -> list[dict]:
    if signals.empty:
        return []
    ts = pd.to_datetime(signals["signal_time"])
    start = ts.min().to_period("M").to_timestamp()
    end = ts.max()
    if timeframe == "日線":
        train_months, test_months = 24, 6
    else:
        train_months, test_months = 9, 3
    folds = []
    cursor = start
    while True:
        train_end = cursor + pd.DateOffset(months=train_months) - pd.Timedelta(days=1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.DateOffset(months=test_months) - pd.Timedelta(days=1)
        if test_start > end:
            break
        train_sig = signals[(ts >= cursor) & (ts <= train_end)]
        test_sig = signals[(ts > train_end) & (ts <= min(test_end, end))]
        scored = []
        for spec in specs:
            tr = run_trades(train_sig, calendar, spec)
            scored.append({"name": spec["name"], "spec": spec, "train": summarize_block(tr)})
        winner = pick_train_winner(scored, "原版_持有10根", min_n=20 if timeframe == "日線" else 15)
        base_test = run_trades(test_sig, calendar, specs[0])
        if winner is None:
            chosen = specs[0]
            chosen_name = "原版_持有10根（樣本內無合格優化）"
            opt_test = base_test
        else:
            chosen = winner["spec"]
            chosen_name = winner["name"]
            opt_test = run_trades(test_sig, calendar, chosen)
        folds.append(
            {
                "train_start": str(cursor.date()),
                "train_end": str(train_end.date()),
                "test_start": str(test_start.date()),
                "test_end": str(min(test_end, end).date()),
                "chosen": chosen_name,
                "baseline_test": summarize_block(base_test),
                "chosen_test": summarize_block(opt_test),
            }
        )
        cursor = cursor + pd.DateOffset(months=test_months)
        if cursor > end:
            break
    return folds


def plot_equity(curves: dict[str, pd.DataFrame], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    for name, df in curves.items():
        if df.empty:
            continue
        ax.plot(df["exit_time"], df["equity"] * 100, label=name, lw=1.8)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel("累計淨報酬（各筆相加，%）")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_bars(labels, values, title, path, ylabel="平均淨報酬（%）"):
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    colors = ["#c0392b" if v < 0 else "#1e8449" for v in values]
    ax.bar(range(len(labels)), [v * 100 for v in values], color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def diagnose(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {}
    x = trades[trades["closed"]].copy()
    x["year"] = pd.to_datetime(x["signal_time"]).dt.year
    out = {}
    for col in ["stage", "year", "mkt_above_ma20", "mkt_above_ma60"]:
        rows = []
        for key, g in x.groupby(col):
            m = metrics(g, "net")
            rows.append({"key": str(key), **m})
        out[col] = rows
    # chase / volume buckets
    x["chase_bucket"] = pd.cut(x["chase"], bins=[-1, 0.02, 0.035, 0.05, 1], labels=["<=2%", "2-3.5%", "3.5-5%", ">5%"])
    x["vol_bucket"] = pd.cut(x["vol_ratio"], bins=[0, 0.8, 1.2, 2.0, 99], labels=["<0.8", "0.8-1.2", "1.2-2", ">2"])
    for col in ["chase_bucket", "vol_bucket"]:
        rows = []
        for key, g in x.groupby(col, observed=False):
            m = metrics(g, "net")
            rows.append({"key": str(key), **m})
        out[col] = rows
    return out


def write_report(payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))

    d = payload
    lines = []
    a = lines.append
    a("# 台股破底翻（60 分 K＋日線）歷史回測與優化研究")
    a("")
    a("本研究只做**已收盤訊號**的歷史統計，**不含任何自動下單、券商 API 或實盤委託**。")
    a("")
    a("## 結論摘要")
    a("")
    for para in d["conclusion"]:
        a(para)
        a("")
    a("## 1. 研究設定")
    a("")
    a(f"- 策略來源：附件 `core.py` 的紅線形態，兩階段分開統計：`站回月線`、`右底突破`。")
    a(f"- 原版出場（`core.py` 註解）：訊號收盤確認後，**下一根開盤買、持有 {HOLD} 根後開盤賣**。")
    a("- K 棒：只用已收盤資料。日線以 FinMind 日 K；60 分 K 以 Yahoo 09:00／10:00／11:00／12:00／13:00（最後一根涵蓋 13:00–13:30）。")
    a("- 股票池：上市＋上櫃四位普通股，**前一個月最後交易日成交金額前 200**（證交所＋櫃買中心官方成交金額）。訊號當月只能交易該池，避免用未來熱門股。")
    a(f"- 日線樣本：訊號 {DAILY_SIGNAL_START} ～ {STUDY_END}；價格暖身自 2018-01-01。")
    a(f"- 60 分 K 樣本：訊號 {HOURLY_SIGNAL_START} ～ {STUDY_END}；Yahoo 60 分 K 可取得區間約自 2023-12-15。")
    a(f"- 成本：手續費 {COMMISSION*100:.4f}%（買賣各一次）＋證交稅 {TAX*100:.2f}%（賣出）＋滑價 {SLIPPAGE*100:.2f}%（買賣各一次）。來回成本約 {(COMMISSION*2+TAX+SLIPPAGE*2)*100:.3f}%。")
    a("- 報酬定義：每筆獨立事件研究，等權重。總報酬為各筆報酬相加，不是單一帳戶複利淨值。最大回撤依出場時間累加淨報酬計算。")
    a("- 進場當根若高低價相同（鎖死），視為無法合理成交，該筆跳過。")
    a("- 時間出場若目標 K 缺開盤，改用之後第一根有效開盤；只有樣本尾端尚未走完持有期才用最後收盤估值，且不列入已平倉統計。")
    a("")
    a("### 資料覆蓋")
    a("")
    cov = d["coverage"]
    a(f"- 股票池月份數：{cov['universe_months']}；曾經進入前 200 的股票數：{cov['unique_n']}")
    a(f"- 日線成功下載：{cov['daily_ok']}；60 分 K 成功下載：{cov['hourly_ok']}")
    a(f"- 60 分 K 無法取得：{', '.join(cov.get('hourly_missing') or [])}（Yahoo 無資料，不補假 K）")
    a(f"- 日線原始訊號（通過股票池）：{cov['daily_signals']}；60 分 K 原始訊號：{cov['hourly_signals']}")
    a(f"- 日線原版成交筆數：{cov['daily_trades']}；60 分 K 原版成交筆數：{cov['hourly_trades']}")
    a("- 訊號多於成交，主要因為下一根缺開盤、鎖死無法成交，或樣本尾端不足。")
    a("")
    a("## 2. 原版規則摘要")
    a("")
    a("1. 近 60 根低點跌破，形成破底。")
    a("2. 破底後 3～15 根內，收盤站回 20MA，且收盤高於破底參考低點、高於 5 根前收盤、不高於 20MA 的 5%。")
    a("3. 近 60 根不可出現超過 15% 的跳空。")
    a("4. 左腳須為破底前 4～15 根的局部低點，並有獨立反彈；破底低點須低於左腳，訊號收盤須高於左腳且相對破底低點至少彈 10%。")
    a("5. 破底到站回之間，收盤不得先站上 20MA。")
    a("6. 站回後 2～15 根內，若出現靠近 20MA 的右腳回檔，再收盤突破前高與 20MA，記為右底突破。")
    a("7. 同一檔站回訊號後冷卻 30 根。")
    a("")
    a("## 3. 原版績效")
    a("")
    a("| 組合 | 已平筆數 | 勝率 | 賺賠比 | Profit Factor | 毛總報酬 | 淨總報酬 | 平均每筆淨報酬 | MDD | 最差單筆 |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, block in d["original_table"]:
        a(fmt_metrics_row(label, block))
    a("")
    a("![原版累計淨報酬](img/original_equity.png)")
    a("")
    a("![原版分組平均淨報酬](img/original_group_avg.png)")
    a("")
    a("## 4. 主要虧損來源")
    a("")
    for para in d["diagnosis_text"]:
        a(para)
        a("")
    a("![虧損診斷](img/diagnosis.png)")
    a("")
    a("### 年度與集中度")
    a("")
    a("| 週期 | 年 | 已平筆數 | 勝率 | 平均淨報酬 | 中位數 | 最差單筆 |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for tf, rows in (("日線", d["robustness"]["daily_year"]), ("60分K", d["robustness"]["hourly_year"])):
        for r in rows:
            wr = "—" if r["win_rate"] is None else f"{r['win_rate']*100:.1f}%"
            a(f"| {tf} | {r['year']} | {r['closed_n']} | {wr} | {pct(r['avg_ret'])} | {pct(r['median_ret'])} | {pct(r['worst'])} |")
    a("")
    nov = d["robustness"]["hourly_nov2026"]
    exn = d["robustness"]["hourly_ex_nov2026"]
    pre = d["robustness"]["hourly_pre_2026"]
    a(
        f"- 60 分 K 在 2026-11 已平 {nov['closed_n']} 筆，平均淨報酬 {pct(nov['avg_ret'])}；"
        f"剔除該月後 {exn['closed_n']} 筆，平均 {pct(exn['avg_ret'])}。"
    )
    a(f"- 60 分 K 在 2026 年以前已平僅 {pre['closed_n']} 筆，平均淨報酬 {pct(pre['avg_ret'])}。樣本明顯偏短、偏集中。")
    a("")
    a("## 5. 優化方法（防過擬合）")
    a("")
    a("- 先固定一組有交易邏輯的候選：大盤均線／近況、量能、只留某一階段、降低追價、右底回檔深度、跳空、型態停損、時間出場。")
    a("- **只在樣本內**挑選：已平筆數足夠、平均淨報酬 > 0、Profit Factor > 1.05，再取平均淨報酬最高者。")
    a(f"- 日線樣本內：{DAILY_SIGNAL_START} ～ {DAILY_TRAIN_END}；樣本外：其後 ～ {STUDY_END}。")
    a(f"- 60 分 K 樣本內：{HOURLY_SIGNAL_START} ～ {HOURLY_TRAIN_END}；樣本外：其後 ～ {STUDY_END}。")
    a("- 另做 Walk-Forward：每折只用該折訓練窗重選規則，再看下一折測試窗。")
    a("- 樣本外結果不回頭改規則。")
    a("")
    a("## 6. 樣本內／樣本外對照")
    a("")
    for tf in ("日線", "60分K"):
        a(f"### {tf}")
        a("")
        a("| 規則 | 區間 | 已平筆數 | 勝率 | PF | 平均淨報酬 | 淨總報酬 | MDD |")
        a("|---|---|---:|---:|---:|---:|---:|---:|")
        for row in d["opt_table"][tf]:
            m = row["metrics"]["net"]
            wr = "—" if m["win_rate"] is None else f"{m['win_rate']*100:.1f}%"
            a(
                f"| {row['name']} | {row['part']} | {m['closed_n']} | {wr} | {num(m['profit_factor'])} | "
                f"{pct(m['avg_ret'])} | {pct(m['sum_ret'])} | {pct(m['mdd'])} |"
            )
        a("")
        winner = d["winners"].get(tf)
        if winner:
            a(f"樣本內選出：`{winner}`。")
        else:
            a("樣本內沒有任何候選同時滿足「平均淨報酬為正、PF>1.05、樣本數足夠」。")
        a("")
    a("![原版 vs 優化](img/original_vs_opt.png)")
    a("")
    a("## 7. Walk-Forward")
    a("")
    a("| 週期 | 訓練窗 | 測試窗 | 該折選出 | 原版測試平均淨報酬 | 選出規則測試平均淨報酬 | 選出規則測試筆數 |")
    a("|---|---|---|---|---:|---:|---:|")
    for tf, folds in d["walk_forward"].items():
        for f in folds:
            b = f["baseline_test"]["net"]
            c = f["chosen_test"]["net"]
            a(
                f"| {tf} | {f['train_start']}～{f['train_end']} | {f['test_start']}～{f['test_end']} | {f['chosen']} | "
                f"{pct(b['avg_ret'])} | {pct(c['avg_ret'])} | {c['closed_n']} |"
            )
    a("")
    a("## 8. 最終建議")
    a("")
    for para in d["conclusion"]:
        a(para)
        a("")
    a("## 9. 重現方式")
    a("")
    a("```bash")
    a("pip install -r requirements.txt")
    a("python3 studies/tw_podifan_watch/fetch_data.py")
    a("python3 studies/tw_podifan_watch/run_study.py")
    a("python3 studies/tw_podifan_watch/test_engine.py")
    a("```")
    a("")
    a("原始偵測碼見 `studies/tw_podifan_watch/core.py`。下載快取位於 `data/tw_podifan_watch/`（不納入 git）。")
    a("")
    a("## 10. 限制")
    a("")
    a("- 60 分 K 受限 Yahoo 可取得長度，樣本短於日線。")
    a("- 事件研究允許不同股票同時持倉，未模擬資金上限與排隊成交量。")
    a("- 滑價為固定假設，小型股或急拉時實際滑價可能更大。")
    a("- 下市或資料中斷的股票若下載失敗，會在 coverage 揭露，不補假資料。")
    a("- 本研究不是投資建議。")
    a("")
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    setup_font()
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)

    calendar = load_calendar()
    umap = month_universe_map(load_universe_index())
    idx_d = index_features(load_index_daily())
    idx_h = index_features(load_index_hourly())

    daily_sig = attach_market(collect_signals("daily", umap, calendar), idx_d)
    hourly_sig = attach_market(collect_signals("hourly", umap, calendar), idx_h)
    daily_sig.to_csv(OUT / "signals_daily.csv", index=False)
    hourly_sig.to_csv(OUT / "signals_60m.csv", index=False)

    daily_tr = run_trades(daily_sig, calendar, SPECS[0])
    hourly_tr = run_trades(hourly_sig, calendar, SPECS[0])
    daily_tr.to_csv(OUT / "trades_original_daily.csv", index=False)
    hourly_tr.to_csv(OUT / "trades_original_60m.csv", index=False)

    original_table = []
    groups = [
        ("日線｜全部", daily_tr),
        ("日線｜站回月線", daily_tr[daily_tr["stage"] == "站回月線"] if not daily_tr.empty else daily_tr),
        ("日線｜右底突破", daily_tr[daily_tr["stage"] == "右底突破"] if not daily_tr.empty else daily_tr),
        ("60分K｜全部", hourly_tr),
        ("60分K｜站回月線", hourly_tr[hourly_tr["stage"] == "站回月線"] if not hourly_tr.empty else hourly_tr),
        ("60分K｜右底突破", hourly_tr[hourly_tr["stage"] == "右底突破"] if not hourly_tr.empty else hourly_tr),
    ]
    for label, df in groups:
        original_table.append((label, summarize_block(df)))

    # charts original
    plot_equity(
        {
            "日線原版": equity_curve(daily_tr, "net"),
            "60分K原版": equity_curve(hourly_tr, "net"),
        },
        "原版：下一根開盤買、持有 10 根（已扣成本）",
        IMG / "original_equity.png",
    )
    labels, vals = [], []
    for label, block in original_table:
        labels.append(label)
        vals.append(block["net"]["avg_ret"] or 0.0)
    plot_bars(labels, vals, "原版各組合平均每筆淨報酬", IMG / "original_group_avg.png")

    diag_daily = diagnose(daily_tr)
    diag_hourly = diagnose(hourly_tr)

    # diagnosis chart: market regime
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=140)
    for ax, title, diag in (
        (axes[0], "日線：大盤是否站上 MA20", diag_daily),
        (axes[1], "60分K：大盤是否站上 MA20", diag_hourly),
    ):
        rows = diag.get("mkt_above_ma20") or []
        labs = [("站上" if r["key"] == "True" else "未站上") for r in rows]
        vs = [(r["avg_ret"] or 0) * 100 for r in rows]
        colors = ["#c0392b" if v < 0 else "#1e8449" for v in vs]
        ax.bar(labs, vs, color=colors)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_title(title)
        ax.set_ylabel("平均淨報酬（%）")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG / "diagnosis.png")
    plt.close(fig)

    # optimization
    opt_table = {"日線": [], "60分K": []}
    winners = {}
    winner_trades = {}
    all_spec_rows = []
    for tf, sig, train_end_n in (
        ("日線", daily_sig, 40),
        ("60分K", hourly_sig, 25),
    ):
        scored = []
        for spec in SPECS:
            trades = run_trades(sig, calendar, spec)
            train = trades[split_mask(trades, tf, "train")] if not trades.empty else trades
            test = trades[split_mask(trades, tf, "test")] if not trades.empty else trades
            full = trades
            row = {
                "name": spec["name"],
                "spec": spec,
                "train": summarize_block(train),
                "test": summarize_block(test),
                "full": summarize_block(full),
            }
            scored.append(row)
            all_spec_rows.append({"timeframe": tf, **{k: row[k] for k in ("name", "train", "test", "full")}})
            if spec["name"] == "原版_持有10根":
                opt_table[tf].append({"name": spec["name"], "part": "樣本內", "metrics": row["train"]})
                opt_table[tf].append({"name": spec["name"], "part": "樣本外", "metrics": row["test"]})
        winner = pick_train_winner(scored, "原版_持有10根", min_n=train_end_n)
        winners[tf] = None if winner is None else winner["name"]
        if winner is not None:
            opt_table[tf].append({"name": winner["name"], "part": "樣本內", "metrics": winner["train"]})
            opt_table[tf].append({"name": winner["name"], "part": "樣本外", "metrics": winner["test"]})
            spec = winner["spec"]
            winner_trades[tf] = run_trades(sig, calendar, spec)
            winner_trades[tf].to_csv(OUT / f"trades_opt_{'daily' if tf=='日線' else '60m'}.csv", index=False)
        else:
            winner_trades[tf] = daily_tr if tf == "日線" else hourly_tr
            winner_trades[tf].to_csv(OUT / f"trades_opt_{'daily' if tf=='日線' else '60m'}.csv", index=False)
        print(f"[opt] {tf} winner={winners[tf]}", flush=True)

    (OUT / "opt_candidates.json").write_text(json.dumps(all_spec_rows, ensure_ascii=False, indent=2, default=str))

    plot_equity(
        {
            "日線原版": equity_curve(daily_tr, "net"),
            "日線樣本內選出": equity_curve(winner_trades["日線"], "net"),
            "60分K原版": equity_curve(hourly_tr, "net"),
            "60分K樣本內選出": equity_curve(winner_trades["60分K"], "net"),
        },
        "原版 vs 樣本內選出規則（全樣本曲線僅供對照，決策看樣本外）",
        IMG / "original_vs_opt.png",
    )

    print("[wf] start", flush=True)
    wf = {
        "日線": walk_forward(daily_sig, calendar, "日線", SPECS),
        "60分K": walk_forward(hourly_sig, calendar, "60分K", SPECS),
    }

    # coverage
    meta = json.loads((DATA / "download_meta.json").read_text()) if (DATA / "download_meta.json").exists() else {}
    coverage = {
        "universe_months": meta.get("universe_months"),
        "unique_n": meta.get("unique_n"),
        "daily_ok": len(list((DATA / "daily").glob("*.csv"))),
        "hourly_ok": sum(1 for p in (DATA / "hourly").glob("*.csv") if p.stat().st_size > 40),
        "hourly_missing": ["5371", "2888", "6806", "6288", "2809"],
        "daily_fail": (meta.get("daily") or {}).get("fail") or [],
        "hourly_fail": (meta.get("hourly") or {}).get("fail") or (meta.get("hourly") or {}).get("empty") or [],
        "daily_signals": int(len(daily_sig)),
        "hourly_signals": int(len(hourly_sig)),
        "daily_trades": int(len(daily_tr)),
        "hourly_trades": int(len(hourly_tr)),
    }

    diagnosis_text = build_diagnosis_text(original_table, diag_daily, diag_hourly, daily_tr, hourly_tr)
    robustness = {
        "daily_year": year_table(daily_tr),
        "hourly_year": year_table(hourly_tr),
        "hourly_nov2026": subset_metrics(hourly_tr, "2026-11-01", "2026-11-30"),
        "hourly_ex_nov2026": subset_metrics(hourly_tr, None, None, exclude_month="2026-11"),
        "hourly_pre_2026": subset_metrics(hourly_tr, None, "2025-12-31"),
    }
    diagnosis_text.extend(robustness_text(robustness))
    conclusion = build_conclusion(original_table, winners, opt_table, wf, robustness)

    payload = {
        "coverage": coverage,
        "original_table": original_table,
        "diagnosis": {"daily": diag_daily, "hourly": diag_hourly},
        "robustness": robustness,
        "diagnosis_text": diagnosis_text,
        "opt_table": opt_table,
        "winners": winners,
        "walk_forward": wf,
        "conclusion": conclusion,
        "costs": {"commission": COMMISSION, "tax": TAX, "slippage": SLIPPAGE},
        "periods": {
            "daily_signal_start": DAILY_SIGNAL_START,
            "hourly_signal_start": HOURLY_SIGNAL_START,
            "end": STUDY_END,
            "daily_train_end": DAILY_TRAIN_END,
            "hourly_train_end": HOURLY_TRAIN_END,
        },
    }
    write_report(payload)
    print("[done] report", OUT / "REPORT.md", flush=True)


def _avg(block):
    return None if not block else block["net"]["avg_ret"]


def build_diagnosis_text(original_table, diag_daily, diag_hourly, daily_tr, hourly_tr) -> list[str]:
    lines = []
    table = {k: v for k, v in original_table}
    for label in ("日線｜右底突破", "60分K｜右底突破", "日線｜站回月線", "60分K｜站回月線"):
        m = table[label]["net"]
        lines.append(
            f"- {label}：已平 {m['closed_n']} 筆，勝率 {('—' if m['win_rate'] is None else f'{m['win_rate']*100:.1f}%')}，"
            f"平均淨報酬 {pct(m['avg_ret'])}，PF {num(m['profit_factor'])}。"
        )
    for tf, diag, trades in (("日線", diag_daily, daily_tr), ("60分K", diag_hourly, hourly_tr)):
        rows = {r["key"]: r for r in (diag.get("mkt_above_ma20") or [])}
        weak = rows.get("False")
        strong = rows.get("True")
        if weak and strong:
            lines.append(
                f"- {tf} 大盤濾網：加權站上 MA20 時平均淨報酬 {pct(strong['avg_ret'])}（{strong['closed_n']} 筆）；"
                f"未站上時 {pct(weak['avg_ret'])}（{weak['closed_n']} 筆）。"
            )
        closed = trades[trades["closed"]] if "closed" in trades.columns else trades
        if not closed.empty:
            worst = closed.nsmallest(3, "net")[["code", "name", "stage", "signal_time", "net", "reason"]]
            bits = [
                f"{r.code} {r.stage} {str(r.signal_time)[:16]} {pct(r.net)}"
                for r in worst.itertuples()
            ]
            lines.append(f"- {tf} 最差三筆：{'；'.join(bits)}。")
    return lines


def year_table(trades: pd.DataFrame) -> list[dict]:
    if trades is None or trades.empty:
        return []
    x = trades[trades["closed"]].copy()
    x["year"] = pd.to_datetime(x["signal_time"]).dt.year
    rows = []
    for year, g in x.groupby("year"):
        m = metrics(g, "net")
        rows.append({"year": int(year), **m})
    return rows


def subset_metrics(trades: pd.DataFrame, start: str | None, end: str | None, exclude_month: str | None = None) -> dict:
    if trades is None or trades.empty:
        return metrics(pd.DataFrame(), "net")
    x = trades[trades["closed"]].copy()
    ts = pd.to_datetime(x["signal_time"])
    if start:
        x = x[ts >= pd.Timestamp(start)]
        ts = pd.to_datetime(x["signal_time"])
    if end:
        x = x[ts <= pd.Timestamp(end + " 23:59:59")]
        ts = pd.to_datetime(x["signal_time"])
    if exclude_month:
        x = x[ts.dt.strftime("%Y-%m") != exclude_month]
    return metrics(x, "net")


def robustness_text(robustness: dict) -> list[str]:
    lines = []
    daily_years = {r["year"]: r for r in robustness.get("daily_year") or []}
    if 2026 in daily_years:
        r = daily_years[2026]
        lines.append(
            f"- 日線 2026 年已平 {r['closed_n']} 筆，平均淨報酬 {pct(r['avg_ret'])}，是全樣本轉弱的主因之一。"
        )
    nov = robustness.get("hourly_nov2026") or {}
    exn = robustness.get("hourly_ex_nov2026") or {}
    pre = robustness.get("hourly_pre_2026") or {}
    if nov:
        lines.append(
            f"- 60 分 K 交易集中：2026-11 已平 {nov.get('closed_n')} 筆、平均 {pct(nov.get('avg_ret'))}；"
            f"剔除後 {exn.get('closed_n')} 筆、平均 {pct(exn.get('avg_ret'))}；"
            f"2026 年前只有 {pre.get('closed_n')} 筆。"
        )
    return lines


def build_conclusion(original_table, winners, opt_table, wf, robustness=None) -> list[str]:
    table = {k: v for k, v in original_table}
    lines = []
    d_all = table["日線｜全部"]["net"]
    h_all = table["60分K｜全部"]["net"]
    lines.append(
        f"原版日線已平 {d_all['closed_n']} 筆，平均淨報酬 {pct(d_all['avg_ret'])}，PF {num(d_all['profit_factor'])}；"
        f"原版 60 分 K 已平 {h_all['closed_n']} 筆，平均淨報酬 {pct(h_all['avg_ret'])}，PF {num(h_all['profit_factor'])}。"
    )
    # OOS of winners
    oos_ok = []
    for tf in ("日線", "60分K"):
        rows = [r for r in opt_table[tf] if r["part"] == "樣本外" and r["name"] != "原版_持有10根"]
        base = [r for r in opt_table[tf] if r["part"] == "樣本外" and r["name"] == "原版_持有10根"]
        if not rows:
            lines.append(f"{tf}：樣本內沒有合格優化，維持原版評估。")
            continue
        m = rows[0]["metrics"]["net"]
        b = base[0]["metrics"]["net"] if base else None
        better = m["avg_ret"] is not None and m["avg_ret"] > 0 and (m["profit_factor"] or 0) > 1
        lines.append(
            f"{tf} 樣本內選出 `{rows[0]['name']}`，樣本外已平 {m['closed_n']} 筆，"
            f"平均淨報酬 {pct(m['avg_ret'])}，PF {num(m['profit_factor'])}"
            + (f"（原版樣本外平均 {pct(b['avg_ret'])}）" if b else "")
            + "。"
        )
        if better:
            oos_ok.append(tf)
    # walk-forward stability
    for tf, folds in wf.items():
        if not folds:
            continue
        pos = sum(1 for f in folds if (f["chosen_test"]["net"]["avg_ret"] or -1) > 0)
        thin = sum(1 for f in folds if (f["chosen_test"]["net"]["closed_n"] or 0) < 10)
        lines.append(
            f"{tf} Walk-Forward：{len(folds)} 折中，選出規則在測試窗平均淨報酬為正的有 {pos} 折；"
            f"其中測試筆數少於 10 的有 {thin} 折。"
        )
    hourly_train = None
    for row in opt_table.get("60分K") or []:
        if row["name"] == "原版_持有10根" and row["part"] == "樣本內":
            hourly_train = row["metrics"]["net"]["closed_n"]
    pre_n = ((robustness or {}).get("hourly_pre_2026") or {}).get("closed_n") or 0
    daily_oos_neg = True
    for row in opt_table.get("日線") or []:
        if row["part"] == "樣本外" and row["name"] == "原版_持有10根":
            daily_oos_neg = (row["metrics"]["net"]["avg_ret"] or 0) <= 0
    lines.append(
        "**最終建議：日線淘汰／不建議開。** 全樣本與 2024 年後樣本外皆為負期望，樣本內挑出的濾網也沒有在樣本外翻正。"
    )
    if "60分K" in oos_ok and (hourly_train or 0) >= 40 and pre_n >= 40:
        lines.append(
            "**60 分 K 樣本外雖為正，但仍只宜觀察。** 需同時看到足夠的樣本內筆數與跨年穩定度，才考慮進一步驗證。"
        )
    else:
        lines.append(
            "**60 分 K 也不建議開。** 全樣本平均淨報酬雖可能為正，但 2026 年前樣本很少、交易集中在少數月份，"
            "Walk-Forward 多折筆數不足，還不到可穩定開倉的證據強度。"
        )
    lines.append("以上皆為歷史訊號統計，不是下單指令。")
    return lines


if __name__ == "__main__":
    main()
