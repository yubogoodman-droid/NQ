#!/usr/bin/env python3
"""台股 5 分 K 站上 MA240：原版回測、樣本內外優化、圖表。純訊號研究，不含下單。"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from datetime import date, datetime, time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import CACHE, load_cached
from engine import (
    ExecRule,
    ExitRule,
    SignalRule,
    concentration,
    metrics,
    prepare_all,
    run_backtest,
    slice_metrics,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "tw-5m-ma240"
CHARTS = OUT / "charts"
RESULTS = OUT / "results"


def cjk_font() -> None:
    for fp in (
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=fp).get_name(), "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return


def parse_day(x) -> date:
    if isinstance(x, date) and not isinstance(x, datetime):
        return x
    return date.fromisoformat(str(x)[:10])


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return str(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if pd.isna(obj):
        return None
    return obj


VARIANTS = [
    {
        "id": "original",
        "label": "原版：站上 MA240 + 多頭排列，收盤進、收盤平",
        "signal": SignalRule(name="original"),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(entry_fill="signal_close"),
    },
    {
        "id": "next_open",
        "label": "原版訊號，改下一根開盤進場",
        "signal": SignalRule(name="original"),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(entry_fill="next_open"),
    },
    {
        "id": "skip_gap",
        "label": "排除開盤跳空站上（gap）",
        "signal": SignalRule(name="skip_gap", skip_gap=True),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "no_late",
        "label": "12:30 後不再新進場",
        "signal": SignalRule(name="no_late", last_entry=time(12, 30)),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "after_0915",
        "label": "09:15 後才允許進場",
        "signal": SignalRule(name="after_0915", first_entry=time(9, 15)),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "ma240_up",
        "label": "MA240 近 6 根斜率向上",
        "signal": SignalRule(name="ma240_up", min_ma240_slope=0.0),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "index_ma",
        "label": "加權指數站上自身 5 分 MA240",
        "signal": SignalRule(name="index_ma", require_index_above_ma=True),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "index_day_up",
        "label": "加權指數當日截至訊號為上漲",
        "signal": SignalRule(name="index_day_up", require_index_day_up=True),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "close_loc",
        "label": "訊號 K 收在振幅上 60% 以上",
        "signal": SignalRule(name="close_loc", min_close_loc=0.60),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "not_extended",
        "label": "站上幅度不超過 1%",
        "signal": SignalRule(name="not_extended", max_ext_pct=1.0),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "volume",
        "label": "訊號量能 ≥ 1.2 倍近 20 根均量",
        "signal": SignalRule(name="volume", min_vol_ratio=1.2),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "spread",
        "label": "MA5 相對 MA20 至少拉開 0.15%",
        "signal": SignalRule(name="spread", min_ma_spread_pct=0.15),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "stop_12",
        "label": "原版 + 1.2% 停損，否則收盤平",
        "signal": SignalRule(name="original"),
        "exit": ExitRule(name="stop_12", hold="eod", stop_pct=0.012),
        "exec": ExecRule(),
    },
    {
        "id": "exit_ma240",
        "label": "原版 + 收盤跌回 MA240 出場",
        "signal": SignalRule(name="original"),
        "exit": ExitRule(name="exit_ma240", hold="eod", exit_below_ma240=True),
        "exec": ExecRule(),
    },
    {
        "id": "hold_next_close",
        "label": "原版訊號，抱到下一交易日收盤",
        "signal": SignalRule(name="original"),
        "exit": ExitRule(name="next_close", hold="next_close"),
        "exec": ExecRule(),
    },
    {
        "id": "logic_combo",
        "label": "組合：排除 gap、12:30 前、MA240 向上、大盤當日紅、收盤位置≥60%",
        "signal": SignalRule(
            name="logic_combo",
            skip_gap=True,
            last_entry=time(12, 30),
            min_ma240_slope=0.0,
            require_index_day_up=True,
            min_close_loc=0.60,
        ),
        "exit": ExitRule(name="eod", hold="eod"),
        "exec": ExecRule(),
    },
    {
        "id": "logic_combo_stop",
        "label": "上述組合 + 1.2% 停損",
        "signal": SignalRule(
            name="logic_combo",
            skip_gap=True,
            last_entry=time(12, 30),
            min_ma240_slope=0.0,
            require_index_day_up=True,
            min_close_loc=0.60,
        ),
        "exit": ExitRule(name="stop_12", hold="eod", stop_pct=0.012),
        "exec": ExecRule(),
    },
]


def run_variant(sessions, universes, data, prepared, index_prepared, variant, date_from=None, date_to=None):
    trades = run_backtest(
        sessions,
        universes,
        data,
        prepared,
        variant["signal"],
        variant["exit"],
        variant["exec"],
        index_prepared=index_prepared,
        date_from=date_from,
        date_to=date_to,
    )
    return trades


def diagnose(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {}
    t = trades.copy()
    t["hour"] = pd.to_datetime(t["time"]).dt.strftime("%H:%M")
    t["hh"] = pd.to_datetime(t["time"]).dt.hour
    by_hour = (
        t.groupby("hh")
        .apply(lambda g: pd.Series(metrics(g, "net_ret_pct")), include_groups=False)
        .reset_index()
        .to_dict("records")
    )
    def bucket(mask, name):
        g = t[mask]
        return {"name": name, **metrics(g, "net_ret_pct"), "gross_avg": None if g.empty else round(float(g.gross_ret_pct.mean()), 4)}

    gap = bucket(t["gap"] == True, "gap")  # noqa: E712
    nongap = bucket(t["gap"] == False, "non_gap")  # noqa: E712
    late = bucket(pd.to_datetime(t["time"]).dt.time > time(12, 30), "after_1230")
    early = bucket(pd.to_datetime(t["time"]).dt.time <= time(12, 30), "until_1230")
    idx_up = bucket(t["index_day_ret"].fillna(-999) >= 0, "index_day_up")
    idx_dn = bucket(t["index_day_ret"].fillna(999) < 0, "index_day_down")
    idx_above = bucket(t["index_close"] > t["index_ma240"], "index_above_ma240")
    idx_below = bucket(t["index_close"] <= t["index_ma240"], "index_below_ma240")
    slope_up = bucket(t["ma240_slope6"].fillna(-1) >= 0, "ma240_slope_up")
    slope_dn = bucket(t["ma240_slope6"].fillna(1) < 0, "ma240_slope_down")
    ext_hi = bucket(t["ext_pct"] > 1.0, "ext_gt_1pct")
    ext_lo = bucket(t["ext_pct"] <= 1.0, "ext_le_1pct")
    weak_close = bucket(t["close_loc"] < 0.6, "close_loc_lt_60")
    strong_close = bucket(t["close_loc"] >= 0.6, "close_loc_ge_60")
    losers = t[t["net_ret_pct"] < 0]
    winners = t[t["net_ret_pct"] > 0]
    return {
        "by_hour": by_hour,
        "gap": gap,
        "non_gap": nongap,
        "after_1230": late,
        "until_1230": early,
        "index_day_up": idx_up,
        "index_day_down": idx_dn,
        "index_above_ma240": idx_above,
        "index_below_ma240": idx_below,
        "ma240_slope_up": slope_up,
        "ma240_slope_down": slope_dn,
        "ext_gt_1pct": ext_hi,
        "ext_le_1pct": ext_lo,
        "close_loc_lt_60": weak_close,
        "close_loc_ge_60": strong_close,
        "loser_mae_avg": None if losers.empty else round(float(losers.mae_pct.mean()), 4),
        "winner_mfe_avg": None if winners.empty else round(float(winners.mfe_pct.mean()), 4),
        "avg_mae": round(float(t.mae_pct.mean()), 4),
        "avg_mfe": round(float(t.mfe_pct.mean()), 4),
        "same_bar_exit": int((t["exit_reason"] == "eod_same_bar").sum()),
    }


def pick_train_winner(rows: list[dict], min_n: int = 25) -> dict:
    eligible = [r for r in rows if r["train"]["net"]["n"] >= min_n and r["id"] != "next_open"]
    if not eligible:
        eligible = [r for r in rows if r["train"]["net"]["n"] > 0]
    def key(r):
        m = r["train"]["net"]
        avg = m["avg_ret"] if m["avg_ret"] is not None else -999
        pf = m["profit_factor"] if m["profit_factor"] is not None else 0
        return (avg, pf, m["n"])
    return max(eligible, key=key)


def equity_curve(trades: pd.DataFrame, col: str) -> pd.Series:
    if trades is None or trades.empty:
        return pd.Series(dtype=float)
    chrono = trades.sort_values(["entry_time", "rank"]).reset_index(drop=True)
    return chrono[col].astype(float).cumsum()


def plot_equity(orig: pd.DataFrame, opt: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    if orig is not None and len(orig):
        ax.plot(range(1, len(orig) + 1), equity_curve(orig, "net_ret_pct"), label="原版淨值（每筆等權相加）", color="#1f77b4")
        ax.plot(range(1, len(orig) + 1), equity_curve(orig, "gross_ret_pct"), label="原版毛報酬", color="#1f77b4", ls="--", alpha=0.6)
    if opt is not None and len(opt):
        ax.plot(range(1, len(opt) + 1), equity_curve(opt, "net_ret_pct"), label="優化版淨值", color="#d62728")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(title)
    ax.set_xlabel("交易序號（時間序）")
    ax.set_ylabel("累計報酬（百分點）")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_daily(orig: pd.DataFrame, opt: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, trades, title, color in (
        (axes[0], orig, "原版每日淨報酬合計", "#1f77b4"),
        (axes[1], opt, "優化版每日淨報酬合計", "#d62728"),
    ):
        if trades is None or trades.empty:
            ax.set_title(title + "（無交易）")
            continue
        daily = trades.groupby("date")["net_ret_pct"].sum()
        colors = ["#2ca02c" if v >= 0 else "#d62728" for v in daily.values]
        ax.bar(range(len(daily)), daily.values, color=colors)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(title)
        ax.set_ylabel("百分點")
        ax.set_xticks(range(len(daily)))
        ax.set_xticklabels([d[5:] for d in daily.index], rotation=60, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_hour(diag: dict, path: Path) -> None:
    rows = diag.get("by_hour") or []
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#2ca02c" if (v or 0) >= 0 else "#d62728" for v in df["avg_ret"]]
    ax.bar(df["hh"].astype(int), df["avg_ret"], color=colors)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("原版：依進場小時的平均淨報酬")
    ax.set_xlabel("小時（台北）")
    ax.set_ylabel("平均淨報酬 %")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_train_test(comp: list[dict], path: Path) -> None:
    labels = [r["id"] for r in comp]
    train = [r["train"]["net"]["avg_ret"] or 0 for r in comp]
    test = [r["test"]["net"]["avg_ret"] or 0 for r in comp]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - 0.18, train, width=0.36, label="樣本內平均淨報酬", color="#1f77b4")
    ax.bar(x + 0.18, test, width=0.36, label="樣本外平均淨報酬", color="#ff7f0e")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("% / 筆")
    ax.set_title("各版本樣本內／樣本外平均淨報酬")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_wf(wf: list[dict], path: Path) -> None:
    if not wf:
        return
    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = [f"{r['test_from'][5:]}~{r['test_to'][5:]}" for r in wf]
    ax.plot(xs, [r["original_test"]["net"]["avg_ret"] or 0 for r in wf], marker="o", label="原版樣本外")
    ax.plot(xs, [r["chosen_test"]["net"]["avg_ret"] or 0 for r in wf], marker="o", label="當折選出的版本樣本外")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("Walk-Forward：各折樣本外平均淨報酬")
    ax.set_ylabel("% / 筆")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def dump_trades(trades: pd.DataFrame, path: Path) -> None:
    if trades is None or trades.empty:
        pd.DataFrame().to_csv(path, index=False)
        return
    cols = [
        "date", "code", "name", "rank", "symbol", "time", "gap", "close", "ma240", "ma5", "ma10", "ma20",
        "entry_time", "entry", "exit_time", "exit", "exit_reason", "gross_ret_pct", "net_ret_pct",
        "net_ret_disc_pct", "mfe_pct", "mae_pct", "ext_pct", "close_loc", "vol_ratio", "ma_spread_pct",
        "ma240_slope6", "index_day_ret", "daytrade", "turnover",
    ]
    out = trades.copy()
    for c in ("time", "entry_time", "exit_time"):
        if c in out.columns:
            out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d %H:%M")
    keep = [c for c in cols if c in out.columns]
    out[keep].to_csv(path, index=False)


def main() -> None:
    cjk_font()
    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    cached = load_cached()
    meta = cached["meta"]
    universes = cached["universes"]
    data = cached["data"]
    sessions = [parse_day(d) for d in meta["sessions"]]
    print(f"loaded sessions={len(sessions)} symbols={len(data)} missing={len(cached['missing'])}", flush=True)

    prepared = prepare_all(data)
    index_prepared = prepared.get("^TWII")

    # 暖身：至少要有 240 根 5 分 K 才算得出 MA240
    ready_days = []
    coverage = {}
    for d in sessions:
        uni = universes[d.isoformat()]["stocks"]
        have = 0
        for s in uni:
            df = prepared.get(s["symbol"])
            if df is None:
                continue
            work = df[df.index.date <= d]
            if len(work) >= 241 and int((work.index.date == d).sum()) >= 10:
                have += 1
        coverage[d.isoformat()] = {"have": have, "universe": len(uni)}
        if have >= max(50, int(0.5 * len(uni))):
            ready_days.append(d)
    if not ready_days:
        raise RuntimeError("no day with sufficient MA240 warmup")
    print(f"signal window {ready_days[0]} .. {ready_days[-1]} n={len(ready_days)}", flush=True)

    split = int(len(ready_days) * 0.6)
    train_days = ready_days[:split]
    test_days = ready_days[split:]
    print(f"train {train_days[0]}..{train_days[-1]} ({len(train_days)}) test {test_days[0]}..{test_days[-1]} ({len(test_days)})", flush=True)

    original = VARIANTS[0]
    orig_all = run_variant(ready_days, universes, data, prepared, index_prepared, original)
    orig_train = orig_all[orig_all["date"].isin([d.isoformat() for d in train_days])] if len(orig_all) else orig_all
    orig_test = orig_all[orig_all["date"].isin([d.isoformat() for d in test_days])] if len(orig_all) else orig_all
    print("original", slice_metrics(orig_all)["net"], flush=True)

    diag_train = diagnose(orig_train)
    diag_all = diagnose(orig_all)

    comparison = []
    trade_store = {"original": orig_all}
    for var in VARIANTS:
        print("variant", var["id"], flush=True)
        trades = orig_all if var["id"] == "original" else run_variant(
            ready_days, universes, data, prepared, index_prepared, var
        )
        trade_store[var["id"]] = trades
        tr = trades[trades["date"].isin([d.isoformat() for d in train_days])] if len(trades) else trades
        te = trades[trades["date"].isin([d.isoformat() for d in test_days])] if len(trades) else trades
        comparison.append(
            {
                "id": var["id"],
                "label": var["label"],
                "all": slice_metrics(trades),
                "train": slice_metrics(tr),
                "test": slice_metrics(te),
            }
        )

    winner = pick_train_winner(comparison)
    print("train winner", winner["id"], winner["train"]["net"], flush=True)

    # Walk-forward：15 日訓練、5 日測試、步長 5
    wf = []
    train_len, test_len, step = 15, 5, 5
    start = 0
    while start + train_len + test_len <= len(ready_days):
        tr_days = ready_days[start : start + train_len]
        te_days = ready_days[start + train_len : start + train_len + test_len]
        fold_rows = []
        fold_trades = {}
        for var in VARIANTS:
            if var["id"] == "next_open":
                continue
            trades = trade_store[var["id"]]
            tr = trades[trades["date"].isin([d.isoformat() for d in tr_days])] if len(trades) else trades
            te = trades[trades["date"].isin([d.isoformat() for d in te_days])] if len(trades) else trades
            fold_rows.append({"id": var["id"], "train": slice_metrics(tr), "test": slice_metrics(te)})
            fold_trades[var["id"]] = te
        chosen = pick_train_winner(fold_rows, min_n=12)
        orig_te = trade_store["original"]
        orig_te = orig_te[orig_te["date"].isin([d.isoformat() for d in te_days])] if len(orig_te) else orig_te
        wf.append(
            {
                "train_from": tr_days[0].isoformat(),
                "train_to": tr_days[-1].isoformat(),
                "test_from": te_days[0].isoformat(),
                "test_to": te_days[-1].isoformat(),
                "chosen_id": chosen["id"],
                "chosen_train": chosen["train"],
                "chosen_test": chosen["test"],
                "original_test": slice_metrics(orig_te),
            }
        )
        start += step

    opt_id = winner["id"]
    opt_all = trade_store[opt_id]
    opt_test = opt_all[opt_all["date"].isin([d.isoformat() for d in test_days])] if len(opt_all) else opt_all

    dump_trades(orig_all, RESULTS / "trades_original.csv")
    dump_trades(opt_all, RESULTS / "trades_optimized.csv")
    dump_trades(orig_train, RESULTS / "trades_original_train.csv")
    dump_trades(orig_test, RESULTS / "trades_original_test.csv")

    plot_equity(orig_all, opt_all, CHARTS / "equity_original_vs_opt.png", "原版 vs 優化版累計淨報酬（全樣本，僅供對照）")
    plot_equity(orig_test, opt_test, CHARTS / "equity_oos.png", "樣本外：原版 vs 樣本內選出的優化版")
    plot_daily(orig_all, opt_all, CHARTS / "daily_pnl.png")
    plot_hour(diag_all, CHARTS / "original_by_hour.png")
    plot_train_test(comparison, CHARTS / "train_test_avg.png")
    plot_wf(wf, CHARTS / "walk_forward.png")

    uni_sizes = [universes[d.isoformat()]["n"] for d in sessions]
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data": {
            "source": meta["source"],
            "first_bar_session": meta["first_session"],
            "last_bar_session": meta["last_session"],
            "n_sessions_with_bars": meta["n_sessions"],
            "yahoo_note": "Yahoo 5m 僅近 60 日；FinMind 分 K 需贊助會員，本次無法使用。",
            "unique_symbols_requested": meta["unique_symbols"],
            "usable_symbols": meta["usable_symbols"],
            "failed_symbols": meta["failed_symbols"],
            "missing_cache": cached["missing"],
            "universe_rule": "前一交易日成交額：上市+上櫃 4 碼普通股，排除 ETF 與金融股；前 500 名或成交額≥1 億",
            "universe_n_min": int(min(uni_sizes)),
            "universe_n_max": int(max(uni_sizes)),
            "universe_n_mean": round(float(np.mean(uni_sizes)), 2),
            "financials_excluded_count": meta["financials_excluded"],
            "fetch_stats": meta.get("stats"),
        },
        "window": {
            "signal_from": ready_days[0].isoformat(),
            "signal_to": ready_days[-1].isoformat(),
            "n_signal_days": len(ready_days),
            "train_from": train_days[0].isoformat(),
            "train_to": train_days[-1].isoformat(),
            "n_train_days": len(train_days),
            "test_from": test_days[0].isoformat(),
            "test_to": test_days[-1].isoformat(),
            "n_test_days": len(test_days),
            "coverage": coverage,
        },
        "costs": {
            "commission_each_side": 0.001425,
            "commission_discount_sensitivity": 0.6,
            "tax_daytrade": 0.0015,
            "tax_overnight": 0.003,
            "slippage": "進出各 1 檔，依股價升降單位",
        },
        "original": {
            "all": slice_metrics(orig_all),
            "train": slice_metrics(orig_train),
            "test": slice_metrics(orig_test),
            "diagnosis_train": diag_train,
            "diagnosis_all": diag_all,
        },
        "variants": comparison,
        "selected_on_train": winner,
        "walk_forward": wf,
        "optimized_id": opt_id,
        "optimized": {
            "all": slice_metrics(opt_all),
            "train": slice_metrics(opt_all[opt_all["date"].isin([d.isoformat() for d in train_days])] if len(opt_all) else opt_all),
            "test": slice_metrics(opt_test),
        },
        "rules_original": {
            "signal": "已收盤 5 分 K：close>MA240 且前一根 close<=當根 MA240，且 MA5>MA10>MA20；每日每檔只取第一筆",
            "session": "09:00-13:30 Asia/Taipei，排除試搓；Yahoo 起始時間標籤",
            "entry": "訊號 K 收盤",
            "exit": "當日最後一根有效 5 分 K 收盤；無停損停利",
            "closed_bar": True,
            "no_orders": True,
        },
    }
    (RESULTS / "summary.json").write_text(json.dumps(jsonable(summary), ensure_ascii=False, indent=2))
    print("wrote", RESULTS / "summary.json", flush=True)


if __name__ == "__main__":
    main()
