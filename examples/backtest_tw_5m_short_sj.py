#!/usr/bin/env python3
"""台股 5 分 K 放空 tw-5m-short-sj：歷史回測、成本、樣本內外優化。

純訊號研究，不下單。

用法:
  python3 examples/backtest_tw_5m_short_sj.py --download
  python3 examples/backtest_tw_5m_short_sj.py --run
  python3 examples/backtest_tw_5m_short_sj.py --download --run
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tw_5m_short_sj_lib import (  # noqa: E402
    CACHE,
    COMMISSION_DISCOUNT,
    COMMISSION_RATE,
    DATA,
    DAYTRADE_TAX,
    DOC,
    LIMIT_LOCK_EXTRA_SLIPPAGE,
    REPO,
    SLIPPAGE_EACH_SIDE,
    STOP_EXTRA_SLIPPAGE,
    TPE,
    FadeTrade,
    assign_split,
    detect_signals,
    equal_weight_daily,
    fetch_top_turnover,
    last_tw_session_yyyymmdd,
    load_or_fetch_5m,
    resolve_twse_date,
    simulate_trade,
    summarize,
    trade_to_row,
)

UNIVERSE_LIMIT = 80
UNIVERSE_DATE = "20260921"  # 樣本開始前最後交易日，避免用期末成交額偷看
INDEX_SYMBOL = "^TWII"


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


def download_all(*, refresh: bool = False) -> dict[str, Any]:
    CACHE.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    uni_date = resolve_twse_date(UNIVERSE_DATE)
    uni_path = DATA / f"universe_{uni_date}.json"
    if uni_path.exists() and not refresh:
        universe = json.loads(uni_path.read_text(encoding="utf-8"))
    else:
        universe = fetch_top_turnover(uni_date, UNIVERSE_LIMIT)
        uni_path.write_text(json.dumps(universe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"universe {uni_date} n={len(universe)}")

    meta_rows = []
    frames: dict[str, pd.DataFrame] = {}
    symbols = [r["symbol"] for r in universe] + [INDEX_SYMBOL]
    for i, sym in enumerate(symbols, 1):
        try:
            df = load_or_fetch_5m(sym, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i:3d}/{len(symbols)}] {sym} ERROR {exc}")
            meta_rows.append({"symbol": sym, "bars": 0, "error": str(exc)[:120]})
            continue
        frames[sym] = df
        first = df.index[0].isoformat() if len(df) else ""
        last = df.index[-1].isoformat() if len(df) else ""
        days = int(df.index.normalize().nunique()) if len(df) else 0
        print(f"[{i:3d}/{len(symbols)}] {sym} bars={len(df)} days={days} {first} → {last}")
        meta_rows.append(
            {
                "symbol": sym,
                "bars": int(len(df)),
                "days": days,
                "first": first,
                "last": last,
                "error": "" if len(df) else "empty",
            }
        )
    meta = {
        "downloaded_at": datetime.now(TPE).isoformat(),
        "universe_date": uni_date,
        "universe_limit": UNIVERSE_LIMIT,
        "source": "Yahoo Finance chart API interval=5m range=60d includePrePost=false",
        "session_filter": "weekday 09:00-13:25 bar start; drop 13:30 stamp and pre-open",
        "symbols": meta_rows,
    }
    (DATA / "download_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"universe": universe, "frames": frames, "meta": meta}


def load_cached() -> dict[str, Any]:
    metas = sorted(DATA.glob("universe_*.json"))
    if not metas:
        raise SystemExit("no universe cache; run --download first")
    universe = json.loads(metas[-1].read_text(encoding="utf-8"))
    frames: dict[str, pd.DataFrame] = {}
    for row in universe:
        df = load_or_fetch_5m(row["symbol"], refresh=False)
        frames[row["symbol"]] = df
    frames[INDEX_SYMBOL] = load_or_fetch_5m(INDEX_SYMBOL, refresh=False)
    meta = {}
    mp = DATA / "download_meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    return {"universe": universe, "frames": frames, "meta": meta}


def scan_universe(
    universe: list[dict],
    frames: dict[str, pd.DataFrame],
    market: pd.DataFrame,
    *,
    realistic: bool,
    target_r: float = 2.0,
    stop_cap: float | None = None,
    signal_filter: Callable[[FadeTrade, dict], bool] | None = None,
) -> list[FadeTrade]:
    trades: list[FadeTrade] = []
    for row in universe:
        df = frames.get(row["symbol"])
        if df is None or df.empty:
            continue
        sigs = detect_signals(df)
        for sig in sigs:
            t = simulate_trade(
                df,
                sig,
                code=row["code"],
                name=row.get("name") or "",
                symbol=row["symbol"],
                target_r=target_r,
                stop_cap=stop_cap,
                realistic=realistic,
                market=market,
            )
            if t is None:
                continue
            if signal_filter is not None and not signal_filter(t, row):
                continue
            trades.append(t)
    trades.sort(key=lambda t: (t.entry_time, t.code))
    return trades


def trades_frame(trades: list[FadeTrade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([trade_to_row(t) for t in trades])


# ---------------------------------------------------------------------------
# Filters（優化候選；全部只用訊號當下已知資訊）
# ---------------------------------------------------------------------------


def f_skip_open(minutes: int) -> Callable[[FadeTrade, dict], bool]:
    def _f(t: FadeTrade, _row: dict) -> bool:
        m = t.hour * 60 + t.minute
        return m >= 9 * 60 + minutes

    return _f


def f_no_late(hh: int, mm: int = 0) -> Callable[[FadeTrade, dict], bool]:
    def _f(t: FadeTrade, _row: dict) -> bool:
        return (t.hour, t.minute) < (hh, mm)

    return _f


def f_market_not_strong(th: float) -> Callable[[FadeTrade, dict], bool]:
    def _f(t: FadeTrade, _row: dict) -> bool:
        return t.market_ret <= th

    return _f


def f_stock_not_up(th: float) -> Callable[[FadeTrade, dict], bool]:
    def _f(t: FadeTrade, _row: dict) -> bool:
        return t.signal.day_ret <= th

    return _f


def f_vol(th: float) -> Callable[[FadeTrade, dict], bool]:
    def _f(t: FadeTrade, _row: dict) -> bool:
        return t.signal.volume_ratio >= th

    return _f


def f_weak_close(th: float) -> Callable[[FadeTrade, dict], bool]:
    def _f(t: FadeTrade, _row: dict) -> bool:
        return t.signal.bar_close_loc <= th

    return _f


def f_ma_falling(t: FadeTrade, _row: dict) -> bool:
    return bool(t.signal.ma_falling)


def f_and(*fns: Callable[[FadeTrade, dict], bool]) -> Callable[[FadeTrade, dict], bool]:
    def _f(t: FadeTrade, row: dict) -> bool:
        return all(fn(t, row) for fn in fns)

    return _f


CANDIDATES: list[dict[str, Any]] = [
    {"id": "skip_0915", "name": "避開 09:00–09:10 開盤兩根", "filter": f_skip_open(15), "target_r": 2.0, "stop_cap": None},
    {"id": "skip_0930", "name": "避開 09:00–09:25 開盤半小時", "filter": f_skip_open(30), "target_r": 2.0, "stop_cap": None},
    {"id": "no_after_1200", "name": "12:00 後不再新空", "filter": f_no_late(12, 0), "target_r": 2.0, "stop_cap": None},
    {"id": "mkt_le_0", "name": "加權相對開盤未上漲才空", "filter": f_market_not_strong(0.0), "target_r": 2.0, "stop_cap": None},
    {"id": "mkt_le_03", "name": "加權相對開盤漲幅 ≤ 0.3% 才空", "filter": f_market_not_strong(0.003), "target_r": 2.0, "stop_cap": None},
    {"id": "stk_le_0", "name": "個股相對開盤未上漲才空", "filter": f_stock_not_up(0.0), "target_r": 2.0, "stop_cap": None},
    {"id": "stk_le_05", "name": "個股相對開盤漲幅 ≤ 0.5% 才空", "filter": f_stock_not_up(0.005), "target_r": 2.0, "stop_cap": None},
    {"id": "vol_12", "name": "破線量 ≥ 1.2 倍近 20 根均量", "filter": f_vol(1.2), "target_r": 2.0, "stop_cap": None},
    {"id": "weak_close", "name": "破線 K 收在振幅下 40%", "filter": f_weak_close(0.40), "target_r": 2.0, "stop_cap": None},
    {"id": "ma60_falling", "name": "MA60 本身下彎", "filter": f_ma_falling, "target_r": 2.0, "stop_cap": None},
    {"id": "stop_cap_2pct", "name": "停損距離上限 2%", "filter": None, "target_r": 2.0, "stop_cap": 0.02},
    {"id": "target_15r", "name": "停利改 1.5R", "filter": None, "target_r": 1.5, "stop_cap": None},
    {"id": "skip_0920_1000", "name": "避開 09:20–10:00 容易停損時段", "filter": lambda t, _r: not (9 * 60 + 20 <= t.hour * 60 + t.minute <= 10 * 60), "target_r": 2.0, "stop_cap": None},
]


def slice_trades(trades: list[FadeTrade], split: str | None = None, start: str | None = None, end: str | None = None) -> list[FadeTrade]:
    out = []
    for t in trades:
        day = t.entry_time[:10]
        if split and t.split != split:
            continue
        if start and day < start:
            continue
        if end and day > end:
            continue
        out.append(t)
    return out


def mark_splits(trades: list[FadeTrade], train_end: str, test_start: str) -> None:
    for t in trades:
        t.split = assign_split(t.entry_time, train_end, test_start)


def diagnose(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {}
    out: dict[str, Any] = {}
    tmp = df.copy()
    tmp["tod"] = tmp["hour"].astype(int).map(lambda h: f"{h:02d}") + ":" + tmp["minute"].astype(int).map(lambda m: f"{m:02d}")
    tmp["bucket"] = pd.cut(
        tmp["hour"] * 60 + tmp["minute"],
        bins=[8 * 60 + 59, 9 * 60 + 15, 10 * 60, 11 * 60, 12 * 60, 13 * 60 + 30],
        labels=["09:00-09:15", "09:20-10:00", "10:05-11:00", "11:05-12:00", "12:05-13:25"],
    )
    by_bucket = []
    for lab, g in tmp.groupby("bucket", observed=False):
        by_bucket.append(
            {
                "bucket": str(lab),
                "n": int(len(g)),
                "win_rate": float((g["net_pct"] > 0).mean() * 100) if len(g) else 0.0,
                "avg_net": float(g["net_pct"].mean()) if len(g) else 0.0,
                "total_net": float(g["net_pct"].sum()) if len(g) else 0.0,
                "stop_rate": float((g["exit_reason"] == "stop").mean() * 100) if len(g) else 0.0,
            }
        )
    out["by_time"] = by_bucket

    by_reason = []
    for lab, g in tmp.groupby("exit_reason"):
        by_reason.append(
            {
                "reason": str(lab),
                "n": int(len(g)),
                "avg_net": float(g["net_pct"].mean()),
                "total_net": float(g["net_pct"].sum()),
            }
        )
    out["by_reason"] = by_reason

    tmp["mkt_bin"] = pd.cut(
        tmp["market_ret"],
        bins=[-1, -0.003, 0.0, 0.003, 0.008, 1],
        labels=["加權≤-0.3%", "-0.3%~0", "0~0.3%", "0.3%~0.8%", ">0.8%"],
    )
    by_mkt = []
    for lab, g in tmp.groupby("mkt_bin", observed=False):
        by_mkt.append(
            {
                "bucket": str(lab),
                "n": int(len(g)),
                "avg_net": float(g["net_pct"].mean()) if len(g) else 0.0,
                "total_net": float(g["net_pct"].sum()) if len(g) else 0.0,
                "win_rate": float((g["net_pct"] > 0).mean() * 100) if len(g) else 0.0,
            }
        )
    out["by_market"] = by_mkt

    tmp["day_bin"] = pd.cut(
        tmp["day_ret"],
        bins=[-1, -0.02, -0.005, 0.0, 0.01, 1],
        labels=["個股≤-2%", "-2%~-0.5%", "-0.5%~0", "0~1%", ">1%"],
    )
    by_dayret = []
    for lab, g in tmp.groupby("day_bin", observed=False):
        by_dayret.append(
            {
                "bucket": str(lab),
                "n": int(len(g)),
                "avg_net": float(g["net_pct"].mean()) if len(g) else 0.0,
                "total_net": float(g["net_pct"].sum()) if len(g) else 0.0,
                "win_rate": float((g["net_pct"] > 0).mean() * 100) if len(g) else 0.0,
            }
        )
    out["by_stock_day"] = by_dayret

    worst_days = (
        tmp.groupby(tmp["entry_time"].str[:10])["net_pct"].agg(["count", "sum", "mean"]).sort_values("sum").head(8)
    )
    out["worst_days"] = [
        {"day": idx, "n": int(r["count"]), "total_net": float(r["sum"]), "avg_net": float(r["mean"])}
        for idx, r in worst_days.iterrows()
    ]
    worst_tr = tmp.nsmallest(8, "net_pct")
    out["worst_trades"] = worst_tr[
        ["code", "name", "entry_time", "exit_reason", "gross_pct", "net_pct", "fill_note", "market_ret", "day_ret"]
    ].to_dict(orient="records")
    return out


def pick_train_end(days: list[str]) -> tuple[str, str]:
    days = sorted(set(days))
    if len(days) < 10:
        mid = days[len(days) // 2]
        return mid, mid
    cut = max(1, int(round(len(days) * 0.60)))
    train_end = days[cut - 1]
    test_start = days[cut]
    return train_end, test_start


def walk_forward_windows(days: list[str], train_n: int = 20, test_n: int = 10) -> list[dict[str, str]]:
    days = sorted(set(days))
    out = []
    i = 0
    fold = 1
    while i + train_n + test_n <= len(days):
        tr = days[i : i + train_n]
        te = days[i + train_n : i + train_n + test_n]
        out.append(
            {
                "fold": fold,
                "train_start": tr[0],
                "train_end": tr[-1],
                "test_start": te[0],
                "test_end": te[-1],
            }
        )
        i += test_n
        fold += 1
    return out


def score_candidate(stats: dict[str, Any], baseline: dict[str, Any]) -> float:
    """樣本內排序：淨期望為主，樣本太少扣分。"""
    n = stats["count"]
    if n < 12:
        return -999.0
    # 要求比原版平均淨報酬更好，否則給低分
    edge = stats["avg"] - baseline["avg"]
    return float(stats["avg"] * 100 + 0.15 * edge * 100 + 0.02 * min(stats["profit_factor"], 3) - 0.01 * abs(stats["mdd"] * 100))


def plot_all(
    orig_net: pd.DataFrame,
    opt_net: pd.DataFrame,
    orig_gross: pd.DataFrame,
    diag: dict[str, Any],
    out_dir: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _use_cjk_font()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    def equity(df: pd.DataFrame, col: str) -> tuple[list, list]:
        if df.empty:
            return [], []
        xs = list(range(1, len(df) + 1))
        ys = list(np.cumsum(df[col].astype(float)))
        return xs, ys

    fig, ax = plt.subplots(figsize=(10.2, 4.8), facecolor="#0c1014")
    ax.set_facecolor("#10141a")
    for df, col, lab, c in (
        (orig_gross, "gross_pct", "原版毛報酬累加", "#94a3b8"),
        (orig_net, "net_pct", "原版淨報酬累加", "#f97316"),
        (opt_net, "net_pct", "優化版淨報酬累加", "#22c55e"),
    ):
        xs, ys = equity(df, col)
        if xs:
            ax.plot(xs, [y * 100 for y in ys], label=lab, color=c, lw=1.8)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_title("原版 vs 優化版：逐筆累加報酬（%）", color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    ax.legend(frameon=False, labelcolor="#c8d5cc")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    p = out_dir / "equity_compare.png"
    fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths.append(p.name)

    fig, ax = plt.subplots(figsize=(10.2, 4.4), facecolor="#0c1014")
    ax.set_facecolor("#10141a")
    for df, lab, c in (
        (orig_net, "原版淨值回撤", "#f97316"),
        (opt_net, "優化版淨值回撤", "#22c55e"),
    ):
        if df.empty:
            continue
        eq = np.cumsum(df["net_pct"].astype(float).to_numpy())
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak) * 100
        ax.plot(range(1, len(dd) + 1), dd, label=lab, color=c, lw=1.6)
    ax.set_title("淨報酬最大回撤路徑（百分點）", color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    ax.legend(frameon=False, labelcolor="#c8d5cc")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    p = out_dir / "drawdown_compare.png"
    fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    paths.append(p.name)

    if diag.get("by_time"):
        fig, ax = plt.subplots(figsize=(9.2, 4.4), facecolor="#0c1014")
        ax.set_facecolor("#10141a")
        labs = [r["bucket"] for r in diag["by_time"]]
        vals = [r["avg_net"] * 100 for r in diag["by_time"]]
        colors = ["#ef4444" if v < 0 else "#22c55e" for v in vals]
        ax.bar(labs, vals, color=colors)
        ax.axhline(0, color="#334155", lw=0.8)
        ax.set_title("原版：各時段平均每筆淨報酬（%）", color="#e8f0ea")
        ax.tick_params(colors="#8aa193")
        for sp in ax.spines.values():
            sp.set_color("#2a3a33")
        fig.tight_layout()
        p = out_dir / "pnl_by_time.png"
        fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(p.name)

    if diag.get("by_market"):
        fig, ax = plt.subplots(figsize=(9.2, 4.4), facecolor="#0c1014")
        ax.set_facecolor("#10141a")
        labs = [r["bucket"] for r in diag["by_market"]]
        vals = [r["avg_net"] * 100 for r in diag["by_market"]]
        colors = ["#ef4444" if v < 0 else "#22c55e" for v in vals]
        ax.bar(labs, vals, color=colors)
        ax.axhline(0, color="#334155", lw=0.8)
        ax.set_title("原版：加權相對開盤漲跌 vs 平均淨報酬（%）", color="#e8f0ea")
        ax.tick_params(colors="#8aa193")
        for sp in ax.spines.values():
            sp.set_color("#2a3a33")
        fig.tight_layout()
        p = out_dir / "pnl_by_market.png"
        fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(p.name)

    if not orig_net.empty:
        day_ew = orig_net.groupby(orig_net["entry_time"].str[:10])["net_pct"].mean() * 100
        fig, ax = plt.subplots(figsize=(10.2, 4.6), facecolor="#0c1014")
        ax.set_facecolor("#10141a")
        ax.plot(range(1, len(day_ew) + 1), day_ew.cumsum(), color="#38bdf8", lw=1.8, label="原版每日等權累加")
        if not opt_net.empty:
            day_opt = opt_net.groupby(opt_net["entry_time"].str[:10])["net_pct"].mean() * 100
            ax.plot(range(1, len(day_opt) + 1), day_opt.cumsum(), color="#22c55e", lw=1.6, label="優化版每日等權累加")
        ax.axhline(0, color="#334155", lw=0.8)
        ax.set_title("每日等權淨報酬累加（%）", color="#e8f0ea")
        ax.tick_params(colors="#8aa193")
        ax.legend(frameon=False, labelcolor="#c8d5cc")
        for sp in ax.spines.values():
            sp.set_color("#2a3a33")
        fig.tight_layout()
        p = out_dir / "equity_equal_weight.png"
        fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(p.name)

        day = orig_net.groupby(orig_net["entry_time"].str[:10])["net_pct"].sum() * 100
        fig, ax = plt.subplots(figsize=(10.4, 4.4), facecolor="#0c1014")
        ax.set_facecolor("#10141a")
        colors = ["#ef4444" if v < 0 else "#22c55e" for v in day.values]
        ax.bar(range(len(day)), day.values, color=colors)
        ax.set_xticks(range(0, len(day), max(1, len(day) // 8)))
        ax.set_xticklabels([day.index[i][5:] for i in range(0, len(day), max(1, len(day) // 8))], rotation=0)
        ax.axhline(0, color="#334155", lw=0.8)
        ax.set_title("原版：每日淨報酬合計（%）", color="#e8f0ea")
        ax.tick_params(colors="#8aa193")
        for sp in ax.spines.values():
            sp.set_color("#2a3a33")
        fig.tight_layout()
        p = out_dir / "daily_pnl.png"
        fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(p.name)

    return paths


def fmt_stats_row(name: str, s: dict[str, Any]) -> str:
    return (
        f"| {name} | {s['count']} | {s['win_rate']:.1f}% | {s['payoff']:.2f} | {s['profit_factor']:.2f} | "
        f"{s['gross_total']*100:+.2f}% | {s['total']*100:+.2f}% | {s['avg']*100:+.3f}% | "
        f"{s['mdd']*100:.2f}% | {s['worst']*100:.2f}% |"
    )


def run() -> dict[str, Any]:
    packed = load_cached()
    universe = packed["universe"]
    frames = packed["frames"]
    market = packed["frames"].get(INDEX_SYMBOL, pd.DataFrame())
    meta = packed.get("meta") or {}

    ok_syms = [r for r in universe if r["symbol"] in frames and not frames[r["symbol"]].empty]
    bars_total = int(sum(len(frames[r["symbol"]]) for r in ok_syms))
    firsts = [frames[r["symbol"]].index[0] for r in ok_syms]
    lasts = [frames[r["symbol"]].index[-1] for r in ok_syms]
    data_first = min(firsts).isoformat() if firsts else ""
    data_last = max(lasts).isoformat() if lasts else ""
    session_days = sorted({d.date().isoformat() for r in ok_syms for d in frames[r["symbol"]].index.normalize().unique()})

    orig_gross = scan_universe(universe, frames, market, realistic=False)
    orig_net = scan_universe(universe, frames, market, realistic=True)
    days = [t.entry_time[:10] for t in orig_net]
    train_end, test_start = pick_train_end(days if days else session_days)
    mark_splits(orig_gross, train_end, test_start)
    mark_splits(orig_net, train_end, test_start)

    orig_net_df = trades_frame(orig_net)
    orig_gross_df = trades_frame(orig_gross)
    diag_all = diagnose(orig_net_df)
    diag_train = diagnose(trades_frame(slice_trades(orig_net, "train")))

    base_train = summarize(slice_trades(orig_net, "train"))
    cand_rows = []
    cand_trades: dict[str, list[FadeTrade]] = {}
    for cand in CANDIDATES:
        ts = scan_universe(
            universe,
            frames,
            market,
            realistic=True,
            target_r=cand["target_r"],
            stop_cap=cand["stop_cap"],
            signal_filter=cand["filter"],
        )
        mark_splits(ts, train_end, test_start)
        cand_trades[cand["id"]] = ts
        st_tr = summarize(slice_trades(ts, "train"))
        st_te = summarize(slice_trades(ts, "test"))
        cand_rows.append(
            {
                "id": cand["id"],
                "name": cand["name"],
                "train": st_tr,
                "test": st_te,
                "score": score_candidate(st_tr, base_train),
            }
        )
    cand_rows.sort(key=lambda r: r["score"], reverse=True)

    # 只從樣本內挑：平均淨報酬優於原版、PF 不惡化太多、筆數足夠
    eligible = [
        r
        for r in cand_rows
        if r["train"]["count"] >= 12
        and r["train"]["avg"] > base_train["avg"]
        and r["train"]["avg"] > 0
    ]
    chosen_ids: list[str] = []
    if eligible:
        chosen_ids.append(eligible[0]["id"])
        # 第二條件：與第一名不同類型，且樣本內平均仍為正
        for r in eligible[1:]:
            if r["id"] == chosen_ids[0]:
                continue
            chosen_ids.append(r["id"])
            break

    # 組合：若兩條件同時成立
    combo_filter = None
    combo_target = 2.0
    combo_stop = None
    combo_name = "原版（無優化通過樣本內門檻）"
    if chosen_ids:
        parts = []
        names = []
        for cid in chosen_ids:
            spec = next(c for c in CANDIDATES if c["id"] == cid)
            names.append(spec["name"])
            if spec["filter"] is not None:
                parts.append(spec["filter"])
            combo_target = spec["target_r"] if spec["target_r"] != 2.0 else combo_target
            combo_stop = spec["stop_cap"] if spec["stop_cap"] is not None else combo_stop
        combo_filter = f_and(*parts) if parts else None
        combo_name = " + ".join(names)

        # 若組合在樣本內比單條件更好才採用組合，否則退回單條件
        combo_ts = scan_universe(
            universe,
            frames,
            market,
            realistic=True,
            target_r=combo_target,
            stop_cap=combo_stop,
            signal_filter=combo_filter,
        )
        mark_splits(combo_ts, train_end, test_start)
        combo_train = summarize(slice_trades(combo_ts, "train"))
        best_single = summarize(slice_trades(cand_trades[chosen_ids[0]], "train"))
        if len(chosen_ids) == 1 or combo_train["avg"] < best_single["avg"] or combo_train["count"] < 12:
            spec = next(c for c in CANDIDATES if c["id"] == chosen_ids[0])
            combo_filter = spec["filter"]
            combo_target = spec["target_r"]
            combo_stop = spec["stop_cap"]
            combo_name = spec["name"]
            chosen_ids = [chosen_ids[0]]
            combo_ts = cand_trades[chosen_ids[0]]
        else:
            chosen_ids = chosen_ids
    else:
        combo_ts = orig_net

    mark_splits(combo_ts, train_end, test_start)
    opt_df = trades_frame(combo_ts)

    # Walk-forward：每折只用該折訓練期，從同一候選清單挑樣本內最佳，再看下一窗
    wf_days = sorted({t.entry_time[:10] for t in orig_net})
    windows = walk_forward_windows(wf_days, train_n=12, test_n=6)
    wf_rows = []
    wf_test_trades: list[FadeTrade] = []
    for w in windows:
        base_tr = summarize(slice_trades(orig_net, start=w["train_start"], end=w["train_end"]))
        best = None
        best_score = -1e9
        best_id = "original"
        best_name = "維持原版"
        for cand in CANDIDATES:
            ts = cand_trades[cand["id"]]
            st = summarize(slice_trades(ts, start=w["train_start"], end=w["train_end"]))
            sc = score_candidate(st, base_tr)
            if st["count"] >= 8 and st["avg"] > 0 and sc > best_score:
                best_score = sc
                best = cand
                best_id = cand["id"]
                best_name = cand["name"]
        if best is None:
            te = slice_trades(orig_net, start=w["test_start"], end=w["test_end"])
            chosen = "original"
            chosen_name = "維持原版（訓練期無正期望候選）"
        else:
            te = slice_trades(cand_trades[best_id], start=w["test_start"], end=w["test_end"])
            chosen = best_id
            chosen_name = best_name
        wf_test_trades.extend(te)
        wf_rows.append(
            {
                **w,
                "chosen": chosen,
                "chosen_name": chosen_name,
                "train_base_avg": base_tr["avg"],
                "test": summarize(te),
                "test_original": summarize(slice_trades(orig_net, start=w["test_start"], end=w["test_end"])),
            }
        )

    # 成本敏感度：原版毛、淨、僅費用無滑價
    orig_fee_only = []
    orig_fee_6 = []
    for t in orig_gross:
        fee = COMMISSION_RATE * COMMISSION_DISCOUNT
        net = t.gross_pct - (2 * fee + DAYTRADE_TAX)
        nt = FadeTrade(**{**t.__dict__})
        nt.net_pct = net
        nt.cost_pct = t.gross_pct - net
        orig_fee_only.append(nt)
    # 6 折手續費：在已含滑價／漲停處理的淨報酬上，退回 4 成手續費
    save_6 = 2 * COMMISSION_RATE * 0.4
    for t in orig_net:
        nt = FadeTrade(**{**t.__dict__})
        nt.net_pct = t.net_pct + save_6
        nt.cost_pct = t.cost_pct - save_6
        orig_fee_6.append(nt)

    best_day = None
    if orig_net:
        day_sum = {}
        for t in orig_net:
            day_sum[t.entry_time[:10]] = day_sum.get(t.entry_time[:10], 0.0) + t.net_pct
        best_day = max(day_sum, key=day_sum.get)
    ex_best = [t for t in orig_net if best_day is None or t.entry_time[:10] != best_day]

    mkt_first = float(market["Open"].iloc[0]) if not market.empty else 0.0
    mkt_last = float(market["Close"].iloc[-1]) if not market.empty else 0.0
    mkt_ret = (mkt_last / mkt_first - 1.0) if mkt_first else 0.0

    summary = {
        "generated_at": datetime.now(TPE).isoformat(),
        "data": {
            "source": "Yahoo Finance chart API 5m / 60d",
            "first": data_first,
            "last": data_last,
            "session_days": len(session_days),
            "session_day_list": session_days,
            "universe_date": (meta.get("universe_date") or UNIVERSE_DATE),
            "universe_n": len(universe),
            "universe_ok": len(ok_syms),
            "bars_total": bars_total,
            "index_bars": int(len(market)),
            "taiex_first_open": mkt_first,
            "taiex_last_close": mkt_last,
            "taiex_period_ret": mkt_ret,
            "note": "Yahoo 5 分 K 僅近 60 日；FinMind 分 K 需贊助會員，本次無法取得更長歷史。多數個股 13:25 棒缺值，當沖出場多半用 13:20 收盤。",
        },
        "costs": {
            "commission_rate": COMMISSION_RATE,
            "commission_discount": COMMISSION_DISCOUNT,
            "daytrade_tax": DAYTRADE_TAX,
            "slippage_each_side": SLIPPAGE_EACH_SIDE,
            "stop_extra_slippage": STOP_EXTRA_SLIPPAGE,
            "limit_lock_extra_slippage": LIMIT_LOCK_EXTRA_SLIPPAGE,
            "round_trip_fee_tax_approx": 2 * COMMISSION_RATE * COMMISSION_DISCOUNT + DAYTRADE_TAX,
        },
        "split": {"train_end": train_end, "test_start": test_start, "rule": "訊號交易日 60% / 40%"},
        "original_gross": summarize(orig_gross_df, col="gross_pct") if not orig_gross_df.empty else summarize([]),
        "original_net": summarize(orig_net_df, col="net_pct") if not orig_net_df.empty else summarize([]),
        "original_fee_only": summarize(orig_fee_only, col="net_pct"),
        "original_fee_6": summarize(orig_fee_6, col="net_pct"),
        "original_train": summarize(slice_trades(orig_net, "train")),
        "original_test": summarize(slice_trades(orig_net, "test")),
        "original_ew": equal_weight_daily(orig_net),
        "original_ew_train": equal_weight_daily(slice_trades(orig_net, "train")),
        "original_ew_test": equal_weight_daily(slice_trades(orig_net, "test")),
        "original_ex_best_day": {
            "best_day": best_day,
            "stats": summarize(ex_best),
            "ew": equal_weight_daily(ex_best),
        },
        "candidates": [
            {
                "id": r["id"],
                "name": r["name"],
                "score": r["score"],
                "train": {k: v for k, v in r["train"].items() if k not in {"day_pnl", "symbol_pnl"}},
                "test": {k: v for k, v in r["test"].items() if k not in {"day_pnl", "symbol_pnl"}},
            }
            for r in cand_rows
        ],
        "chosen_ids": chosen_ids,
        "optimized_name": combo_name,
        "optimized_net": summarize(opt_df, col="net_pct") if not opt_df.empty else summarize([]),
        "optimized_train": summarize(slice_trades(combo_ts, "train")),
        "optimized_test": summarize(slice_trades(combo_ts, "test")),
        "optimized_ew": equal_weight_daily(combo_ts),
        "optimized_ew_test": equal_weight_daily(slice_trades(combo_ts, "test")),
        "walk_forward": wf_rows,
        "walk_forward_test_combined": summarize(wf_test_trades),
        "diagnosis": diag_all,
        "diagnosis_train": {k: v for k, v in diag_train.items() if k != "worst_trades"},
    }

    DATA.mkdir(parents=True, exist_ok=True)
    DOC.joinpath("img").mkdir(parents=True, exist_ok=True)
    orig_gross_df.to_csv(DATA / "trades_original_gross.csv", index=False)
    orig_net_df.to_csv(DATA / "trades_original_net.csv", index=False)
    opt_df.to_csv(DATA / "trades_optimized_net.csv", index=False)
    # strip bulky maps for json
    slim = json.loads(json.dumps(summary, ensure_ascii=False, default=str))
    for key in (
        "original_gross",
        "original_net",
        "original_fee_only",
        "original_fee_6",
        "original_train",
        "original_test",
        "optimized_net",
        "optimized_train",
        "optimized_test",
        "walk_forward_test_combined",
    ):
        if key in slim and isinstance(slim[key], dict):
            slim[key].pop("day_pnl", None)
            slim[key].pop("symbol_pnl", None)
    if "original_ex_best_day" in slim:
        slim["original_ex_best_day"]["stats"].pop("day_pnl", None)
        slim["original_ex_best_day"]["stats"].pop("symbol_pnl", None)
    for key in ("original_ew", "original_ew_train", "original_ew_test", "optimized_ew", "optimized_ew_test"):
        if key in slim and isinstance(slim[key], dict):
            slim[key].pop("series", None)
    if "original_ex_best_day" in slim:
        slim["original_ex_best_day"]["ew"].pop("series", None)
    (DATA / "summary.json").write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_all(orig_net_df, opt_df, orig_gross_df, diag_all, DOC / "img")
    print(json.dumps({k: slim[k] for k in ("data", "split", "original_gross", "original_net", "original_ew", "original_ew_test", "optimized_name", "optimized_net", "optimized_test", "original_test", "original_ex_best_day")}, ensure_ascii=False, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="tw-5m-short-sj 回測（只研究、不下單）")
    p.add_argument("--download", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args(argv)
    if not args.download and not args.run:
        args.download = True
        args.run = True
    if args.download:
        download_all(refresh=args.refresh)
    if args.run:
        run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
