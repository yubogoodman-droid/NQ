#!/usr/bin/env python3
"""台股 1h 均線多排站上 MA60：原版回測、樣本內外優化、圖表與報告數據。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from backtest import simulate_symbol, trades_to_frame
from data import BARS_DIR, CACHE, UNIVERSE_DIR, load_or_fetch_bars
from filters import CANDIDATES, make_filter
from metrics import bucket_table, concentration, monthly_table, summarize
from strategy import add_indicators

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
START = "2025-01-15"
END = "2026-12-18"
TRAIN_END = date(2025, 12, 31)
TEST_START = date(2026, 1, 1)


def _setup_cjk() -> None:
    for fp in (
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


def split_of(day: date) -> str:
    if day <= TRAIN_END:
        return "train"
    if day >= TEST_START:
        return "test"
    return "other"


def load_universes() -> list[dict]:
    files = sorted(UNIVERSE_DIR.glob("*.json"))
    out = []
    for path in files:
        out.append(json.loads(path.read_text(encoding="utf-8")))
    out.sort(key=lambda x: x["asof"])
    return out


def universe_for_day(universes: list[dict], day: date) -> dict[str, dict]:
    ymd = day.strftime("%Y%m%d")
    chosen = None
    for uni in universes:
        if uni["asof"] < ymd:
            chosen = uni
        else:
            break
    if chosen is None:
        chosen = universes[0]
    return {row["code"]: row for row in chosen["rows"]}


def load_bars_map(symbols: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for sym in symbols:
        path = BARS_DIR / f"{sym.replace('^', 'IDX_')}.csv"
        if not path.exists():
            continue
        df = load_or_fetch_bars(sym)
        if df is None or df.empty:
            continue
        out[sym] = df
    return out


def run_variant(
    bars: dict[str, pd.DataFrame],
    universes: list[dict],
    index_feat: pd.DataFrame,
    spec: dict,
    start: str = START,
    end: str = END,
) -> pd.DataFrame:
    filt = make_filter(spec.get("filter") or {})
    trades = []
    # 以代號聚合，股票池依訊號日所屬月份決定。
    codes = {}
    for uni in universes:
        for row in uni["rows"]:
            codes[row["code"]] = row
    for code, row in codes.items():
        df = bars.get(row["symbol"])
        if df is None:
            continue
        # 先跑完整段，再依當月股票池過濾。
        raw = simulate_symbol(
            row,
            df,
            index_feat,
            start=start,
            end=end,
            split_of=split_of,
            filter_fn=filt,
            exit_mode=spec.get("exit_mode", "hold_5d"),
            stop_pct=spec.get("stop_pct"),
            target_pct=spec.get("target_pct"),
            time_bars=spec.get("time_bars"),
            trail_ma=spec.get("trail_ma"),
            one_position=True,
            allowed_day=lambda day, code=code: code in universe_for_day(universes, day),
        )
        trades.extend(raw)
    frame = trades_to_frame(trades)
    if frame.empty:
        return frame
    return frame.sort_values(["signal_time", "code"]).reset_index(drop=True)


def score_train(stats: dict) -> float:
    """樣本內排序：先看淨期望，再要求樣本數，懲罰過少交易。"""
    n = stats.get("n") or 0
    avg = stats.get("avg")
    pf = stats.get("profit_factor")
    if n < 40 or avg is None:
        return -999.0
    pf_term = 0.0 if pf is None or pf == float("inf") else min(pf, 3.0) * 0.002
    return float(avg) + pf_term + min(n, 200) * 1e-6


def walk_forward_windows() -> list[dict]:
    # 6 個月訓練、之後 2 個月測試，步進 2 個月。
    windows = []
    starts = [
        ("2025-01-15", "2025-06-30", "2025-07-01", "2025-08-31"),
        ("2025-03-01", "2025-08-31", "2025-09-01", "2025-10-31"),
        ("2025-05-01", "2025-10-31", "2025-11-01", "2025-12-31"),
        ("2025-07-01", "2025-12-31", "2026-01-01", "2026-02-28"),
        ("2025-09-01", "2026-02-28", "2026-03-01", "2026-04-30"),
        ("2025-11-01", "2026-04-30", "2026-05-01", "2026-06-30"),
        ("2026-01-01", "2026-06-30", "2026-07-01", "2026-08-31"),
        ("2026-03-01", "2026-08-31", "2026-09-01", "2026-10-31"),
        ("2026-05-01", "2026-10-31", "2026-11-01", "2026-12-18"),
    ]
    for a, b, c, d in starts:
        windows.append({"train_start": a, "train_end": b, "test_start": c, "test_end": d})
    return windows


def slice_trades(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    ts = pd.to_datetime(df["signal_time"])
    return df[(ts.dt.date >= pd.Timestamp(start).date()) & (ts.dt.date <= pd.Timestamp(end).date())]


def plot_equity(frames: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    _setup_cjk()
    n = max(1, len(frames))
    fig, axes = plt.subplots(n, 1, figsize=(10.5, 3.4 * n), facecolor="#0c1210", sharex=False)
    if n == 1:
        axes = [axes]
    colors = ["#79c0ff", "#3dba7a", "#f0c14b", "#f472b6"]
    for ax, ((name, df), col) in zip(axes, zip(frames.items(), colors)):
        ax.set_facecolor("#101814")
        if df is not None and not df.empty:
            eq = df.sort_values("exit_time")["net"].cumsum()
            ax.plot(range(len(eq)), eq.to_numpy() * 100, label=name, color=col, lw=1.6)
        ax.axhline(0, color="#8aa193", lw=0.8)
        ax.set_title(f"{title} · {name}", color="#e8f0ea")
        ax.set_xlabel("交易序（依出場時間）", color="#8aa193")
        ax.set_ylabel("各筆淨報酬相加（百分點）", color="#8aa193")
        ax.tick_params(colors="#8aa193")
        for sp in ax.spines.values():
            sp.set_color("#2a3a33")
        ax.legend(frameon=False, labelcolor="#c8d5cc")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_monthly(df: pd.DataFrame, path: Path, title: str) -> None:
    _setup_cjk()
    rows = monthly_table(df)
    if not rows:
        return
    months = [r["month"] for r in rows]
    vals = [r["total"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    colors = ["#3dba7a" if v >= 0 else "#e35d5d" for v in vals]
    ax.bar(months, vals, color=colors)
    ax.axhline(0, color="#8aa193", lw=0.8)
    ax.set_title(title, color="#e8f0ea")
    ax.tick_params(colors="#8aa193", axis="x", rotation=45)
    ax.tick_params(colors="#8aa193", axis="y")
    ax.set_ylabel("當月淨報酬合計（%）", color="#8aa193")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_buckets(rows: list[dict], path: Path, title: str) -> None:
    _setup_cjk()
    if not rows:
        return
    labels = [r["bucket"] for r in rows]
    avgs = [(r["avg"] or 0) * 100 for r in rows]
    ns = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(9.6, 4.6), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    colors = ["#3dba7a" if v >= 0 else "#e35d5d" for v in avgs]
    ax.bar(labels, avgs, color=colors)
    for i, (v, n) in enumerate(zip(avgs, ns)):
        ax.text(i, v, f"n={n}", ha="center", va="bottom" if v >= 0 else "top", color="#c8d5cc", fontsize=8)
    ax.axhline(0, color="#8aa193", lw=0.8)
    ax.set_title(title, color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    ax.set_ylabel("平均每筆淨報酬（%）", color="#8aa193")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_compare_bars(orig: dict, opt: dict, path: Path) -> None:
    _setup_cjk()
    panels = [
        ("勝率 %", (orig.get("win_rate") or 0) * 100, (opt.get("win_rate") or 0) * 100),
        ("平均每筆淨報酬 %", (orig.get("avg") or 0) * 100, (opt.get("avg") or 0) * 100),
        ("Profit Factor", orig.get("profit_factor") or 0, opt.get("profit_factor") or 0),
        ("最差單筆 %", (orig.get("worst") or 0) * 100, (opt.get("worst") or 0) * 100),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), facecolor="#0c1210")
    for ax, (title, a, b) in zip(axes.ravel(), panels):
        ax.set_facecolor("#101814")
        ax.bar(["原版", "優化版"], [a, b], color=["#79c0ff", "#3dba7a"])
        ax.axhline(0, color="#8aa193", lw=0.8)
        ax.set_title(title, color="#e8f0ea")
        ax.tick_params(colors="#8aa193")
        for sp in ax.spines.values():
            sp.set_color("#2a3a33")
        for i, v in enumerate([a, b]):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", color="#c8d5cc", fontsize=9)
    fig.suptitle("樣本外：原版 vs 優化版", color="#e8f0ea")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_walk_forward(rows: list[dict], path: Path) -> None:
    _setup_cjk()
    labels = [f"{r['test_start'][2:7]}\n{r['test_end'][5:7]}" for r in rows]
    orig = [(r["test_orig"].get("avg") or 0) * 100 for r in rows]
    picked = [(r["test_picked"].get("avg") or 0) * 100 for r in rows]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10.8, 4.8), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    ax.bar(x - w / 2, orig, w, label="原版", color="#79c0ff")
    ax.bar(x + w / 2, picked, w, label="該窗訓練期挑出的規則", color="#3dba7a")
    ax.axhline(0, color="#8aa193", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("測試窗平均每筆淨報酬 %", color="#8aa193")
    ax.set_title("Walk-Forward：各測試窗平均淨報酬", color="#e8f0ea")
    ax.tick_params(colors="#8aa193")
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    ax.legend(frameon=False, labelcolor="#c8d5cc")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def json_safe(obj):
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    return obj


def diagnose(train: pd.DataFrame) -> dict:
    out = {}
    if train is None or train.empty:
        return out
    tmp = train.copy()
    tmp["hour_lab"] = tmp["hour"].astype(str)
    hour_rows = []
    for hour, part in tmp.groupby("hour"):
        hour_rows.append({"bucket": f"{int(hour):02d}:00", **summarize(part)})
    out["hour"] = hour_rows
    out["ext"] = bucket_table(
        tmp,
        "ext_ma60",
        bins=[-1, 0.01, 0.02, 0.03, 0.05, 9],
        labels=["<=1%", "1-2%", "2-3%", "3-5%", ">5%"],
    )
    out["vol"] = bucket_table(
        tmp,
        "vol_ratio",
        bins=[-1, 0.8, 1.2, 2.0, 4.0, 999],
        labels=["<0.8", "0.8-1.2", "1.2-2", "2-4", ">4"],
    )
    mkt = []
    for flag, part in tmp.groupby(tmp["index_above_ma20"].map(lambda x: "加權>MA20" if x is True else ("加權<=MA20" if x is False else "對不到加權"))):
        mkt.append({"bucket": str(flag), **summarize(part)})
    out["market"] = mkt
    slope = []
    tmp["slope_lab"] = np.where(tmp["ma60_slope"] > 0, "MA60上彎", "MA60走平或下彎")
    for flag, part in tmp.groupby("slope_lab"):
        slope.append({"bucket": str(flag), **summarize(part)})
    out["ma60_slope"] = slope
    below = bucket_table(
        tmp,
        "bars_below_ma60",
        bins=[-0.1, 1, 3, 8, 20, 999],
        labels=["0-1根", "2-3根", "4-8根", "9-20根", ">20根"],
    )
    out["bars_below"] = below
    pos = bucket_table(
        tmp,
        "close_pos",
        bins=[-0.1, 0.4, 0.65, 0.85, 1.01],
        labels=["<40%", "40-65%", "65-85%", ">=85%"],
    )
    out["close_pos"] = pos
    return out


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    universes = load_universes()
    if not universes:
        raise SystemExit("no universes; run fetch_all.py first")
    symbols = ["^TWII"]
    for uni in universes:
        symbols.extend(r["symbol"] for r in uni["rows"])
    symbols = list(dict.fromkeys(symbols))
    bars = load_bars_map(symbols)
    if "^TWII" not in bars:
        raise SystemExit("missing ^TWII bars")
    index_feat = add_indicators(bars["^TWII"])
    close = index_feat["Close"]
    index_feat["index_ret5"] = close / close.shift(5) - 1.0
    index_feat["index_above_ma20"] = index_feat["Close"] > index_feat["ma20"]
    index_feat["index_above_ma60"] = index_feat["Close"] > index_feat["ma60"]

    data_meta = {
        "source": "Yahoo Finance chart API interval=60m includePrePost=false",
        "universe_source": "TWSE MI_INDEX + TPEx dailyQuotes，每月初以前一交易日成交額重建",
        "bar_start": str(min(df.index.min() for df in bars.values())),
        "bar_end": str(max(df.index.max() for df in bars.values())),
        "symbols_requested": len(symbols) - 1,
        "symbols_loaded": len(bars) - 1,
        "universe_months": [
            {"asof": u["asof"], "n": u["n"], "cutoff_yi": round(u["cutoff_amount"] / 1e8, 2)}
            for u in universes
        ],
        "research_start": START,
        "research_end": END,
        "train_end": str(TRAIN_END),
        "test_start": str(TEST_START),
        "cost": {
            "fee_each_side": 0.001425,
            "tax_sell": 0.003,
            "slippage_each_side": 0.001,
            "round_trip_approx": 0.00785,
        },
        "entry": "訊號已收盤後，下一根開盤進場",
        "original_exit": "其後第 5 個交易日收盤出場",
    }

    variant_frames = {}
    variant_stats = []
    for spec in CANDIDATES:
        print(f"run {spec['id']}", flush=True)
        frame = run_variant(bars, universes, index_feat, spec)
        variant_frames[spec["id"]] = frame
        train = frame[frame["split"] == "train"] if not frame.empty else frame
        test = frame[frame["split"] == "test"] if not frame.empty else frame
        rec = {
            "id": spec["id"],
            "label": spec["label"],
            "spec": spec,
            "all": summarize(frame),
            "train": summarize(train),
            "test": summarize(test),
            "train_score": score_train(summarize(train)),
        }
        variant_stats.append(rec)
        if not frame.empty:
            frame.to_csv(RESULTS / f"trades_{spec['id']}.csv", index=False)

    ranked = sorted(variant_stats, key=lambda r: r["train_score"], reverse=True)
    # 優化版必須在樣本內優於原版，且樣本外只做驗證、不再改規則。
    orig = next(r for r in variant_stats if r["id"] == "orig_hold5")
    picked = None
    for rec in ranked:
        if rec["id"] == "orig_hold5":
            continue
        if rec["train"]["n"] >= 40 and (rec["train"]["avg"] or -1) > (orig["train"]["avg"] or 0):
            picked = rec
            break
    if picked is None:
        picked = ranked[0]

    orig_df = variant_frames["orig_hold5"]
    opt_df = variant_frames[picked["id"]]
    orig_train = orig_df[orig_df["split"] == "train"] if not orig_df.empty else orig_df
    orig_test = orig_df[orig_df["split"] == "test"] if not orig_df.empty else orig_df
    opt_train = opt_df[opt_df["split"] == "train"] if not opt_df.empty else opt_df
    opt_test = opt_df[opt_df["split"] == "test"] if not opt_df.empty else opt_df

    diagnosis = diagnose(orig_train)

    wf_rows = []
    # Walk-forward：每個窗只用該窗訓練期，從同一組事先登記候選裡挑，再看隨後測試期。
    for win in walk_forward_windows():
        best = None
        best_score = -1e9
        for spec in CANDIDATES:
            frame = variant_frames[spec["id"]]
            tr = slice_trades(frame, win["train_start"], win["train_end"])
            st = summarize(tr)
            sc = score_train(st)
            if sc > best_score:
                best_score = sc
                best = spec["id"]
        te_orig = summarize(slice_trades(orig_df, win["test_start"], win["test_end"]))
        te_best = summarize(slice_trades(variant_frames[best], win["test_start"], win["test_end"]))
        wf_rows.append(
            {
                **win,
                "picked": best,
                "train_score": best_score,
                "test_orig": te_orig,
                "test_picked": te_best,
            }
        )

    # 圖
    plot_equity(
        {"原版全樣本": orig_df, "優化版全樣本": opt_df},
        CHARTS / "equity_full.png",
        "全樣本累計淨報酬（各筆相加）",
    )
    plot_equity(
        {"原版樣本外": orig_test, "優化版樣本外": opt_test},
        CHARTS / "equity_oos.png",
        "樣本外累計淨報酬（2026）",
    )
    plot_monthly(orig_df, CHARTS / "monthly_orig.png", "原版每月淨報酬合計")
    plot_monthly(opt_df, CHARTS / "monthly_opt.png", "優化版每月淨報酬合計")
    plot_buckets(diagnosis.get("hour") or [], CHARTS / "diag_hour.png", "樣本內：進場時段平均淨報酬")
    plot_buckets(diagnosis.get("ext") or [], CHARTS / "diag_ext.png", "樣本內：站上 MA60 乖離")
    plot_buckets(diagnosis.get("vol") or [], CHARTS / "diag_vol.png", "樣本內：量能倍數")
    plot_buckets(diagnosis.get("market") or [], CHARTS / "diag_market.png", "樣本內：加權是否站上 MA20")
    plot_compare_bars(summarize(orig_test), summarize(opt_test), CHARTS / "compare_oos.png")
    plot_walk_forward(wf_rows, CHARTS / "walk_forward.png")

    # 原版前瞻：訊號收盤到 +1/+3/+5 日，對齊原掃描器 fill_fwd（未扣成本）。
    fwd = original_forward_stats(bars, universes)

    payload = {
        "data": data_meta,
        "original": {
            "all": summarize(orig_df),
            "train": summarize(orig_train),
            "test": summarize(orig_test),
            "concentration_all": concentration(orig_df),
            "concentration_test": concentration(orig_test),
            "monthly": monthly_table(orig_df),
            "exit_reasons": orig_df["exit_reason"].value_counts().to_dict() if not orig_df.empty else {},
            "forward_signal_close": fwd,
        },
        "optimized": {
            "picked": picked,
            "all": summarize(opt_df),
            "train": summarize(opt_train),
            "test": summarize(opt_test),
            "concentration_all": concentration(opt_df),
            "monthly": monthly_table(opt_df),
            "exit_reasons": opt_df["exit_reason"].value_counts().to_dict() if not opt_df.empty else {},
        },
        "candidates": variant_stats,
        "ranked_train": [{"id": r["id"], "train_score": r["train_score"], "train": r["train"], "test": r["test"]} for r in ranked],
        "diagnosis_train": diagnosis,
        "walk_forward": wf_rows,
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not orig_df.empty:
        orig_df.to_csv(RESULTS / "trades_original.csv", index=False)
    if not opt_df.empty:
        opt_df.to_csv(RESULTS / "trades_optimized.csv", index=False)
    print("picked", picked["id"], "train", picked["train"], "test", picked["test"])
    print("original train", orig["train"], "test", orig["test"])
    return 0


def original_forward_stats(bars, universes) -> dict:
    from strategy import detect_signals, next_session_close_idx

    rows = []
    codes = {}
    for uni in universes:
        for row in uni["rows"]:
            codes[row["code"]] = row
    for code, row in codes.items():
        df = bars.get(row["symbol"])
        if df is None or len(df) < 61:
            continue
        close = df["Close"].to_numpy(float)
        for sig in detect_signals(df):
            ts = df.index[sig.idx]
            day = ts.date()
            if day < pd.Timestamp(START).date() or day > pd.Timestamp(END).date():
                continue
            if code not in universe_for_day(universes, day):
                continue
            rec = {"code": code, "time": str(ts), "split": split_of(day)}
            for n, key in ((1, "fwd_1d"), (3, "fwd_3d"), (5, "fwd_5d")):
                j = next_session_close_idx(df.index, sig.idx, n)
                rec[key] = None if j is None or close[sig.idx] == 0 else float(close[j] / close[sig.idx] - 1.0)
            rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return {"n": 0}

    def pack(part: pd.DataFrame) -> dict:
        out = {"n": int(len(part)), "names": int(part["code"].nunique())}
        for key in ("fwd_1d", "fwd_3d", "fwd_5d"):
            xs = part[key].dropna()
            out[key] = None if xs.empty else float(xs.mean())
            out[key + "_n"] = int(len(xs))
            out[key + "_wr"] = None if xs.empty else float((xs > 0).mean())
        return out

    return {
        "all": pack(df),
        "train": pack(df[df["split"] == "train"]),
        "test": pack(df[df["split"] == "test"]),
    }


if __name__ == "__main__":
    raise SystemExit(main())
