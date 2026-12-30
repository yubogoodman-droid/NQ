#!/usr/bin/env python3
"""台股 1h 破底翻：原版回測、樣本內診斷、樣本外驗證。純訊號研究，不含下單。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from download_data import CACHE, SNAPSHOTS, load_bars  # noqa: E402
from engine import (  # noqa: E402
    COST_NOTE,
    Variant,
    bucket_table,
    collect_trades,
    concentration,
    enrich_index,
    load_universe,
    month_universe_map,
    quantile_buckets,
    summarize,
)
from original_strategy import loose_params  # noqa: E402

OUT = REPO / "docs" / "tw-1h-reclaim-backtest"
FIG = OUT / "figures"

# 樣本切分（進場日）：暖機後從 2024-01-02 起算。
# Train 用來診斷與挑選；Test 只在規則凍結後看一次。
TRAIN_START = "2024-01-02"
TRAIN_END = "2025-06-30"
TEST_START = "2025-07-01"
TEST_END = "2026-12-18"
FULL_START = "2024-01-02"
FULL_END = "2026-12-18"
PRIMARY_UNIVERSE = "20231214"

# 事先登記的候選。挑選只看 Train，不看 Test。
CANDIDATES = [
    Variant("original", "原版寬鬆", loose_params()),
    Variant("idx_ma20", "加權收盤 > MA20", loose_params(), ("idx_ma20",)),
    Variant("idx_ret5", "加權近5根報酬≥0", loose_params(), ("idx_ret5",)),
    Variant("ma20_up", "個股MA20較5根前上升", loose_params(), ("ma20_up",)),
    Variant("vol", "進場量 > 20均量", loose_params(), ("vol",)),
    Variant("ma60", "收盤 > MA60", loose_params(), ("ma60",)),
    Variant("no_fake", "不准假站上", loose_params(max_fakes=0)),
    Variant("skip_0900", "不做09:00進場", loose_params(), ("skip_0900",)),
    Variant("skip_1300", "不做13:00進場", loose_params(), ("skip_1300",)),
    Variant("max_bounce_8", "低點彈幅≤8%", loose_params(), ("max_bounce_8",)),
    Variant("close_pos_65", "收盤位置≥65%", loose_params(), ("close_pos_65",)),
    Variant("tp1", "停利改1R", loose_params(target_r=1.0)),
    Variant("stop5_tp12", "停損上限5%、停利1.2R", loose_params(target_r=1.2, stop_cap=0.05)),
    Variant("time12", "時間停改12根", loose_params(time_bars=12)),
]


def setup_cjk() -> None:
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
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def union_rows(snaps) -> list[dict]:
    seen = {}
    for _resolved, _codes, payload in snaps:
        for row in payload["rows"]:
            seen[row["code"]] = row
    return list(seen.values())


def slice_trades(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    if df.empty:
        return df
    a = pd.Timestamp(start, tz="Asia/Taipei")
    b = pd.Timestamp(end + " 23:59:59", tz="Asia/Taipei")
    return df[(df["entry_time"] >= a) & (df["entry_time"] <= b)].copy()


def pack_stats(df: pd.DataFrame) -> dict:
    return {
        "gross": summarize(df, "gross_pct"),
        "fee_tax": summarize(df, "fee_tax_only_pct"),
        "net": summarize(df, "net_pct"),
        "concentration_net": concentration(df, "net_pct"),
        "concentration_gross": concentration(df, "gross_pct"),
    }


def pick_winner(train_table: list[dict]) -> dict:
    """Train 挑選規則（事先寫死）：
    1. 淨報酬樣本數 ≥ 80
    2. 淨平均每筆 > 0 且 Profit Factor > 1.05
    3. 在合格者中取淨平均最高；若無人合格，取淨平均最高者並標記未通過。
    """
    eligible = [
        r
        for r in train_table
        if r["net"]["count"] >= 80 and r["net"]["avg"] > 0 and r["net"]["pf"] > 1.05
    ]
    pool = eligible or train_table
    winner = max(pool, key=lambda r: (r["net"]["avg"], r["net"]["pf"], r["net"]["count"]))
    winner = dict(winner)
    winner["passed_train_gate"] = bool(eligible)
    winner["eligible_names"] = [r["name"] for r in eligible]
    return winner


def walk_forward_windows():
    # 12 個月訓練、之後 6 個月測試，每半年滾一次。最後一段測到資料尾。
    return [
        ("2024-01-02", "2024-12-31", "2025-01-02", "2025-06-30"),
        ("2024-07-01", "2025-06-30", "2025-07-01", "2025-12-31"),
        ("2025-01-02", "2025-12-31", "2026-01-02", "2026-06-30"),
        ("2025-07-01", "2026-06-30", "2026-07-01", "2026-12-18"),
    ]


def equity_curve(df: pd.DataFrame, col: str) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    s = df.sort_values("exit_time").groupby("exit_time")[col].sum().cumsum()
    return s


def save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_equity(orig: pd.DataFrame, opt: pd.DataFrame, path: Path, title: str) -> None:
    plt.figure(figsize=(10.2, 4.8))
    if not orig.empty:
        g = equity_curve(orig, "gross_pct") * 100
        n = equity_curve(orig, "net_pct") * 100
        plt.plot(g.index, g.values, label="原版毛報酬累加", color="#79c0ff", lw=1.6)
        plt.plot(n.index, n.values, label="原版淨報酬累加", color="#f85149", lw=1.8)
    if opt is not None and not opt.empty:
        n2 = equity_curve(opt, "net_pct") * 100
        plt.plot(n2.index, n2.values, label="優化版淨報酬累加", color="#3fb950", lw=1.8)
    plt.axhline(0, color="#8b949e", lw=0.8)
    plt.title(title)
    plt.ylabel("各筆報酬相加（%）")
    plt.legend()
    save_fig(path)


def plot_monthly(df: pd.DataFrame, path: Path, title: str) -> None:
    if df.empty:
        return
    m = df.copy()
    m["month"] = m["entry_time"].dt.tz_convert("Asia/Taipei").dt.strftime("%Y-%m")
    g = m.groupby("month")[["gross_pct", "net_pct"]].sum() * 100
    plt.figure(figsize=(10.2, 4.6))
    x = np.arange(len(g))
    plt.bar(x - 0.18, g["gross_pct"], width=0.36, label="毛", color="#79c0ff")
    plt.bar(x + 0.18, g["net_pct"], width=0.36, label="淨", color="#f85149")
    plt.xticks(x, g.index, rotation=60, ha="right", fontsize=8)
    plt.axhline(0, color="#8b949e", lw=0.8)
    plt.title(title)
    plt.ylabel("當月進場交易報酬相加（%）")
    plt.legend()
    save_fig(path)


def plot_hist(df: pd.DataFrame, path: Path, title: str) -> None:
    if df.empty:
        return
    plt.figure(figsize=(8.6, 4.4))
    plt.hist(df["gross_pct"] * 100, bins=40, alpha=0.55, label="毛", color="#79c0ff")
    plt.hist(df["net_pct"] * 100, bins=40, alpha=0.55, label="淨", color="#f85149")
    plt.axvline(0, color="#8b949e", lw=0.8)
    plt.title(title)
    plt.xlabel("單筆報酬（%）")
    plt.legend()
    save_fig(path)


def plot_buckets(rows: list[dict], path: Path, title: str) -> None:
    if not rows:
        return
    labels = [r["bucket"] for r in rows]
    avgs = [r["avg"] * 100 for r in rows]
    colors = ["#3fb950" if a >= 0 else "#f85149" for a in avgs]
    plt.figure(figsize=(8.8, 4.4))
    plt.bar(labels, avgs, color=colors)
    plt.axhline(0, color="#8b949e", lw=0.8)
    plt.title(title)
    plt.ylabel("淨平均每筆（%）")
    plt.xticks(rotation=25, ha="right")
    save_fig(path)


def plot_compare_bars(table: list[dict], path: Path, title: str, split: str) -> None:
    names = [r["label"] for r in table]
    avgs = [r[split]["net"]["avg"] * 100 for r in table]
    colors = ["#3fb950" if a >= 0 else "#f85149" for a in avgs]
    plt.figure(figsize=(10.4, 5.2))
    plt.barh(names[::-1], avgs[::-1], color=colors[::-1])
    plt.axvline(0, color="#8b949e", lw=0.8)
    plt.title(title)
    plt.xlabel("淨平均每筆（%）")
    save_fig(path)


def diagnose(train: pd.DataFrame) -> dict:
    out = {}
    if train.empty:
        return out
    t = train.copy()
    t["hour"] = t["hour"].astype(int)
    out["hour"] = bucket_table(t, "hour")
    t["idx_regime"] = np.where(t["idx_above_ma20"] == True, "加權>MA20", "加權≤MA20或缺失")
    out["idx_regime"] = bucket_table(t, "idx_regime")
    t["ma20_dir"] = np.where(t["ma20_slope"] > 0, "MA20上升", "MA20走平或下降")
    out["ma20_dir"] = bucket_table(t, "ma20_dir")
    t["vol_dir"] = np.where(t["vol_ratio"] >= 1.0, "量≥均量", "量<均量")
    out["vol_dir"] = bucket_table(t, "vol_dir")
    t["ma60_dir"] = np.where(t["above_ma60"], "站上MA60", "未站上MA60")
    out["ma60_dir"] = bucket_table(t, "ma60_dir")
    t["fake_dir"] = np.where(t["fake_stands"] > 0, "有假站上", "無假站上")
    out["fake_dir"] = bucket_table(t, "fake_dir")
    t["bounce_q"] = quantile_buckets(t, "bounce_pct").astype(str)
    out["bounce_q"] = bucket_table(t, "bounce_q")
    t["depth_q"] = quantile_buckets(t, "depth_pct").astype(str)
    out["depth_q"] = bucket_table(t, "depth_q")
    t["bias_q"] = quantile_buckets(t, "bias_ma20").astype(str)
    out["bias_q"] = bucket_table(t, "bias_q")
    t["risk_q"] = quantile_buckets(t, "risk_pct").astype(str)
    out["risk_q"] = bucket_table(t, "risk_q")
    out["reason"] = bucket_table(t, "reason")
    return out


def build_combo(diag: dict) -> Variant:
    """依 Train 診斷組一個有交易邏輯的組合，規則在看 Test 前凍結。"""
    filters = []
    # 只納入 Train 淨平均明顯較差、且對側較好的條件。
    def worse(rows, bad, good):
        m = {r["bucket"]: r for r in rows}
        if bad in m and good in m:
            return m[bad]["avg"] < m[good]["avg"] and m[bad]["avg"] < 0
        return False

    if worse(diag.get("idx_regime", []), "加權≤MA20或缺失", "加權>MA20"):
        filters.append("idx_ma20")
    if worse(diag.get("ma20_dir", []), "MA20走平或下降", "MA20上升"):
        filters.append("ma20_up")
    if worse(diag.get("vol_dir", []), "量<均量", "量≥均量"):
        filters.append("vol")
    if worse(diag.get("ma60_dir", []), "未站上MA60", "站上MA60"):
        filters.append("ma60")
    hours = {r["bucket"]: r for r in diag.get("hour", [])}
    if "9" in hours and hours["9"]["avg"] < 0 and hours["9"]["count"] >= 30:
        filters.append("skip_0900")
    if "13" in hours and hours["13"]["avg"] < 0 and hours["13"]["count"] >= 30:
        filters.append("skip_1300")
    # 出場：若停損占比高且停損平均很傷，改收斂風險。
    reasons = {r["bucket"]: r for r in diag.get("reason", [])}
    params = loose_params()
    if reasons.get("stop", {}).get("count", 0) >= 40:
        params = loose_params(target_r=1.2, stop_cap=0.05)
    label = "診斷組合：" + ("、".join(filters) if filters else "無額外濾網")
    if params.stop_cap:
        label += "；停損上限5%、停利1.2R"
    return Variant("combo", label, params, tuple(filters))


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and (np.isinf(obj) or np.isnan(obj)):
        return None
    return obj


def main() -> int:
    setup_cjk()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    primary = load_universe(PRIMARY_UNIVERSE)
    snaps = month_universe_map([s["resolved"] for s in manifest["snapshots"]])
    index_df = enrich_index(load_bars("^TWII"))
    if index_df.empty:
        raise SystemExit("missing ^TWII bars")

    print(f"primary universe {primary['resolved']} n={primary['n']}")
    print(f"index bars={len(index_df)} {index_df.index[0]} -> {index_df.index[-1]}")

    # 原版：固定事前股票池
    orig_all, orig_meta = collect_trades(
        primary["rows"],
        loose_params(),
        start=FULL_START,
        end=FULL_END,
        index_df=index_df,
    )
    orig_train = slice_trades(orig_all, TRAIN_START, TRAIN_END)
    orig_test = slice_trades(orig_all, TEST_START, TEST_END)
    print("original", orig_meta, "train", len(orig_train), "test", len(orig_test))

    diag = diagnose(orig_train)
    combo = build_combo(diag)
    candidates = list(CANDIDATES) + [combo]

    train_table = []
    stored = {}
    for var in candidates:
        df, meta = collect_trades(
            primary["rows"],
            var.params,
            var.filters,
            start=FULL_START,
            end=FULL_END,
            index_df=index_df,
        )
        stored[var.name] = df
        tr = slice_trades(df, TRAIN_START, TRAIN_END)
        te = slice_trades(df, TEST_START, TEST_END)
        rec = {
            "name": var.name,
            "label": var.label,
            "filters": list(var.filters),
            "params": var.params.__dict__,
            "meta": meta,
            "train": pack_stats(tr),
            "test": pack_stats(te),
            "full": pack_stats(df),
        }
        # pick_winner 讀 train.net
        rec["net"] = rec["train"]["net"]
        train_table.append(rec)
        print(
            f"{var.name:14s} train n={rec['train']['net']['count']:4d} "
            f"avg={rec['train']['net']['avg']*100:+.3f}% pf={rec['train']['net']['pf']:.2f} | "
            f"test n={rec['test']['net']['count']:4d} avg={rec['test']['net']['avg']*100:+.3f}%"
        )

    winner = pick_winner(train_table)
    print("winner", winner["name"], "passed", winner["passed_train_gate"])

    # Walk-forward：每段只用該段 train 重選，再看下一段 test。
    wf = []
    for tr_a, tr_b, te_a, te_b in walk_forward_windows():
        rows = []
        for rec in train_table:
            df = stored[rec["name"]]
            part = slice_trades(df, tr_a, tr_b)
            st = summarize(part, "net_pct")
            rows.append({"name": rec["name"], "label": rec["label"], "net": st})
        chosen = pick_winner(rows)
        test_df = slice_trades(stored[chosen["name"]], te_a, te_b)
        orig_wf = slice_trades(stored["original"], te_a, te_b)
        wf.append(
            {
                "train": [tr_a, tr_b],
                "test": [te_a, te_b],
                "chosen": chosen["name"],
                "chosen_label": chosen["label"],
                "passed_train_gate": chosen["passed_train_gate"],
                "train_net": chosen["net"],
                "test_net": summarize(test_df, "net_pct"),
                "test_gross": summarize(test_df, "gross_pct"),
                "original_test_net": summarize(orig_wf, "net_pct"),
            }
        )

    # 穩健性：月滾股票池、單檔不重疊
    roll_rows = union_rows(snaps)
    roll_orig, roll_meta = collect_trades(
        roll_rows,
        loose_params(),
        start=FULL_START,
        end=FULL_END,
        rolling_snaps=snaps,
        index_df=index_df,
    )
    onepos, onepos_meta = collect_trades(
        primary["rows"],
        loose_params(),
        start=FULL_START,
        end=FULL_END,
        index_df=index_df,
        one_position=True,
    )
    winner_df = stored[winner["name"]]

    # 圖
    plot_equity(orig_all, winner_df, FIG / "equity_full.png", "全樣本權益：原版毛／淨 vs 樣本內選出的版本")
    plot_equity(orig_train, slice_trades(winner_df, TRAIN_START, TRAIN_END), FIG / "equity_train.png", "樣本內權益曲線")
    plot_equity(orig_test, slice_trades(winner_df, TEST_START, TEST_END), FIG / "equity_test.png", "樣本外權益曲線")
    plot_monthly(orig_all, FIG / "monthly_original.png", "原版每月報酬相加（毛 vs 淨）")
    plot_hist(orig_all, FIG / "hist_original.png", "原版單筆報酬分布")
    plot_buckets(diag.get("hour", []), FIG / "diag_hour.png", "樣本內：進場時段淨平均")
    plot_buckets(diag.get("idx_regime", []), FIG / "diag_index.png", "樣本內：大盤是否站上 MA20")
    plot_buckets(diag.get("ma20_dir", []), FIG / "diag_ma20.png", "樣本內：個股 MA20 方向")
    plot_buckets(diag.get("reason", []), FIG / "diag_reason.png", "樣本內：出場原因淨平均")
    plot_compare_bars(train_table, FIG / "candidates_train.png", "樣本內各候選淨平均", "train")
    plot_compare_bars(train_table, FIG / "candidates_test.png", "樣本外各候選淨平均（僅供對照，不用來挑選）", "test")

    orig_all.to_csv(OUT / "trades_original.csv", index=False)
    winner_df.to_csv(OUT / "trades_selected.csv", index=False)
    orig_train.to_csv(OUT / "trades_original_train.csv", index=False)
    orig_test.to_csv(OUT / "trades_original_test.csv", index=False)

    data_span = {
        "index_start": str(index_df.index[0]),
        "index_end": str(index_df.index[-1]),
        "index_bars": int(len(index_df)),
        "symbols_ok": manifest.get("ok"),
        "symbols_requested": manifest.get("symbols"),
        "download_errors": manifest.get("errors"),
    }
    results = {
        "data": data_span,
        "primary_universe": {
            "date": primary["resolved"],
            "n": primary["n"],
            "first": primary["rows"][0],
            "last": primary["rows"][-1],
        },
        "splits": {
            "train": [TRAIN_START, TRAIN_END],
            "test": [TEST_START, TEST_END],
            "full": [FULL_START, FULL_END],
        },
        "costs": COST_NOTE,
        "original_meta": orig_meta,
        "original": {
            "full": pack_stats(orig_all),
            "train": pack_stats(orig_train),
            "test": pack_stats(orig_test),
        },
        "diagnosis_train": diag,
        "candidates": [
            {k: v for k, v in rec.items() if k != "net"} for rec in train_table
        ],
        "selected": {
            "name": winner["name"],
            "label": winner["label"],
            "passed_train_gate": winner["passed_train_gate"],
            "eligible_names": winner["eligible_names"],
            "train": winner["train"],
            "test": winner["test"],
            "full": winner["full"],
        },
        "walk_forward": wf,
        "robustness": {
            "rolling_universe": {"meta": roll_meta, "full": pack_stats(roll_orig)},
            "one_position": {"meta": onepos_meta, "full": pack_stats(onepos)},
        },
        "combo": {"name": combo.name, "label": combo.label, "filters": list(combo.filters), "params": combo.params.__dict__},
    }
    (OUT / "results.json").write_text(json.dumps(jsonable(results), ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
