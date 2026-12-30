#!/usr/bin/env python3
"""樣本內診斷後的後續濾網。門檻只取自 Train，再看 Test 與 Walk-Forward。

後續規則（Train 四分位觀察到弱彈、淺破底較差之後才加上）：
- bounce5：進場收盤相對破底低點彈幅 ≥ 5%
- depth75：深度 ≥ Train 原版深度第 75 百分位
- idx_bounce5：加權收盤 > MA20 且彈幅 ≥ 5%

這些不是第一輪事先登記候選，報告裡分開寫。不含下單。
"""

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

OUT = REPO / "docs" / "tw-1h-reclaim-backtest"
FIG = OUT / "figures"
TRAIN_END = "2025-06-30"
TEST_START = "2025-07-01"
TEST_END = "2026-12-18"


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


def stats(df: pd.DataFrame, col: str = "net_pct") -> dict:
    if df is None or df.empty:
        return {"count": 0}
    r = df[col].to_numpy(float)
    wins = r[r > 0]
    losses = r[r < 0]
    gains = float(wins.sum()) if len(wins) else 0.0
    loss = float(-losses.sum()) if len(losses) else 0.0
    equity = np.cumsum(r)
    peak = np.maximum.accumulate(equity)
    mdd = float((peak - equity).max()) if len(equity) else 0.0
    payoff = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else 0.0
    return {
        "count": int(len(r)),
        "win_rate": float((r > 0).mean() * 100.0),
        "avg": float(r.mean()),
        "median": float(np.median(r)),
        "total": float(r.sum()),
        "pf": float(gains / loss) if loss else None,
        "payoff": payoff,
        "mdd_sum": mdd,
        "worst": float(r.min()),
        "best": float(r.max()),
    }


def slice_df(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    a = pd.Timestamp(start, tz="Asia/Taipei")
    b = pd.Timestamp(end + " 23:59:59", tz="Asia/Taipei")
    return df[(df["entry_time"] >= a) & (df["entry_time"] <= b)].copy()


def equity_1pct(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"end": 1.0, "mdd": 0.0}
    s = df.sort_values("exit_time")
    eq = 1.0 + np.cumsum(s["net_pct"].to_numpy(float) * 0.01)
    peak = np.maximum.accumulate(eq)
    return {"end": float(eq[-1]), "mdd": float(((peak - eq) / peak).max())}


def exclude_top_days(df: pd.DataFrame, n: int = 5) -> dict:
    if df.empty:
        return {"count": 0}
    by = df.groupby("day")["net_pct"].sum().sort_values(ascending=False)
    rest = df[~df["day"].isin(set(by.head(n).index))]
    out = stats(rest)
    out["top_sum"] = float(by.head(n).sum())
    out["full_sum"] = float(df["net_pct"].sum())
    return out


def max_concurrent(df: pd.DataFrame) -> int:
    events = []
    for rec in df.itertuples():
        events.append((rec.entry_time, 1))
        events.append((rec.exit_time, -1))
    events.sort()
    cur = mx = 0
    for _, delta in events:
        cur += delta
        mx = max(mx, cur)
    return int(mx)


def cap_first(df: pd.DataFrame, max_pos: int = 10) -> pd.DataFrame:
    df = df.sort_values(["entry_time", "code"])
    opens = []
    taken = []
    for rec in df.itertuples(index=False):
        opens = [t for t in opens if t > rec.entry_time]
        if len(opens) >= max_pos:
            continue
        opens.append(rec.exit_time)
        taken.append(rec)
    return pd.DataFrame(taken)


def plot_equity(series_map: dict, path: Path, title: str) -> None:
    plt.figure(figsize=(10.2, 4.8))
    for label, df in series_map.items():
        if df.empty:
            continue
        s = df.sort_values("exit_time").groupby("exit_time")["net_pct"].sum().cumsum() * 100
        plt.plot(s.index, s.values, label=label, lw=1.7)
    plt.axhline(0, color="#8b949e", lw=0.8)
    plt.title(title)
    plt.ylabel("淨報酬相加（%）")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=130)
    plt.close()


def main() -> int:
    setup_cjk()
    orig = pd.read_csv(OUT / "trades_original.csv")
    orig["entry_time"] = pd.to_datetime(orig["entry_time"], utc=True).dt.tz_convert("Asia/Taipei")
    orig["exit_time"] = pd.to_datetime(orig["exit_time"], utc=True).dt.tz_convert("Asia/Taipei")
    orig["day"] = orig["entry_time"].dt.date
    train = slice_df(orig, "2024-01-02", TRAIN_END)
    depth_q75 = float(train["depth_pct"].quantile(0.75))
    bounce_q75 = float(train["bounce_pct"].quantile(0.75))

    variants = {
        "original": orig,
        "idx_ma20": orig[orig["idx_above_ma20"] == True],
        "bounce5": orig[orig["bounce_pct"] >= 0.05],
        "depth_q75": orig[orig["depth_pct"] >= depth_q75],
        "idx_bounce5": orig[(orig["idx_above_ma20"] == True) & (orig["bounce_pct"] >= 0.05)],
        "idx_depth_q75": orig[(orig["idx_above_ma20"] == True) & (orig["depth_pct"] >= depth_q75)],
    }

    windows = [
        ("2025-01-02", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-02", "2026-06-30"),
        ("2026-07-01", "2026-12-18"),
    ]

    payload = {
        "note": "後續濾網門檻來自 Train 診斷，不是第一輪事先登記候選。",
        "train_depth_q75": depth_q75,
        "train_bounce_q75": bounce_q75,
        "variants": {},
    }
    for name, df in variants.items():
        tr = slice_df(df, "2024-01-02", TRAIN_END)
        te = slice_df(df, TEST_START, TEST_END)
        months = df.copy()
        months["month"] = months["entry_time"].dt.strftime("%Y-%m")
        month_sum = months.groupby("month")["net_pct"].sum()
        capped = cap_first(df, 10)
        payload["variants"][name] = {
            "full_net": stats(df, "net_pct"),
            "full_gross": stats(df, "gross_pct"),
            "train_net": stats(tr, "net_pct"),
            "test_net": stats(te, "net_pct"),
            "test_gross": stats(te, "gross_pct"),
            "exclude_top5_days": exclude_top_days(df),
            "exclude_top5_days_test": exclude_top_days(te),
            "equity_1pct": equity_1pct(df),
            "max_concurrent": max_concurrent(df),
            "max10_first_code": stats(capped, "net_pct"),
            "months_positive": int((month_sum > 0).sum()),
            "months": int(len(month_sum)),
            "n_symbols": int(df["code"].nunique()) if len(df) else 0,
            "n_days": int(df["day"].nunique()) if len(df) else 0,
            "walk_forward_test": [
                {"window": [a, b], "net": stats(slice_df(df, a, b), "net_pct")} for a, b in windows
            ],
        }
        if name == "idx_bounce5":
            df.to_csv(OUT / "trades_idx_bounce5.csv", index=False)

    plot_equity(
        {
            "原版淨報酬": variants["original"],
            "加權>MA20": variants["idx_ma20"],
            "加權>MA20 且彈幅≥5%": variants["idx_bounce5"],
        },
        FIG / "equity_followup.png",
        "全樣本淨報酬：原版 vs 大盤濾網 vs 後續觀察版",
    )
    plot_equity(
        {
            "原版淨報酬": slice_df(variants["original"], TEST_START, TEST_END),
            "加權>MA20": slice_df(variants["idx_ma20"], TEST_START, TEST_END),
            "加權>MA20 且彈幅≥5%": slice_df(variants["idx_bounce5"], TEST_START, TEST_END),
        },
        FIG / "equity_followup_test.png",
        "樣本外淨報酬對照",
    )

    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o

    (OUT / "followup.json").write_text(json.dumps(conv(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print("depth_q75", depth_q75, "bounce_q75", bounce_q75)
    for name, rec in payload["variants"].items():
        tn, te = rec["train_net"], rec["test_net"]
        print(
            f"{name:16s} train n={tn['count']:4d} avg={tn['avg']*100:+.3f}% | "
            f"test n={te['count']:4d} avg={te['avg']*100:+.3f}% pf={te['pf']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
