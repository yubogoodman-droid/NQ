#!/usr/bin/env python3
"""補上顯著性、Walk-Forward 合計與近期失效檢查。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import summarize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def t_stat(series: pd.Series) -> dict:
    r = series.astype(float).to_numpy()
    if len(r) < 3:
        return {"n": int(len(r)), "t": None, "std": None}
    std = float(r.std(ddof=1))
    t = None if std == 0 else float(r.mean() / (std / np.sqrt(len(r))))
    return {"n": int(len(r)), "mean": float(r.mean()), "std": std, "t": t}


def bootstrap_mean(series: pd.Series, n: int = 5000, seed: int = 7) -> dict:
    r = series.astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(r, size=len(r), replace=True).mean() for _ in range(n)])
    return {
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "p_mean_le_0": float(np.mean(boots <= 0)),
    }


def slice_window(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    ts = pd.to_datetime(df["signal_time"])
    return df[(ts.dt.date >= pd.Timestamp(start).date()) & (ts.dt.date <= pd.Timestamp(end).date())]


def main() -> int:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    orig = pd.read_csv(RESULTS / "trades_original.csv")
    opt = pd.read_csv(RESULTS / "trades_optimized.csv")
    wf_parts = []
    orig_parts = []
    for win in summary["walk_forward"]:
        picked = pd.read_csv(RESULTS / f"trades_{win['picked']}.csv")
        wf_parts.append(slice_window(picked, win["test_start"], win["test_end"]))
        orig_parts.append(slice_window(orig, win["test_start"], win["test_end"]))
    wf = pd.concat(wf_parts, ignore_index=True)
    wf_orig = pd.concat(orig_parts, ignore_index=True)
    extra = {
        "original_t": t_stat(orig["net"]),
        "original_test_t": t_stat(orig.loc[orig["split"] == "test", "net"]),
        "optimized_t": t_stat(opt["net"]),
        "optimized_train_t": t_stat(opt.loc[opt["split"] == "train", "net"]),
        "optimized_test_t": t_stat(opt.loc[opt["split"] == "test", "net"]),
        "optimized_train_bootstrap": bootstrap_mean(opt.loc[opt["split"] == "train", "net"]),
        "optimized_test_bootstrap": bootstrap_mean(opt.loc[opt["split"] == "test", "net"]),
        "walk_forward_pooled_picked": summarize(wf),
        "walk_forward_pooled_original": summarize(wf_orig),
        "optimized_2026_04_06": summarize(opt[opt["month"].isin(["2026-04", "2026-05", "2026-06"])]),
        "optimized_2026_07_12": summarize(opt[opt["month"] >= "2026-07"]),
        "original_2026_11_12": summarize(orig[orig["month"].isin(["2026-11", "2026-12"])]),
        "optimized_2026_11_12": summarize(opt[opt["month"].isin(["2026-11", "2026-12"])]),
        "original_max_trades_per_day": int(orig.groupby(pd.to_datetime(orig["signal_time"]).dt.date).size().max()),
        "optimized_max_trades_per_day": int(opt.groupby(pd.to_datetime(opt["signal_time"]).dt.date).size().max()),
        "missing_yahoo_symbols": ["5371.TWO", "2888.TW", "2809.TW", "2867.TW"],
    }
    summary["extra"] = extra
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "extra_stats.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(extra, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
