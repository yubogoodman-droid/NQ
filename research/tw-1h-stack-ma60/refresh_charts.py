#!/usr/bin/env python3
"""用既有逐筆結果重畫圖，不必重跑全部回測。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from metrics import summarize
from run_research import (
    CHARTS,
    RESULTS,
    diagnose,
    plot_buckets,
    plot_compare_bars,
    plot_equity,
    plot_monthly,
    plot_walk_forward,
)

ROOT = Path(__file__).resolve().parent


def main() -> int:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    orig = pd.read_csv(RESULTS / "trades_original.csv")
    opt = pd.read_csv(RESULTS / "trades_optimized.csv")
    orig_test = orig[orig["split"] == "test"]
    opt_test = opt[opt["split"] == "test"]
    diagnosis = diagnose(orig[orig["split"] == "train"])
    CHARTS.mkdir(parents=True, exist_ok=True)
    plot_equity({"原版全樣本": orig, "優化版全樣本": opt}, CHARTS / "equity_full.png", "全樣本累計淨報酬")
    plot_equity({"原版樣本外": orig_test, "優化版樣本外": opt_test}, CHARTS / "equity_oos.png", "樣本外累計淨報酬（2026）")
    plot_monthly(orig, CHARTS / "monthly_orig.png", "原版每月淨報酬合計")
    plot_monthly(opt, CHARTS / "monthly_opt.png", "優化版每月淨報酬合計")
    plot_buckets(diagnosis.get("hour") or [], CHARTS / "diag_hour.png", "樣本內：進場時段平均淨報酬")
    plot_buckets(diagnosis.get("ext") or [], CHARTS / "diag_ext.png", "樣本內：站上 MA60 乖離")
    plot_buckets(diagnosis.get("vol") or [], CHARTS / "diag_vol.png", "樣本內：量能倍數")
    plot_buckets(diagnosis.get("market") or [], CHARTS / "diag_market.png", "樣本內：加權是否站上 MA20")
    plot_compare_bars(summarize(orig_test), summarize(opt_test), CHARTS / "compare_oos.png")
    plot_walk_forward(summary["walk_forward"], CHARTS / "walk_forward.png")
    print("charts refreshed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
