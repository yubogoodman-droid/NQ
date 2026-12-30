#!/usr/bin/env python3
"""智原 3035 5 分 K MA60：原版回測、成本、樣本內外與泛化研究。純訊號，不下單。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tw_3035_5m_ma60.charts import (  # noqa: E402
    plot_candidates,
    plot_cost_waterfall,
    plot_drawdown,
    plot_equity,
    plot_forward,
    plot_hour,
    plot_mae_mfe,
    plot_peers,
    plot_price_signals,
    plot_trade_bars,
    plot_train_test,
    plot_walkforward,
)
from tw_3035_5m_ma60.config import (  # noqa: E402
    INDEX_SYMBOL,
    PEER_HOT,
    PEER_IC,
    SYMBOL,
    TEST_START,
    TRAIN_END,
    WF_STEP_DAYS,
    WF_TEST_DAYS,
    WF_TRAIN_DAYS,
)
from tw_3035_5m_ma60.costs import CONSERVATIVE, GROSS, RETAIL, ZERO_SLIP  # noqa: E402
from tw_3035_5m_ma60.data import (  # noqa: E402
    describe_bars,
    finmind_daily,
    finmind_trading_dates,
    load_symbol,
    save_meta,
)
from tw_3035_5m_ma60.engine import candidate_specs, event_study, original_spec, simulate  # noqa: E402
from tw_3035_5m_ma60.metrics import bootstrap_mean_ci, summarize_returns, trades_to_frame  # noqa: E402
from tw_3035_5m_ma60.report import write_html, write_markdown  # noqa: E402

OUT = ROOT / "docs" / "tw-3035-5m-ma60"
CHARTS = OUT / "charts"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float):
        if pd.isna(obj):
            return None
        return obj
    return obj


def slice_trades(trades: list[dict], start: str | None = None, end: str | None = None) -> list[dict]:
    out = []
    for t in trades:
        d = str(t["signal_time"])[:10]
        if start and d < start:
            continue
        if end and d > end:
            continue
        out.append(t)
    return out


def stats_block(trades: list[dict], key: str) -> dict:
    rets = [t[key] for t in trades]
    s = summarize_returns(rets)
    s["bootstrap"] = bootstrap_mean_ci(rets)
    return s


def eval_spec(df, spec, symbol, index_df, cost) -> list[dict]:
    return simulate(df, spec, symbol, cost=cost, index_df=index_df)


def candidate_table(df, index_df, symbol=SYMBOL) -> tuple[pd.DataFrame, dict]:
    rows = []
    store = {}
    for spec in candidate_specs():
        cons = eval_spec(df, spec, symbol, index_df, CONSERVATIVE)
        gross = eval_spec(df, spec, symbol, index_df, GROSS)
        retail = eval_spec(df, spec, symbol, index_df, RETAIL)
        store[spec.name] = {"spec": spec, "conservative": cons, "gross": gross, "retail": retail}
        tr = slice_trades(cons, end=TRAIN_END)
        te = slice_trades(cons, start=TEST_START)
        trg = slice_trades(gross, end=TRAIN_END)
        teg = slice_trades(gross, start=TEST_START)
        st_tr = summarize_returns([t["net_return"] for t in tr])
        st_te = summarize_returns([t["net_return"] for t in te])
        st_trg = summarize_returns([t["gross_return"] for t in trg])
        st_teg = summarize_returns([t["gross_return"] for t in teg])
        rows.append(
            {
                "name": spec.name,
                "notes": spec.notes,
                "tags": ",".join(spec.tags),
                "train_n": st_tr["n"],
                "test_n": st_te["n"],
                "full_n": len(cons),
                "train_net_avg": st_tr["avg"] if st_tr["avg"] is not None else 0.0,
                "test_net_avg": st_te["avg"] if st_te["avg"] is not None else 0.0,
                "train_net_sum": st_tr["sum"],
                "test_net_sum": st_te["sum"],
                "train_pf": st_tr["profit_factor"],
                "test_pf": st_te["profit_factor"],
                "train_win": st_tr["win_rate"],
                "test_win": st_te["win_rate"],
                "train_gross_avg": st_trg["avg"] if st_trg["avg"] is not None else 0.0,
                "test_gross_avg": st_teg["avg"] if st_teg["avg"] is not None else 0.0,
                "full_net_avg": summarize_returns([t["net_return"] for t in cons])["avg"] or 0.0,
                "full_gross_avg": summarize_returns([t["gross_return"] for t in gross])["avg"] or 0.0,
            }
        )
    table = pd.DataFrame(rows)
    return table, store


def pick_on_train(table: pd.DataFrame) -> dict:
    """只看樣本內。至少 6 筆，淨期望值最高；若全部 ≤0 則不採用優化。"""
    eligible = table[(table["train_n"] >= 6)].copy()
    if eligible.empty:
        return {
            "picked": None,
            "reason": "樣本內沒有任何候選達到 6 筆，無法可靠挑選。",
            "adopt": False,
        }
    eligible = eligible.sort_values(["train_net_avg", "train_pf", "train_n"], ascending=[False, False, False])
    best = eligible.iloc[0].to_dict()
    orig = table[table["name"] == "original_ma60_break"].iloc[0].to_dict()
    adopt = bool(best["train_net_avg"] > 0 and (best["train_pf"] or 0) > 1.05 and best["name"] != "original_ma60_break")
    if best["train_net_avg"] <= 0:
        reason = "樣本內所有足夠樣本的候選平均淨報酬都沒有穩定大於 0，不把任何優化版當成可交易規則。"
        adopt = False
    elif best["name"] == "original_ma60_break":
        reason = "樣本內最佳仍是原版還原規則。"
        adopt = False
    elif not adopt:
        reason = "樣本內最佳候選未同時滿足淨期望值 >0 且 Profit Factor >1.05。"
    else:
        reason = "依樣本內保守成本淨期望值挑選，尚未看樣本外。"
    return {"picked": best, "original_train": orig, "reason": reason, "adopt": adopt}


def walk_forward(df, index_df, table_specs) -> pd.DataFrame:
    days = sorted({d.isoformat() for d in df.index.date})
    # 去掉 MA60 尚未成熟的前幾日：仍保留，引擎自己會跳過無訊號
    rows = []
    start = 0
    while True:
        tr_a = start
        tr_b = start + WF_TRAIN_DAYS
        te_a = tr_b
        te_b = tr_b + WF_TEST_DAYS
        if te_a >= len(days):
            break
        te_b = min(te_b, len(days))
        if te_b - te_a < 5:
            break
        train_start, train_end = days[tr_a], days[tr_b - 1]
        test_start, test_end = days[te_a], days[te_b - 1]
        best_name = "original_ma60_break"
        best_avg = None
        best_n = 0
        scored = []
        for spec in table_specs:
            trades = slice_trades(eval_spec(df, spec, SYMBOL, index_df, CONSERVATIVE), train_start, train_end)
            st = summarize_returns([t["net_return"] for t in trades])
            scored.append((spec.name, st["n"], st["avg"] if st["avg"] is not None else -9))
            if st["n"] >= 4 and (best_avg is None or (st["avg"] or -9) > best_avg):
                best_avg = st["avg"]
                best_name = spec.name
                best_n = st["n"]
        spec_map = {s.name: s for s in table_specs}
        orig_te = slice_trades(eval_spec(df, spec_map["original_ma60_break"], SYMBOL, index_df, CONSERVATIVE), test_start, test_end)
        pick_te = slice_trades(eval_spec(df, spec_map[best_name], SYMBOL, index_df, CONSERVATIVE), test_start, test_end)
        rows.append(
            {
                "train_label": f"{train_start}~{train_end}",
                "test_label": f"{test_start}~{test_end}",
                "picked": best_name,
                "train_n": best_n,
                "train_net_avg": best_avg,
                "orig_test_n": len(orig_te),
                "pick_test_n": len(pick_te),
                "orig_test_net_avg": summarize_returns([t["net_return"] for t in orig_te])["avg"],
                "pick_test_net_avg": summarize_returns([t["net_return"] for t in pick_te])["avg"],
                "orig_test_net_sum": summarize_returns([t["net_return"] for t in orig_te])["sum"],
                "pick_test_net_sum": summarize_returns([t["net_return"] for t in pick_te])["sum"],
            }
        )
        start += WF_STEP_DAYS
        if start + WF_TRAIN_DAYS >= len(days):
            break
    return pd.DataFrame(rows)


def peer_eval(picked_name: str, refresh: bool) -> pd.DataFrame:
    specs = {s.name: s for s in candidate_specs()}
    orig = specs["original_ma60_break"]
    opt = specs.get(picked_name, orig)
    index_df = load_symbol(INDEX_SYMBOL, refresh=refresh)
    rows = []
    universe = PEER_IC + PEER_HOT
    for symbol, name in universe:
        try:
            df = load_symbol(symbol, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            rows.append({"symbol": symbol, "name": name, "error": str(exc)})
            continue
        o_tr = eval_spec(df, orig, symbol, index_df, CONSERVATIVE)
        p_tr = eval_spec(df, opt, symbol, index_df, CONSERVATIVE)
        o_g = eval_spec(df, orig, symbol, index_df, GROSS)
        so = summarize_returns([t["net_return"] for t in o_tr])
        sp = summarize_returns([t["net_return"] for t in p_tr])
        sg = summarize_returns([t["gross_return"] for t in o_g])
        rows.append(
            {
                "symbol": symbol,
                "name": name,
                "group": "IC設計/高波動半導體" if (symbol, name) in PEER_IC else "大型熱門/ETF",
                "bars": int(len(df)),
                "days": int(pd.Index(df.index.date).nunique()),
                "orig_n": so["n"],
                "orig_win": so["win_rate"],
                "orig_gross_avg": sg["avg"],
                "orig_net_avg": so["avg"] if so["avg"] is not None else 0.0,
                "orig_net_sum": so["sum"],
                "orig_pf": so["profit_factor"],
                "orig_mdd": so["mdd"],
                "opt_n": sp["n"],
                "opt_win": sp["win_rate"],
                "opt_net_avg": sp["avg"] if sp["avg"] is not None else 0.0,
                "opt_net_sum": sp["sum"],
                "opt_pf": sp["profit_factor"],
                "error": None,
            }
        )
    return pd.DataFrame(rows)


def loss_diagnosis(events: pd.DataFrame, trades: pd.DataFrame) -> dict:
    out = {}
    if events is None or events.empty:
        return {"note": "無訊號"}
    out["n_signals"] = int(len(events))
    out["fail_within_3_rate"] = float(events["fail_within_3"].mean())
    out["median_bars_to_ma60_loss"] = float(events["bars_to_ma60_loss"].median()) if events["bars_to_ma60_loss"].notna().any() else None
    out["mean_fwd_eod"] = float(events["fwd_eod"].mean())
    out["mean_fwd_12"] = float(events["fwd_12"].dropna().mean()) if events["fwd_12"].notna().any() else None
    out["mean_mae_12"] = float(events["mae_12"].dropna().mean()) if events["mae_12"].notna().any() else None
    out["mean_mfe_12"] = float(events["mfe_12"].dropna().mean()) if events["mfe_12"].notna().any() else None
    if trades is not None and not trades.empty:
        wins = trades[trades["net_return"] > 0]
        loss = trades[trades["net_return"] <= 0]
        out["n_trades"] = int(len(trades))
        out["overnight_share"] = float((~trades["same_day"]).mean())
        out["same_day_net_avg"] = float(trades.loc[trades["same_day"], "net_return"].mean()) if trades["same_day"].any() else None
        out["overnight_net_avg"] = float(trades.loc[~trades["same_day"], "net_return"].mean()) if (~trades["same_day"]).any() else None
        out["top3_gross_sum"] = float(trades["gross_return"].nlargest(3).sum())
        out["gross_sum"] = float(trades["gross_return"].sum())
        out["loser_median_break"] = float(loss["break_pct"].median()) if len(loss) else None
        out["winner_median_break"] = float(wins["break_pct"].median()) if len(wins) else None
        out["loser_median_slope"] = float(loss["ma60_slope6_pct"].median()) if len(loss) else None
        out["winner_median_slope"] = float(wins["ma60_slope6_pct"].median()) if len(wins) else None
        out["median_hold_bars"] = float(trades["bars_held"].median())
        by_hour = trades.groupby("hour")["net_return"].agg(["count", "mean"]).reset_index()
        out["by_hour"] = by_hour.to_dict(orient="records")
        reasons = trades["reason"].value_counts().to_dict()
        out["exit_reasons"] = reasons
    return out


def crosscheck_finmind(df: pd.DataFrame) -> dict:
    start = str(df.index[0].date())
    end = str(df.index[-1].date())
    try:
        daily = finmind_daily("3035", start, end)
        dates = finmind_trading_dates(start, end)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    y_last = df.groupby(df.index.date)["Close"].last()
    mismatches = []
    if not daily.empty:
        for _, row in daily.iterrows():
            d = row["date"].date()
            if d in y_last.index:
                diff = float(row["close"]) - float(y_last.loc[d])
                if abs(diff) >= 0.5:
                    mismatches.append({"date": str(d), "finmind_close": float(row["close"]), "yahoo_5m_last": float(y_last.loc[d]), "diff": diff})
    y_days = {str(d) for d in df.index.date}
    missing_days = [d for d in dates if d not in y_days]
    extra_days = [d for d in sorted(y_days) if d not in set(dates)]
    return {
        "ok": True,
        "finmind_days": len(dates),
        "yahoo_days": len(y_days),
        "missing_in_yahoo": missing_days,
        "extra_in_yahoo": extra_days,
        "close_mismatch_ge_0_5": mismatches,
        "note": "Yahoo 5 分 K 多數交易日缺少 13:25–13:30 收盤集合競價，最後一根常為 13:20，故與 FinMind 日收盤常有 0.5～1.5 元差距。",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="重新下載 Yahoo 資料")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    df = load_symbol(SYMBOL, refresh=args.refresh)
    index_df = load_symbol(INDEX_SYMBOL, refresh=args.refresh)
    meta = describe_bars(df)
    meta["symbol"] = SYMBOL
    meta["index_bars"] = describe_bars(index_df)
    save_meta(OUT / "data_meta.json", meta)

    events = event_study(df)
    events.to_csv(OUT / "signals_original.csv", index=False)

    table, store = candidate_table(df, index_df)
    table.to_csv(OUT / "candidates.csv", index=False)
    pick = pick_on_train(table)
    picked_name = pick["picked"]["name"] if pick.get("picked") else "original_ma60_break"
    # 即使不採用，仍把樣本內最佳候選拿來做對照，但報告必須寫明未通過採用門檻
    compare_name = picked_name

    orig_cons = store["original_ma60_break"]["conservative"]
    orig_gross = store["original_ma60_break"]["gross"]
    orig_retail = store["original_ma60_break"]["retail"]
    orig_fee = eval_spec(df, original_spec(), SYMBOL, index_df, ZERO_SLIP)
    opt_cons = store[compare_name]["conservative"]
    opt_gross = store[compare_name]["gross"]

    orig_df = trades_to_frame(orig_cons)
    opt_df = trades_to_frame(opt_cons)
    orig_df.to_csv(OUT / "trades_original.csv", index=False)
    opt_df.to_csv(OUT / "trades_optimized.csv", index=False)

    wf = walk_forward(df, index_df, candidate_specs())
    wf.to_csv(OUT / "walkforward.csv", index=False)

    peers = peer_eval(compare_name, refresh=args.refresh)
    peers.to_csv(OUT / "peers.csv", index=False)

    diagnosis = loss_diagnosis(events, orig_df)
    finmind = crosscheck_finmind(df)

    results = {
        "meta": meta,
        "finmind_crosscheck": finmind,
        "train_end": TRAIN_END,
        "test_start": TEST_START,
        "original": {
            "gross": stats_block(orig_gross, "gross_return"),
            "conservative": stats_block(orig_cons, "net_return"),
            "retail": stats_block(orig_retail, "net_return"),
            "fee_tax_only": stats_block(orig_fee, "net_return"),
            "train_conservative": stats_block(slice_trades(orig_cons, end=TRAIN_END), "net_return"),
            "test_conservative": stats_block(slice_trades(orig_cons, start=TEST_START), "net_return"),
            "train_gross": stats_block(slice_trades(orig_gross, end=TRAIN_END), "gross_return"),
            "test_gross": stats_block(slice_trades(orig_gross, start=TEST_START), "gross_return"),
        },
        "event_study": {
            "n": int(len(events)),
            "fwd_1_mean": float(events["fwd_1"].dropna().mean()) if len(events) else None,
            "fwd_6_mean": float(events["fwd_6"].dropna().mean()) if len(events) else None,
            "fwd_12_mean": float(events["fwd_12"].dropna().mean()) if len(events) else None,
            "fwd_eod_mean": float(events["fwd_eod"].mean()) if len(events) else None,
            "fwd_nd_close_mean": float(events["fwd_nd_close"].dropna().mean()) if len(events) else None,
            "fail_within_3_rate": float(events["fail_within_3"].mean()) if len(events) else None,
        },
        "pick": pick,
        "compare_name": compare_name,
        "optimized": {
            "name": compare_name,
            "gross": stats_block(opt_gross, "gross_return"),
            "conservative": stats_block(opt_cons, "net_return"),
            "train_conservative": stats_block(slice_trades(opt_cons, end=TRAIN_END), "net_return"),
            "test_conservative": stats_block(slice_trades(opt_cons, start=TEST_START), "net_return"),
            "train_gross": stats_block(slice_trades(opt_gross, end=TRAIN_END), "gross_return"),
            "test_gross": stats_block(slice_trades(opt_gross, start=TEST_START), "gross_return"),
        },
        "walkforward": wf.to_dict(orient="records"),
        "peers": peers.to_dict(orient="records"),
        "diagnosis": diagnosis,
        "candidates": table.to_dict(orient="records"),
        "cost_assumptions": {
            "conservative": "手續費 0.1425% 無折讓、股票當沖稅 0.15%、隔日沖稅 0.3%、ETF 稅 0.1%、買賣各 1 檔滑價",
            "retail": "手續費 6 折、稅同上、買賣各 0.5 檔滑價",
            "gross": "不計成本",
        },
        "disclaimer": "純訊號研究，不含自動下單。原 watcher 只有進場通知，沒有出場規則；完整績效必須加上還原出場假設。",
    }
    (OUT / "results.json").write_text(json.dumps(_jsonable(results), ensure_ascii=False, indent=2), encoding="utf-8")

    plot_price_signals(df, events, CHARTS / "price_signals.png")
    plot_equity(orig_df, opt_df, CHARTS / "equity_original_vs_opt.png", "原版 vs 樣本內選出規則：毛／淨權益")
    plot_drawdown(orig_df, opt_df, CHARTS / "drawdown.png")
    plot_trade_bars(orig_df, opt_df, CHARTS / "trade_bars.png")
    plot_forward(events, CHARTS / "forward_returns.png")
    plot_hour(events, orig_df, CHARTS / "hour_breakdown.png")
    plot_mae_mfe(events, CHARTS / "mae_mfe.png")
    plot_candidates(table, CHARTS / "candidates_train.png")
    plot_train_test(table, CHARTS / "train_vs_test.png")
    plot_peers(peers.dropna(subset=["orig_net_avg"]), CHARTS / "peers.png")
    plot_walkforward(wf, CHARTS / "walkforward.png")
    plot_cost_waterfall(orig_df, CHARTS / "cost_waterfall.png")

    write_markdown(results, events, orig_df, opt_df, table, wf, peers, OUT / "REPORT.md")
    write_html(results, OUT / "index.html")
    print("wrote", OUT)
    print("original conservative", results["original"]["conservative"])
    print("pick", pick)
    print("optimized test", results["optimized"]["test_conservative"])


if __name__ == "__main__":
    main()
