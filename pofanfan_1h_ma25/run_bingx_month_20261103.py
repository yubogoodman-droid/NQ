#!/usr/bin/env python3
"""BingX 股票永續 v11 回測。只讀公開 K 線、只寫報告，不下單。

預設區間是 2026-11-03 ～ 2026-12-02（台北時間）。
三個月：python3 run_bingx_month_20261103.py --start 2026-09-03 --end 2026-12-03 --out docs/pofanfan-1h-ma25-20260903 --days 130 --label 三個月
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(HERE))

import bingx_fapi  # noqa: E402
import binance_1h_ma25_reclaim as m  # noqa: E402

m.get_json = bingx_fapi.get_json
m._REST_BANNED = False
m._fetch_klines_vision = lambda *a, **k: m._klines_to_df([])
m.BASE = bingx_fapi.BASE
m.M5_ARM_R = 1.2

TPE = ZoneInfo("Asia/Taipei")
START = datetime(2026, 11, 3, 0, 0, tzinfo=TPE)
END = datetime(2026, 12, 3, 0, 0, tzinfo=TPE)  # 含 12-02 全天，不含 12-03
OUT = REPO / "docs" / "pofanfan-1h-ma25-20261103"
HIST_DAYS = 70
LABEL = "一個月"
REASON_ZH = {
    "timeout": "24小時出場",
    "stop": "收盤跌破破底",
    "lost_ma25": "連5根掉MA25",
    "m5_neck": "5分M頭破頸",
    "m5_m": "5分M頭",
    "target": "停利",
    "open": "未平倉（現價）",
}

# 與 watch_1h_ma25_stock_entry_tg.py / run_bingx_stocks_opt.py 的 v11 相同
DETECT_KW = dict(
    min_bars_below=8,
    max_bars_below=36,
    min_depth_pct=0.018,
    min_impulse_pct=0.0,
    min_undercut_pct=0.014,
    min_flush_atr=0.0,
    target_r=2.0,
    max_retest_wait=18,
    retest_tag_pct=0.003,
    retest_tag_atr=0.4,
    max_ma_drift_pct=1.5,
    min_ribbon_atr=0.50,
    ma200_near_pct=-2.5,
    min_ma_cluster_atr=1.0,
    min_break_vol=0.8,
    min_mid_ma_atr=0.50,
    require_h4_ma25=True,
    h4_ma25_tol_pct=2.0,
    max_prior_spike_pct=0.15,
    prior_spike_bars=24,
    min_reclaim_entry_bars=2,
    min_decline_pct=0.035,
    max_flat_bars=2,
    max_reclaim_entry_bars=9,
    h4_max_ma_drop_pct=6.0,
    h4_drop_ma=120,
    h4_drop_bars=24,
    max_entry_ext_atr=2.0,
    max_overhead_knot_atr=1.5,
    min_entry_vol=0.15,
    require_ma7_above_ma14=True,
    h4_ma60_max_rise_pct=0.0,
    min_entry_rng_pct=0.45,
    min_overhead_ma_atr=0.25,
    exclude_weekend=True,
)


def _fmt(ts) -> str:
    t = ts.tz_convert(TPE) if getattr(ts, "tzinfo", None) else ts
    return t.strftime("%Y-%m-%d %H:%M")


def detect_symbol(sym: str) -> dict:
    try:
        df = m.fetch_klines(sym, days=HIST_DAYS)
    except Exception as exc:  # noqa: BLE001
        return {"sym": sym, "err": str(exc)[:140], "n": 0}
    if df is None or len(df) < 220:
        return {"sym": sym, "err": f"bars={0 if df is None else len(df)}", "n": 0}
    sigs = m.detect_signals(df, **DETECT_KW)
    n = sum(1 for s in sigs if START <= df.index[s.entry_idx] < END)
    return {
        "sym": sym,
        "err": "",
        "n": n,
        "last": df.index[-1].isoformat(),
        "first": df.index[0].isoformat(),
    }


def realized_r(trade: m.TradeResult) -> float:
    risk = float(trade.entry_price) - float(trade.stop_price)
    if risk <= 0:
        return 0.0
    return (float(trade.exit_price) - float(trade.entry_price)) / risk


def additive_dd(pnls: list[float]) -> float:
    """固定口數、依出場順序把價格報酬累加，回撤單位是百分點。"""
    eq = peak = max_dd = 0.0
    for p in pnls:
        eq += p
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
    return max_dd


def compound_path(hits: list[m.Hit], lev: float = 1.0) -> tuple[float, float, int]:
    taken = m.one_at_a_time_path(hits, start=100.0, lev=lev)
    if not taken:
        return 100.0, 0.0, 0
    return float(taken[-1]["after"]), float(taken[0]["max_dd"]) * 100.0, len(taken)


def simulate_symbol(sym: str) -> list[dict]:
    df = m.fetch_klines(sym, days=HIST_DAYS)
    sigs = m.detect_signals(df, **DETECT_KW)
    in_window = [s for s in sigs if START <= df.index[s.entry_idx] < END]
    if not in_window:
        return []
    earliest = min(df.index[s.entry_idx] for s in in_window)
    m5_days = max(8, int((datetime.now(TPE) - earliest).total_seconds() / 86400) + 3)
    df5 = m.fetch_klines(sym, interval="5m", days=m5_days)
    trades = m.simulate(
        df, sigs, df_5m=df5, m5_exit=True, max_hold=24, lose_ma_closes=5, m5_arm_r=1.2
    )
    rows = []
    for t in trades:
        et = df.index[t.entry_idx]
        if not (START <= et < END):
            continue
        xt = t.exit_ts_5m if t.exit_ts_5m is not None else df.index[t.exit_idx]
        still = (
            t.exit_reason == "timeout"
            and t.exit_idx == len(df) - 1
            and (t.exit_idx - t.entry_idx) < 24
        )
        if still:
            t.exit_reason = "open"
        rows.append({
            "sym": sym,
            "df": df,
            "trade": t,
            "et": et,
            "xt": xt,
            "open": still,
            "pnl": float(t.pnl_pct),
            "r": realized_r(t),
        })
    return rows


def write_report(rows: list[dict], meta: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    img_dir = OUT / "img"
    img_dir.mkdir(exist_ok=True)
    closed = [r for r in rows if not r["open"]]
    opened = [r for r in rows if r["open"]]
    pnls = [r["pnl"] for r in closed]
    rs = [r["r"] for r in closed]
    n = len(closed)
    wins = sum(1 for p in pnls if p > 0)
    win_rate = 100.0 * wins / n if n else 0.0
    total = float(sum(pnls)) if pnls else 0.0
    total_r = float(sum(rs)) if rs else 0.0
    avg = total / n if n else 0.0
    worst = min(pnls) if pnls else 0.0
    # 回撤用出場時間排序的固定口數累加，以及一次一單全倉複利
    by_exit = sorted(closed, key=lambda r: (r["xt"], r["sym"]))
    dd_pts = additive_dd([r["pnl"] for r in by_exit])
    hits = [m.Hit(r["sym"], r["df"], r["trade"]) for r in closed]
    final_1x, dd_1x, n_seq = compound_path(hits, lev=1.0)
    by_reason: dict[str, list[float]] = {}
    for r in closed:
        by_reason.setdefault(r["trade"].exit_reason, []).append(r["pnl"])

    loss_bits = []
    for reason, vals in sorted(by_reason.items(), key=lambda kv: sum(kv[1])):
        loss_bits.append(
            f"{REASON_ZH.get(reason, reason)} {len(vals)} 筆、合計 {sum(vals):+.2f}%"
        )
    losers = sorted(closed, key=lambda r: r["pnl"])[:3]
    loser_txt = "、".join(
        f"{r['sym'].replace('USDT','')} {r['pnl']:+.2f}%（{REASON_ZH.get(r['trade'].exit_reason, r['trade'].exit_reason)}）"
        for r in losers if r["pnl"] < 0
    )
    if n == 0:
        conclusion = "這個月沒有符合 v11 的進場。"
    else:
        conclusion = (
            f"已平倉合計 {total:+.2f}%、{total_r:+.2f}R，勝率 {win_rate:.1f}%。"
            f"主要虧損來自{loser_txt or '停損單'}。"
        )

    # charts + csv
    fields = [
        "n", "symbol", "side", "entry_tpe", "exit_tpe", "entry", "exit", "stop",
        "pnl_pct", "r_mult", "reason", "open", "quality", "bars_below", "depth_pct",
    ]
    csv_path = OUT / "trades.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(rows, 1):
            t = r["trade"]
            w.writerow({
                "n": i,
                "symbol": r["sym"],
                "side": "做多",
                "entry_tpe": _fmt(r["et"]),
                "exit_tpe": _fmt(r["xt"]),
                "entry": t.entry_price,
                "exit": t.exit_price,
                "stop": t.stop_price,
                "pnl_pct": round(r["pnl"], 4),
                "r_mult": round(r["r"], 3),
                "reason": t.exit_reason,
                "open": int(r["open"]),
                "quality": t.quality,
                "bars_below": t.signal.bars_below,
                "depth_pct": round(float(t.signal.depth_pct) * 100, 2),
            })
            extra = "持倉中" if r["open"] else ""
            m.draw_trade_png(
                r["df"], t, img_dir / f"{i:02d}_{r['sym']}_{r['et'].strftime('%m%d_%H%M')}.png",
                i, title_extra=f"{r['sym']} {extra}".strip(),
            )

    lines = []
    lines.append(f"# 破底翻 1H MA25 v11 回測（{START.strftime('%Y-%m-%d')} ～ {(END - timedelta(days=1)).strftime('%Y-%m-%d')}，台北時間）")
    lines.append("")
    lines.append("只讀 BingX 公開 K 線，沒有下單。標的是 BingX 美股永續（`NCSK*`），不是台股現股，所以不套 09:00–13:30。策略本身已排除週末進場（週六 08:00 至週一 08:00，台北時間）。")
    lines.append("")
    lines.append(
        f"資料：BingX Swap V2 1 小時 K 線，掃描目前仍在交易的 {meta['scanned']} 檔、"
        f"歷史不足略過 {meta['short']} 檔、抓取失敗 {meta['failed']} 檔。"
        f"K 線實際收到 **{meta['last_bar']}**（台北時間）。"
        f"進場只統計 {START.strftime('%Y-%m-%d %H:%M')}（含）到 {END.strftime('%Y-%m-%d %H:%M')}（不含）。"
        f"其中 {meta.get('listed_after', 0)} 檔在區間開始後才有足夠 K 線。"
    )
    lines.append("")
    lines.append(
        "資料缺口：2026-11-27 回測時還有一筆 `SKHYUSDT`（11-19 13:00 進場、11-20 04:00 收盤跌破破底，約 −5.77%）。"
        "12 月 3 日 BingX 合約清單已沒有這個代碼，K 線接口回 `not exist`，所以這次無法重算，沒有放進清單。"
    )
    lines.append("")
    lines.append("## 1. 觸發規則")
    lines.append("")
    lines.append("- 時間框架：進場與停損用 1 小時 K；停利用 5 分鐘 K 的 M 頭。對照圖另附 4 小時 K。")
    lines.append("- 標的：BingX 狀態正常的 `NCSK*` 股票永續，排除反向 ETF（SQQQ、SOXS、SKDD、TBT、TZA、NVD）與 UVXY。只做多。")
    lines.append("- 進場：1 小時收盤跌破 MA25，在均線下連續 8～36 根，這段做出新低（深度 ≥ 1.8%、比前低再低 ≥ 1.4%、破底前 24 根跌幅 ≥ 3.5%）。之後收盤站回 MA25，第 2～9 根內第一次回測吻到 MA25（距離 ≤ 0.3% 或 ≤ 0.4 ATR），收紅、收盤仍在 MA25 上且高於破底低點。進場價是該根收盤。")
    lines.append("- 進場過濾：破底低點低於 1 小時 MA200 至少 2.5%；4 小時收盤不低於 4 小時 MA25 超過 2%，且 4 小時 MA120 近 24 根跌幅不超過 6%；4 小時 MA60 近 12 根斜率 ≤ 0%；破底前 24 根暴衝不超過 15%；進場前 24 根一字線最多 2 根；進場量 ≥ 前 20 根均量的 0.15 倍；破底量 ≥ 前 20 根均量的 0.8 倍；1 小時 MA7 > MA14；回測棒振幅 ≥ 0.45%；收盤離 MA25 不超過 2 ATR；上方 MA60/99/120 若擠在 1.5 ATR 內則不做；距離上方最近的 MA60/99/120/200 至少 0.25 ATR；週末不進場。")
    lines.append("- 停損：1 小時收盤跌破破底低點（下影線刺破不算），以該根收盤價出場。")
    lines.append("- 提早停損：進場後連續 5 根 1 小時收盤掉回 MA25 下方，以第 5 根收盤出場。")
    lines.append("- 停利：任一根 1 小時收盤到達進場價 + 1.2R 後，下一小時起看 5 分鐘 M 頭；5 分鐘收盤跌破頸線至少 1%，以該根 5 分鐘收盤出場。")
    lines.append("- 時間出場：以上都沒發生，進場滿 24 根 1 小時 K，以第 24 根收盤出場。")
    lines.append("")
    lines.append("## 2. 結果")
    lines.append("")
    lines.append(f"已平倉 **{n}** 筆（另有未平倉 {len(opened)} 筆，不計入下面的勝率與總報酬）。勝率 **{win_rate:.1f}%**（{wins} 勝 {n - wins} 負）。各筆價格報酬加總 **{total:+.2f}%**，總 R **{total_r:+.2f}R**，平均每筆 **{avg:+.2f}%**。最大單筆虧損 **{worst:+.2f}%**。")
    lines.append("")
    lines.append(f"固定口數、依出場時間把價格報酬累加，最大回撤 **{dd_pts:.2f} 個百分點**。一次只做一單、獲利滾入下一筆（價格報酬、不加槓桿）做成 {n_seq} 筆，100 變成 **{final_1x:.2f}**，最大回撤 **{dd_1x:.2f}%**。")
    lines.append("")
    if loss_bits:
        lines.append("出場分布：" + "；".join(loss_bits) + "。")
        lines.append("")
    lines.append("| # | 標的 | 方向 | 進場（台北） | 出場（台北） | 進場價 | 出場價 | 停損價 | 出場 | 損益 | R |")
    lines.append("|---:|---|---|---|---|---:|---:|---:|---|---:|---:|")
    for i, r in enumerate(rows, 1):
        t = r["trade"]
        reason = REASON_ZH.get(t.exit_reason, t.exit_reason)
        lines.append(
            f"| {i} | {r['sym']} | 做多 | {_fmt(r['et'])} | {_fmt(r['xt'])} | {t.entry_price:.6g} | {t.exit_price:.6g} | {t.stop_price:.6g} | {reason} | {r['pnl']:+.2f}% | {r['r']:+.2f}R |"
        )
    lines.append("")
    lines.append("## 3. K 線圖")
    lines.append("")
    lines.append("每張圖上方是 1 小時 K（橘色圈進場、藍或紅圈出場），下方是 4 小時對照。未平倉的右圈標「現價」。")
    lines.append("")
    for p in sorted(img_dir.glob("*.png")):
        lines.append(f"![{p.stem}](img/{p.name})")
        lines.append("")
    lines.append("## 4. 結論")
    lines.append("")
    lines.append(conclusion)
    lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "window_tpe": f"{START.strftime('%Y-%m-%d %H:%M')} .. {(END - timedelta(seconds=1)).strftime('%Y-%m-%d %H:%M')}",
        "label": LABEL,
        "last_bar_tpe": meta["last_bar"],
        "scanned": meta["scanned"],
        "short": meta["short"],
        "failed": meta["failed"],
        "closed": n,
        "open": len(opened),
        "wins": wins,
        "win_rate_pct": round(win_rate, 2),
        "sum_pnl_pct": round(total, 4),
        "sum_r": round(total_r, 4),
        "avg_pnl_pct": round(avg, 4),
        "worst_pnl_pct": round(worst, 4),
        "additive_dd_pct_pts": round(dd_pts, 4),
        "one_at_a_time_final_100": round(final_1x, 2),
        "one_at_a_time_max_dd_pct": round(dd_1x, 2),
        "one_at_a_time_trades": n_seq,
        "by_reason": {k: {"n": len(v), "sum": round(float(sum(v)), 4)} for k, v in by_reason.items()},
        "orders_sent": 0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> int:
    global START, END, OUT, HIST_DAYS, LABEL
    p = argparse.ArgumentParser(description="BingX v11 回測，只讀 K 線，不下單")
    p.add_argument("--start", default="2026-11-03", help="進場起日（台北，含）")
    p.add_argument("--end", default="2026-12-03", help="進場迄日（台北，不含）")
    p.add_argument("--out", default="docs/pofanfan-1h-ma25-20261103")
    p.add_argument("--days", type=int, default=70, help="1h 回看天數，需蓋過均線暖機")
    p.add_argument("--label", default="一個月")
    args = p.parse_args()
    START = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=TPE)
    END = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=TPE)
    OUT = REPO / args.out
    HIST_DAYS = int(args.days)
    LABEL = args.label

    syms = [s for s in m.universe() if s not in m.INVERSE_SYMBOLS and s not in m.VOL_SYMBOLS]
    print(f"universe {len(syms)} window {START} .. {END} days={HIST_DAYS}", flush=True)
    cands: list[str] = []
    short = failed = listed_after = 0
    last_bar = ""
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(detect_symbol, s) for s in syms]
        for fut in as_completed(futs):
            done += 1
            r = fut.result()
            if r.get("err"):
                if str(r["err"]).startswith("bars="):
                    short += 1
                else:
                    failed += 1
            else:
                last_bar = max(last_bar, r.get("last") or "")
                first = r.get("first") or ""
                if first:
                    first_dt = datetime.fromisoformat(first)
                    if first_dt.tzinfo is None:
                        first_dt = first_dt.replace(tzinfo=TPE)
                    if first_dt > START:
                        listed_after += 1
                if r["n"]:
                    cands.append(r["sym"])
            if done % 60 == 0 or done == len(syms):
                print(f"detect {done}/{len(syms)} cands={len(cands)} short={short} failed={failed}", flush=True)
    print("candidates", sorted(cands), flush=True)
    rows: list[dict] = []
    sim_done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(simulate_symbol, sym): sym for sym in sorted(cands)}
        for fut in as_completed(futs):
            sym = futs[fut]
            sim_done += 1
            try:
                got = fut.result()
                rows.extend(got)
                print(f"sim {sim_done}/{len(cands)} {sym} +{len(got)}", flush=True)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"sim fail {sym}: {exc}", flush=True)
    rows.sort(key=lambda r: (r["et"], r["sym"]))
    last_txt = last_bar
    if last_bar:
        last_txt = datetime.fromisoformat(last_bar).astimezone(TPE).strftime("%Y-%m-%d %H:%M")
    write_report(rows, {
        "scanned": len(syms),
        "short": short,
        "failed": failed,
        "last_bar": last_txt,
        "listed_after": listed_after,
    })
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
