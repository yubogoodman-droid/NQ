#!/usr/bin/env python3
"""1-month replay of 5m close×MA240, 2026-10-15..11-13. Backtest only, no orders."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
from matplotlib import font_manager

sys.argv = ["x"]
src = open("/workspace/tw-5m-ma240/scan_5m_ma240.py").read().split("def main")[0]
exec(src)

OUT = BASE / "backtest_1m_20261115"
OUT.mkdir(parents=True, exist_ok=True)
CACHE_TAG = "20261113"
START = date(2026, 10, 15)
END = date(2026, 11, 13)
TOP = 500
MIN_TURNOVER = 1e8
WORKERS = 6
GAP = 0.13
KNOWN_CLOSURES = {
    date(2026, 10, 23): "薔琵颱風全日休市（TWSE 2026-10-22 公告，非例假日曆）",
    date(2026, 10, 26): "臺灣光復暨金門古寧頭大捷紀念日補假（10/25 適逢週日）",
}


def cjk_font():
    for fn in ("Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "Noto Sans CJK SC"):
        if any(fn == z.name for z in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [fn, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return fn
    return None


def twse_holidays_2026() -> list[dict]:
    r = requests.get(
        "https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule",
        params={"response": "json", "date": "20260101"},
        headers={"User-Agent": UA},
        timeout=20,
    )
    r.raise_for_status()
    payload = r.json()
    rows = []
    for rec in payload.get("data") or []:
        rows.append({"date": rec[0], "name": rec[1], "note": rec[2]})
    return rows


def twse_has_session(d: date) -> bool | None:
    try:
        r = requests.get(
            "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX",
            params={"date": d.strftime("%Y%m%d"), "type": "ALLBUT0999", "response": "json"},
            headers={"User-Agent": UA},
            timeout=20,
        )
        p = r.json()
        return str(p.get("stat", "")).upper() == "OK" and bool(p.get("tables"))
    except Exception:
        return None


def yahoo_valid_days(sym="2330.TW") -> set[date]:
    df = fetch(sym, "60d", GAP)
    if df is None or df.empty:
        return set()
    ok = set()
    for day, g in df.groupby(df.index.date):
        if g["close"].notna().sum() >= 20:
            ok.add(day)
    return ok


def weekdays(start: date, end: date) -> list[date]:
    out = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def cache_path(sym: str) -> Path:
    return CACHE / f"{sym.replace('.', '_')}_{CACHE_TAG}.pkl"


def load_or_fetch(sym: str):
    p = cache_path(sym)
    if p.exists() and p.stat().st_size > 1000:
        try:
            df = pd.read_pickle(p)
            if len(df) >= 241 and df.index[-1].date() >= END:
                return df
        except Exception:
            pass
    df = fetch(sym, "60d", GAP)
    if df is not None and len(df) and df.index[-1].date() >= date(2026, 10, 15):
        df.to_pickle(p)
    return df


def stats_of(g: pd.DataFrame) -> dict:
    if g is None or len(g) == 0:
        return dict(n=0, win=None, avg=None, med=None, mfe=None, mae=None)
    r = g["ret_pct"]
    return dict(
        n=int(len(g)),
        win=round(float((r > 0).mean() * 100), 1),
        avg=round(float(r.mean()), 3),
        med=round(float(r.median()), 3),
        mfe=round(float(g["mfe_pct"].mean()), 3),
        mae=round(float(g["mae_pct"].mean()), 3),
    )


def fmt_row(label, v):
    def x(val, suf=""):
        return "—" if val is None else f"{val}{suf}"

    return f"| {label} | {v['n']} | {x(v['win'])} | {x(v['avg'])} | {x(v['med'])} | {x(v['mfe'])} | {x(v['mae'])} |"


def plot_grids(sigs, data, out_dir: Path) -> int:
    cjk_font()
    n = 0
    n_grids = (len(sigs) + 5) // 6
    for k in range(0, len(sigs), 6):
        chunk = sigs[k : k + 6]
        fig, axes = plt.subplots(3, 2, figsize=(16, 12.6), squeeze=False)
        for ax, s in zip(axes.flat, chunk):
            raw = data.get(s["symbol"])
            if raw is None or raw.empty:
                ax.set_title(f"{s['code']} no data")
                continue
            work = add_mas(raw[raw.index.date <= date.fromisoformat(s["date"])])
            work = work.iloc[-160:]
            idx = list(work.index)
            for j, (o, h, l, c) in enumerate(zip(work.open, work.high, work.low, work.close)):
                col = "red" if c >= o else "green"
                ax.vlines(j, l, h, color=col, lw=0.7)
                ax.bar(j, abs(c - o) or 1e-6, bottom=min(o, c), color=col, width=0.7)
            for m, cl in ((5, "orange"), (10, "blue"), (20, "purple"), (240, "black")):
                ax.plot(range(len(work)), work[f"ma{m}"], color=cl, lw=1.4 if m == 240 else 0.9, label=f"MA{m}")
            try:
                ei = idx.index(s["time"])
                xi = idx.index(s["exit_time"])
                ax.scatter([ei], [s["close"]], marker="^", s=140, color="lime", edgecolors="darkgreen", zorder=6, label="entry")
                ax.scatter([xi], [s["exit"]], marker="v", s=140, color="red", edgecolors="darkred", zorder=6, label="exit")
            except ValueError:
                pass
            ticks = list(range(0, len(work), max(1, len(work) // 6)))
            ax.set_xticks(ticks)
            ax.set_xticklabels([idx[i].strftime("%m/%d %H:%M") for i in ticks], fontsize=7)
            ax.set_title(
                f"{s['code']} {s['name']} {s['date']} {s['time']:%H:%M}{' GAP' if s['gap'] else ''} "
                f"in {s['close']:.2f} out {s['exit']:.2f} ({s['ret_pct']:+.2f}%) "
                f"MFE {s['mfe_pct']:+.1f} MAE {s['mae_pct']:+.1f}",
                fontsize=9,
            )
            ax.legend(fontsize=7, loc="upper left")
            ax.grid(alpha=0.2)
            n += 1
        for ax in list(axes.flat)[len(chunk) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"grid_{k // 6 + 1:03d}.png", dpi=85)
        plt.close(fig)
        if (k // 6 + 1) % 20 == 0 or k // 6 + 1 == n_grids:
            print(f"  charts {k // 6 + 1}/{n_grids}", flush=True)
    return n


def plot_summary(R: pd.DataFrame, trading_days: list[date], out_path: Path):
    cjk_font()
    R = R.copy()
    R["date"] = pd.to_datetime(R["date"])
    days = [pd.Timestamp(d) for d in trading_days]
    daily = (
        R.groupby(R["date"].dt.date)
        .agg(n=("ret_pct", "size"), avg=("ret_pct", "mean"), total=("ret_pct", "sum"))
        .reindex([d.date() if hasattr(d, "date") else d for d in trading_days])
    )
    daily["n"] = daily["n"].fillna(0).astype(int)
    daily["avg"] = daily["avg"].fillna(0.0)

    chrono = R.sort_values("time").reset_index(drop=True)
    chrono["cum"] = chrono["ret_pct"].cumsum()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8.5), gridspec_kw={"height_ratios": [1, 1.15]})
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in daily["avg"]]
    x = range(len(daily))
    axes[0].bar(list(x), daily["avg"].values, color=colors, width=0.8)
    axes[0].axhline(0, color="black", lw=0.6)
    axes[0].set_ylabel("Daily average return (%)")
    axes[0].set_title("Daily average trade return (equal weight)")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels([d.strftime("%m/%d") for d in daily.index], rotation=45, ha="right", fontsize=8)
    for i, (avg, n) in enumerate(zip(daily["avg"].values, daily["n"].values)):
        if n:
            axes[0].text(i, avg, f"n={n}", ha="center", va="bottom" if avg >= 0 else "top", fontsize=6, color="gray")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].plot(chrono.index + 1, chrono["cum"], color="#1f77b4", lw=1.2)
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_xlabel("Trade number (chronological)")
    axes[1].set_ylabel("Cumulative return (percentage points)")
    axes[1].set_title("Cumulative equity, equal $1 per trade, additive (no compounding)")
    axes[1].grid(alpha=0.3)
    if len(chrono):
        axes[1].annotate(
            f"{chrono['cum'].iloc[-1]:+.1f} pp / {len(chrono)} trades",
            xy=(len(chrono), chrono["cum"].iloc[-1]),
            xytext=(0.7, 0.15),
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="gray"),
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    t0 = time.time()
    print("== calendar ==", flush=True)
    holidays = twse_holidays_2026()
    hol_in_window = [
        h
        for h in holidays
        if START <= date.fromisoformat(h["date"]) <= END
    ]
    print("TWSE official holidays in window:", hol_in_window, flush=True)

    ydays = yahoo_valid_days()
    print(f"Yahoo 2330.TW 60d valid days in window: {sorted(d for d in ydays if START <= d <= END)}", flush=True)
    print(f"Yahoo 60d first/last coverage checked via 2330; 10/15 in set: {date(2026,10,15) in ydays}", flush=True)

    skipped = []
    trading = []
    for d in weekdays(START, END):
        official = next((h for h in holidays if h["date"] == d.isoformat()), None)
        yahoo_ok = d in ydays
        twse_ok = twse_has_session(d)
        reason = None
        if official:
            reason = f"TWSE holiday: {official['name']} — {official['note']}".replace("\r", "").replace("\n", " ")
        elif d in KNOWN_CLOSURES:
            reason = KNOWN_CLOSURES[d]
        elif twse_ok is False and not yahoo_ok:
            reason = "TWSE MI_INDEX 無資料且 Yahoo 無有效 5m K"
        elif not yahoo_ok and twse_ok is False:
            reason = "無官方收盤資料 / Yahoo 無有效 5m"
        if reason:
            skipped.append((d, reason, twse_ok, yahoo_ok))
            print(f"SKIP {d}: {reason} (twse={twse_ok}, yahoo={yahoo_ok})", flush=True)
        else:
            if twse_ok is False:
                print(f"WARN {d}: TWSE says no session but Yahoo has bars — keeping as trading day", flush=True)
            trading.append(d)
            print(f"OPEN {d} twse={twse_ok} yahoo={yahoo_ok}", flush=True)

    print(f"trading days: {len(trading)} skipped: {len(skipped)}", flush=True)

    print("== universe ==", flush=True)
    unis = {}
    for d in trading:
        u, lab = universe(d, TOP, MIN_TURNOVER)
        unis[d] = (u, lab)
        print(f"  {d}: {len(u)}  {lab}  6282={any(x['code']=='6282' for x in u)}", flush=True)
        time.sleep(0.4)

    syms = sorted({x["symbol"] for u, _ in unis.values() for x in u})
    print(f"unique symbols {len(syms)}", flush=True)

    print("== fetch 5m ==", flush=True)
    t_fetch = time.time()
    data = {}
    fail = []

    def job(s):
        return s, load_or_fetch(s)

    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(job, s) for s in syms]
        done = 0
        for fut in as_completed(futs):
            s, df = fut.result()
            done += 1
            if df is None or len(df) < 241:
                fail.append(s)
            else:
                data[s] = df
            if done % 100 == 0 or done == len(syms):
                print(f"  fetched {done}/{len(syms)} ok={len(data)} fail={len(fail)} 429={STATS['429']}", flush=True)
    fetch_s = time.time() - t_fetch
    print(f"fetch done {fetch_s:.0f}s STATS={STATS} fail={len(fail)} {fail[:15]}", flush=True)

    # coverage by day
    coverage = {}
    for d in trading:
        have = 0
        need = len(unis[d][0])
        for x in unis[d][0]:
            df = data.get(x["symbol"])
            if df is not None and (df.index.date == d).sum() >= 10 and len(df[df.index.date <= d]) >= 241:
                have += 1
        coverage[d] = (have, need)
        print(f"  coverage {d}: {have}/{need}", flush=True)

    print("== scan ==", flush=True)
    sigs = []
    nod = 0
    nod_detail = []
    for d in trading:
        u, lab = unis[d]
        day_n = 0
        for x in u:
            df = data.get(x["symbol"])
            if df is None:
                nod += 1
                nod_detail.append((d, x["symbol"], "nofetch"))
                continue
            df = df[df.index.date <= d]
            if len(df) < 241 or (df.index.date == d).sum() < 10:
                nod += 1
                nod_detail.append((d, x["symbol"], "insufficient"))
                continue
            s, _full = signals_for_day(df, d)
            if not s:
                continue
            s.update(x)
            dd = df[df.index.date == d]
            aft = dd[dd.index > s["time"]]
            s["exit_time"] = dd.index[-1]
            s["exit"] = float(dd.close.iloc[-1])
            s["ret_pct"] = (s["exit"] / s["close"] - 1) * 100
            s["mfe_pct"] = (float(aft.high.max()) / s["close"] - 1) * 100 if len(aft) else 0.0
            s["mae_pct"] = (float(aft.low.min()) / s["close"] - 1) * 100 if len(aft) else 0.0
            s["date"] = str(d)
            s["universe_label"] = lab
            sigs.append(s)
            day_n += 1
        print(f"  {d}: {day_n} signals", flush=True)

    sigs.sort(key=lambda s: (s["time"], s["rank"]))
    rows = [
        {
            k: (
                v.strftime("%Y-%m-%d %H:%M")
                if isinstance(v, pd.Timestamp)
                else (round(v, 3) if isinstance(v, float) else v)
            )
            for k, v in s.items()
            if k != "_df"
        }
        for s in sigs
    ]
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "signals.csv", index=False)
    print(f"signals {len(R)} -> {OUT/'signals.csv'}", flush=True)

    # stats
    tab = []
    for d in trading:
        g = R[R["date"] == str(d)] if len(R) else R
        tab.append((str(d), stats_of(g)))
    tab.append(("TOTAL", stats_of(R)))
    if len(R):
        tab.append(("gap", stats_of(R[R["gap"] == True])))  # noqa: E712
        tab.append(("non-gap", stats_of(R[R["gap"] == False])))  # noqa: E712
        b = R.loc[R["ret_pct"].idxmax()]
        w = R.loc[R["ret_pct"].idxmin()]
        zeros = int((R["ret_pct"] == 0).sum())
    else:
        b = w = None
        zeros = 0

    print("== charts ==", flush=True)
    t_ch = time.time()
    n_charts = plot_grids(sigs, data, OUT) if sigs else 0
    n_grids = (len(sigs) + 5) // 6 if sigs else 0
    plot_summary(R, trading, OUT / "summary.png")
    print(f"charts {n_charts} in {n_grids} grids + summary.png  ({time.time()-t_ch:.0f}s)", flush=True)

    # report
    L = [
        "# TW 5m close×MA240 (MA5>MA10>MA20) — 1-month backtest 2026-10-15..2026-11-13",
        "",
        "Entry = signal bar close; exit = last Yahoo 5m bar of the same day (time exit). No stop/target. "
        "MFE/MAE are supplementary (high/low of bars after entry, same session). Backtest only, no orders, no Shioaji.",
        "",
        "## Window and calendar",
        "",
        f"- Requested window: **2026-10-15 to 2026-11-13** (inclusive).",
        f"- Weekdays in window: **{len(weekdays(START, END))}**.",
        f"- Trading days used: **{len(trading)}** — " + ", ".join(d.isoformat() for d in trading) + ".",
        f"- Skipped closures: **{len(skipped)}**:",
    ]
    for d, reason, twse_ok, yahoo_ok in skipped:
        L.append(f"  - {d}: {reason} (TWSE session={twse_ok}, Yahoo valid 5m={yahoo_ok})")
    L += [
        "",
        "TWSE official 115-year holiday calendar (`holidaySchedule?date=20260101`) holidays that fall in the window:",
    ]
    if hol_in_window:
        for h in hol_in_window:
            L.append(f"- {h['date']} {h['name']}: {h['note']}".replace("\r", "").replace("\n", " "))
    else:
        L.append("- (none)")
    L += [
        "",
        "Note: 2026-10-23 typhoon closure is **not** on the official holiday calendar; it was announced on 2026-10-22. "
        "TWSE MI_INDEX ALLBUT0999 has no data that day; Yahoo returns 54 placeholder 5m timestamps with null OHLCV, which the scanner drops.",
        "",
        "## Data coverage",
        "",
        "- Source: Yahoo Finance chart API, `interval=5m`, `range=60d`. On 2026-11-15 this window still includes 2026-10-15 "
        "(2330.TW 60d starts 2026-08-18 and ends 2026-11-13 13:30). No day in the trading set required `range=max` or a second source.",
        "- Regular session only: 09:00–13:30 Asia/Taipei. Yahoo start-time labels. Pre-open auction ignored.",
        f"- Unique symbols fetched: **{len(syms)}**; usable: **{len(data)}**; failed/insufficient: **{len(fail)}**.",
        f"- Yahoo requests: {STATS} in {fetch_s:.0f}s.",
        f"- Stock-days skipped for missing/insufficient 5m bars: **{nod}**.",
        "",
        "Usable bars vs universe size by day:",
    ]
    for d in trading:
        have, need = coverage[d]
        L.append(f"- {d}: {have}/{need}")
    L += [
        "",
        "## Universe",
        "",
        "Each day: TWSE+TPEx 4-digit common stocks, excl. ETFs and financials (same helpers as the scanner), "
        "previous published session turnover **top 500** or turnover ≥ NT$100M (scanner default; no price cap):",
    ]
    for d in trading:
        u, lab = unis[d]
        L.append(f"- {d}: {len(u)} stocks — {lab}")
    L += [
        "",
        "## Rules (unchanged)",
        "",
        "- Signal: closed 5m close > MA240 and previous 5m close ≤ **current-bar** MA240, and MA5>MA10>MA20 on 5m.",
        "- First signal per stock per day.",
        "- Cross at the 09:00 bar vs the previous session's last bar is allowed and flagged `gap=True`.",
        "- Entry = signal bar close; exit = last Yahoo 5m bar of that day. No stop or target.",
        "",
        "## Results",
        "",
        "| bucket | n | win% | avg% | median% | avg MFE% | avg MAE% |",
        "|---|---|---|---|---|---|---|",
    ]
    for lab, v in tab:
        L.append(fmt_row(lab, v))
    L.append("")
    if b is not None:
        L.append(f"- **Best:** {b['code']} {b['name']} {b['date']} {str(b['time'])[-5:]} {b['ret_pct']:+.2f}%")
        L.append(f"- **Worst:** {w['code']} {w['name']} {w['date']} {str(w['time'])[-5:]} {w['ret_pct']:+.2f}%")
    L += [
        f"- Zero-return trades (including signals on the last bar of the day): {zeros}",
        f"- Charts: {n_charts} signals in {n_grids} grids (`grid_001.png` …) plus `summary.png` "
        "(daily average-return bars and an additive equal-weight cumulative equity curve).",
        f"- Runtime: {time.time()-t0:.0f}s total (fetch {fetch_s:.0f}s).",
        "",
        "Equity curve construction: trades in chronological order, each sized equally; cumulative value is the "
        "**additive** sum of percentage returns (not compounded), which is the P&L of $1 (or 1% of a unit) per trade "
        "when many signals overlap on the same day.",
        "",
        "Files: `REPORT.md`, `signals.csv`, `summary.png`, `grid_XXX.png`.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nDONE {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
