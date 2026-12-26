#!/usr/bin/env python3
"""TW 5m: close crosses above MA240 + MA5>MA10>MA20. Read/backtest only, no orders.

Signal (closed 5m bar i, Yahoo start-time label, Asia/Taipei, 09:00-13:30):
  close[i] > MA240[i] and close[i-1] <= MA240[i] and MA5>MA10>MA20 (all at bar i).
  i-1 may be previous session's last bar -> flagged gap=True (09:00 bar).
  First signal per stock per day.
Universe: TWSE+TPEx 4-digit common stocks, excl. 00xx/ETF and financials (28xx/58xx etc.),
  previous published session turnover: top N (default 500) OR turnover >= NT$100M. No price cap.

Usage:
  scan_5m_ma240.py --date 2026-10-12      # replay all closed bars of that day (+charts, fwd return)
  scan_5m_ma240.py --live                 # once: latest closed bar only (run every 5 min)
"""
from __future__ import annotations
import argparse, json, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
import pandas as pd
import requests

sys.path.insert(0, "/workspace/台股多頭突破一分K")
from tw.ranking import fetch_turnover_ranking, is_etf, is_financial  # noqa: E402

BASE = Path("/workspace/tw-5m-ma240")
CACHE = BASE / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
TZ = "Asia/Taipei"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
STATS = {"req": 0, "429": 0, "err": 0}
_lock = threading.Lock(); _next_slot = [0.0]


def pace(min_gap):
    with _lock:
        now = time.monotonic(); t = max(now, _next_slot[0]); _next_slot[0] = t + min_gap
    if t > now: time.sleep(t - now)


def universe(as_of: date, top: int, min_turnover: float):
    stocks, label = fetch_turnover_ranking(top=5000, as_of=as_of - timedelta(days=1))
    s = [x for x in stocks if len(x.code) == 4 and x.code.isdigit() and not is_etf(x) and not is_financial(x)]
    out = []
    for i, x in enumerate(s, 1):
        if i <= top or x.turnover >= min_turnover:
            out.append(dict(rank=i, symbol=x.symbol, code=x.code, name=x.name, turnover=x.turnover, prev_close=x.price))
    return out, label


def fetch(sym, rng, gap, retries=4):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
    for a in range(retries):
        pace(gap)
        try:
            with _lock: STATS["req"] += 1
            r = requests.get(url, params=dict(interval="5m", range=rng, includePrePost="false"),
                             headers={"User-Agent": UA}, timeout=30)
            if r.status_code == 429:
                with _lock: STATS["429"] += 1
                time.sleep(20 * (a + 1)); continue
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({k: q.get(k) for k in ("open", "high", "low", "close", "volume")},
                              index=pd.to_datetime(res.get("timestamp") or [], unit="s", utc=True).tz_convert(TZ))
            df = df.dropna(subset=["close"])
            m = df.index.hour * 60 + df.index.minute
            df = df[(m >= 540) & (m <= 810)]
            return df[~df.index.duplicated(keep="last")].sort_index()
        except Exception:
            with _lock: STATS["err"] += 1
            time.sleep(2 * (a + 1))
    return None


def get_bars(sym, day: date, live: bool, gap):
    p = CACHE / f"{sym.replace('.', '_')}_{day:%Y%m%d}.pkl"
    if not live and p.exists():
        return pd.read_pickle(p)
    df = fetch(sym, "10d" if live else "60d", gap)
    if df is not None and len(df):
        if not live and df.index[-1].date() >= day:
            df.to_pickle(p)
    return df


def add_mas(df):
    c = df["close"].astype(float); df = df.copy()
    for n in (5, 10, 20, 240): df[f"ma{n}"] = c.rolling(n, min_periods=n).mean()
    return df


def signals_for_day(df, day: date, now=None, latest_only=False):
    df = add_mas(df)
    if now is not None:  # closed bars only
        df = df[df.index + pd.Timedelta(minutes=5) <= now]
    idx = [i for i in range(1, len(df)) if df.index[i].date() == day]
    if latest_only: idx = idx[-1:]
    for i in idx:
        r, p = df.iloc[i], df.iloc[i - 1]
        if pd.isna(r.ma240) or pd.isna(r.ma20): continue
        if r.close > r.ma240 and p.close <= r.ma240 and r.ma5 > r.ma10 > r.ma20:
            return dict(time=df.index[i], close=r.close, prev_close=p.close, ma240=r.ma240, ma5=r.ma5,
                        ma10=r.ma10, ma20=r.ma20, gap=df.index[i - 1].date() != day), df
    return None, df


def chart(sigs, out_dir: Path, per=6):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]; break
    out_dir.mkdir(parents=True, exist_ok=True); paths = []
    for k in range(0, len(sigs), per):
        chunk = sigs[k:k + per]; cols = 2; rows = (len(chunk) + 1) // 2
        fig, axes = plt.subplots(rows, cols, figsize=(16, 4.2 * rows), squeeze=False)
        for ax, s in zip(axes.flat, chunk):
            d = s["_df"].iloc[-160:]; x = range(len(d))
            for j, (o, h, l, c) in enumerate(zip(d.open, d.high, d.low, d.close)):
                col = "red" if c >= o else "green"
                ax.vlines(j, l, h, color=col, lw=0.7); ax.bar(j, abs(c - o) or 1e-6, bottom=min(o, c), color=col, width=0.7)
            for n, cl in ((5, "orange"), (10, "blue"), (20, "purple"), (240, "black")):
                ax.plot(x, d[f"ma{n}"], color=cl, lw=1.4 if n == 240 else 0.9, label=f"MA{n}")
            ei = list(d.index).index(s["time"])
            ax.scatter([ei], [d.low.iloc[ei] * 0.995], marker="^", s=120, color="magenta", zorder=5, label="entry")
            ticks = list(range(0, len(d), 27)); ax.set_xticks(ticks)
            ax.set_xticklabels([d.index[t].strftime("%m/%d %H:%M") for t in ticks], fontsize=7)
            ax.set_title(f"{s['code']} {s['name']}  {s['time']:%H:%M}{' GAP' if s['gap'] else ''}  "
                         f"C {s['close']:.2f} MA240 {s['ma240']:.2f}  fwd {s.get('fwd_pct', float('nan')):+.2f}%", fontsize=10)
            ax.legend(fontsize=7, loc="upper left"); ax.grid(alpha=0.2)
        for ax in list(axes.flat)[len(chunk):]: ax.axis("off")
        fig.tight_layout(); p = out_dir / f"grid_{k // per + 1:02d}.png"; fig.savefig(p, dpi=90); plt.close(fig); paths.append(str(p))
    return paths


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--date"); g.add_argument("--live", action="store_true")
    ap.add_argument("--top", type=int, default=500); ap.add_argument("--min-turnover", type=float, default=1e8)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--gap", type=float, default=0.12,
                    help="min seconds between Yahoo request starts (global)")
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    now = pd.Timestamp.now(tz=TZ)
    day = now.date() if a.live else date.fromisoformat(a.date)
    uni, label = universe(day, a.top, a.min_turnover)
    print(f"universe {len(uni)} ({label}); 6282 in: {any(u['code']=='6282' for u in uni)}", flush=True)

    def work(u):
        df = get_bars(u["symbol"], day, a.live, a.gap)
        if df is None or len(df) < 241: return u, None, "nodata"
        s, full = signals_for_day(df, day, now=now if a.live else None, latest_only=a.live)
        if s:
            s.update(u); s["_df"] = full[full.index <= full.index[full.index.date == day][-1]]
            dd = full[full.index.date == day]
            s["last_time"] = dd.index[-1]; s["last_close"] = dd.close.iloc[-1]
            s["fwd_pct"] = (s["last_close"] / s["close"] - 1) * 100
        return u, s, None

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(work, uni))
    sigs = sorted([s for _, s, _ in res if s], key=lambda s: (s["time"], s["rank"]))
    nodata = [u["symbol"] for u, _, e in res if e]
    rt = time.time() - t0
    tag = now.strftime("%Y%m%d_%H%M") if a.live else day.strftime("%Y%m%d")
    rows = [{k: (v.strftime("%Y-%m-%d %H:%M") if isinstance(v, pd.Timestamp) else (round(v, 3) if isinstance(v, float) else v))
             for k, v in s.items() if k != "_df"} for s in sigs]
    pd.DataFrame(rows).to_csv(BASE / f"signals_{tag}.csv", index=False)
    print(f"\n{'time':5} {'gap':3} {'rank':>4} {'code':6} {'name':8} {'close':>8} {'MA240':>8} {'MA5':>8} {'MA10':>8} {'MA20':>8} {'fwd%':>6}")
    for s in sigs:
        print(f"{s['time']:%H:%M} {'Y' if s['gap'] else '-':3} {s['rank']:>4} {s['code']:6} {s['name'][:6]:8} {s['close']:8.2f} "
              f"{s['ma240']:8.3f} {s['ma5']:8.3f} {s['ma10']:8.3f} {s['ma20']:8.3f} {s['fwd_pct']:6.2f}")
    summ = dict(day=str(day), mode="live" if a.live else "replay", universe=len(uni), nodata=len(nodata),
                signals=len(sigs), runtime_s=round(rt, 1), **STATS)
    if sigs and not a.live:
        f = [s["fwd_pct"] for s in sigs]
        summ.update(win_rate=round(sum(x > 0 for x in f) / len(f) * 100, 1), avg_fwd_pct=round(sum(f) / len(f), 3),
                    median_fwd_pct=round(sorted(f)[len(f) // 2], 3))
        nong = [s["fwd_pct"] for s in sigs if not s["gap"]]
        if nong: summ.update(n_nongap=len(nong), win_nongap=round(sum(x > 0 for x in nong) / len(nong) * 100, 1),
                             avg_nongap=round(sum(nong) / len(nong), 3))
        if not a.no_charts: summ["charts"] = chart(sigs, BASE / f"charts_{tag}")
    (BASE / f"summary_{tag}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
