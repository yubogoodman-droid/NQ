"""Original r3 backtest from 2026-12-03 through the latest closed 1m bar.

Same entry and exit as backtest_recent. Public quote klines only. No orders.
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optimize"))
import r3_engine as E  # noqa: E402

SEED = HERE.parent / "backtest_recent3m" / "bingx_1m_recent3m.csv"
OUT = HERE / "bingx_1m_since_dec3.csv"
URL = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
TPE = "Asia/Taipei"
START = pd.Timestamp("2026-12-03 00:00", tz=TPE)


def fetch():
    seed = pd.read_csv(SEED)
    rows = {int(r.time): dict(open=float(r.open), close=float(r.close), high=float(r.high),
                              low=float(r.low), volume=float(r.volume), time=int(r.time))
            for _, r in seed.iterrows()}
    last_have = max(rows)
    now_ms = int(time.time() * 1000)
    end_target = (now_ms // 60000 - 1) * 60000
    print("seed through", pd.to_datetime(last_have, unit="ms", utc=True).tz_convert(TPE),
          "target", pd.to_datetime(end_target, unit="ms", utc=True).tz_convert(TPE))
    sess = requests.Session()
    cur_end = end_target
    for step in range(40):
        if cur_end <= last_have:
            break
        start_ms = max(last_have, cur_end - 1439 * 60000)
        data = None
        resp = {}
        for retry in range(6):
            resp = sess.get(URL, params=dict(symbol="NCSKSOXL2USD-USDT", interval="1m", limit=1440,
                                              startTime=start_ms, endTime=cur_end), timeout=20).json()
            if resp.get("code") == 0 and resp.get("data"):
                data = resp["data"]
                break
            time.sleep(1.5 * (retry + 1))
        if not data:
            print("stopped", step, resp)
            break
        for k in data:
            t = int(k["time"])
            if t <= end_target and t not in rows:
                rows[t] = dict(open=float(k["open"]), close=float(k["close"]), high=float(k["high"]),
                               low=float(k["low"]), volume=float(k["volume"]), time=t)
        mn = min(int(k["time"]) for k in data)
        if mn >= cur_end:
            break
        cur_end = mn - 1
        time.sleep(0.3)
    raw = pd.DataFrame(list(rows.values())).sort_values("time").reset_index(drop=True)
    raw = raw[raw.time + 60000 <= now_ms].reset_index(drop=True)
    raw = raw[["open", "close", "high", "low", "volume", "time"]]
    raw.to_csv(OUT, index=False)
    g = np.diff(raw.time.values)
    print("saved", len(raw),
          pd.to_datetime(raw.time.iat[0], unit="ms", utc=True).tz_convert(TPE), "->",
          pd.to_datetime(raw.time.iat[-1], unit="ms", utc=True).tz_convert(TPE),
          "gaps", int((g != 60000).sum()))
    return raw


def trades_of(df, start, end):
    idx = E.signals(df, E.DEFAULT, start, end)
    cl, lo, hi = df.close.values, df.low.values, df.high.values
    swing = df.low.rolling(30).min().values
    rows = []
    n = len(df)
    for i in idx:
        e = float(cl[i])
        sl = float(swing[i] * 0.999)
        tp_px = e * 1.03
        ret = why = None
        k = i
        for k in range(i + 1, min(i + 1 + 120, n)):
            if lo[k] <= sl:
                ret, why = sl / e - 1, "停損"
                break
            if hi[k] >= tp_px:
                ret, why = 0.03, "停利"
                break
        if ret is None:
            k = min(i + 120, n - 1)
            ret, why = cl[k] / e - 1, "時間出場"
        exit_px = sl if why == "停損" else (tp_px if why == "停利" else float(cl[k]))
        risk = 1 - sl / e
        net = ret - 0.001
        rows.append(dict(
            time=df.dt.iat[i].strftime("%Y-%m-%d %H:%M"),
            exit_time=df.dt.iat[k].strftime("%Y-%m-%d %H:%M"),
            side="多", entry=round(e, 2), sl=round(sl, 2), tp=round(tp_px, 2),
            exit_px=round(exit_px, 2), exit_reason=why, hold_min=int(k - i),
            net_pct=round(net * 100, 4), r_mult=round(net / risk, 4) if risk > 0 else np.nan,
            complete=bool(i + 120 < n),
        ))
    return pd.DataFrame(rows)


def summarize(name, T):
    if len(T) == 0:
        print(name, "0 trades")
        return
    w = int((T.net_pct > 0).sum())
    eq = np.cumsum(np.r_[0.0, T.net_pct.values])
    dd = float((eq - np.maximum.accumulate(eq)).min())
    print(f"{name}: n={len(T)} win={w}/{len(T)} ({w/len(T)*100:.1f}%) "
          f"sum={T.net_pct.sum():+.2f}% R={T.r_mult.sum():+.2f} "
          f"avg={T.net_pct.mean():+.2f}% worst={T.net_pct.min():+.2f}% dd={dd:.2f} "
          f"incomplete={(~T.complete).sum()}")
    print(T.to_string(index=False))


def main():
    if not OUT.exists():
        fetch()
    else:
        last = pd.to_datetime(pd.read_csv(OUT, usecols=["time"]).time.iloc[-1], unit="ms", utc=True).tz_convert(TPE)
        # Refetch if the cache is more than a few hours behind the last closed minute.
        now = pd.Timestamp.now(tz=TPE)
        if last < now - pd.Timedelta(hours=2):
            fetch()
    df = E.load(OUT)
    g = np.diff(df.t.values)
    print("bars", len(df), df.dt.iat[0], "->", df.dt.iat[-1], "gaps", int((g != 60000).sum()))
    end = df.dt.iat[-1] + pd.Timedelta(minutes=1)
    # Price path over the new window.
    sub = df[(df.dt >= START) & (df.dt < end)]
    print("price", sub.dt.iat[0], float(sub.close.iat[0]), "->", sub.dt.iat[-1], float(sub.close.iat[-1]),
          f"{(sub.close.iat[-1]/sub.close.iat[0]-1)*100:+.1f}%",
          "high", float(sub.high.max()), "low", float(sub.low.min()))
    T = trades_of(df, START, end)
    summarize("since 12/03", T)
    T.to_csv(HERE / "signals.csv", index=False)
    # Last 30 calendar days, for a "recent month" comparison with the earlier Nov 3–Dec 2 window.
    month_start = (df.dt.iat[-1].normalize() - pd.Timedelta(days=29))
    Tm = trades_of(df, month_start, end)
    summarize(f"last 30d from {month_start.date()}", Tm)
    Tm.to_csv(HERE / "signals_last30.csv", index=False)


if __name__ == "__main__":
    main()
