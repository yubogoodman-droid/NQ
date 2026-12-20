#!/usr/bin/env python3
"""智原 3035 5m signal-only watcher. MA5>MA10>MA20 AND close crosses above MA60 on a CLOSED 5m bar.
Data: Shioaji (read-only kbars, no orders). Telegram: @Tw6688bot via /workspace/tw-5m-ma200/local_secrets.py.
NEVER places orders."""
import os, sys, json, time, argparse
from datetime import datetime, timedelta, time as dtime
from pathlib import Path
import pandas as pd, requests
from zoneinfo import ZoneInfo

TPE = ZoneInfo("Asia/Taipei")
HERE = Path(__file__).resolve().parent
SECRETS = Path("/workspace/tw-5m-ma200/local_secrets.py")
SEEN = HERE / "seen.json"
CODE, NAME = "3035", "智原"
CHAT_ID = "1297264584"

def load_secrets():
    ns = {}; exec(SECRETS.read_text(encoding="utf-8"), ns); return ns

def log(*a): print(datetime.now(TPE).strftime("%F %T"), *a, flush=True)

def tg(token, text):
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": CHAT_ID, "text": text}, timeout=20)
        if not r.ok: log("TG fail", r.status_code, r.text[:200])
        return r.ok
    except Exception as e:
        log("TG error", e); return False

def login(ns):
    import shioaji as sj
    api = sj.Shioaji(simulation=False)
    api.login(api_key=ns["SHIOAJI_API_KEY"], secret_key=ns["SHIOAJI_SECRET_KEY"])
    return api

def fetch_5m(api, days=12, end=None):
    end = end or datetime.now(TPE).date()
    c = api.Contracts.Stocks[CODE]
    kb = api.kbars(contract=c, start=(end - timedelta(days=days)).isoformat(), end=end.isoformat())
    df = pd.DataFrame({**kb})
    if df.empty: return df
    # Shioaji 1m ts = bar end (local Taipei time). Shift to bar start.
    idx = pd.to_datetime(df["ts"]) - pd.Timedelta(minutes=1)
    df.index = idx
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    t = df.index.time
    df = df[(t >= dtime(9, 0)) & (t < dtime(13, 30))]  # regular session only; no pre-open trial match
    o = df.resample("5min", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])
    for n in (5, 10, 20, 60): o[f"MA{n}"] = o["Close"].rolling(n).mean()
    o["sig"] = (o.MA5 > o.MA10) & (o.MA10 > o.MA20) & (o.Close.shift(1) <= o.MA60.shift(1)) & (o.Close > o.MA60)
    return o

def closed_only(o, now):
    # bar starting at s is closed when now >= s+5m
    return o[o.index + pd.Timedelta(minutes=5) <= now]

def fmt(ts, r, test=False):
    return ((("[TEST] " if test else "") +
            f"📈 {NAME} {CODE} 5分K 多頭排列+站上MA60\n"
            f"時間 {ts:%Y-%m-%d %H:%M}–{(ts+pd.Timedelta(minutes=5)):%H:%M} (UTC+8)\n"
            f"收盤 {r.Close:g}\nMA5 {r.MA5:.2f} | MA10 {r.MA10:.2f}\nMA20 {r.MA20:.2f} | MA60 {r.MA60:.2f}\n"
            "（僅訊號，不下單）"))

def in_session(now):
    return now.weekday() < 5 and dtime(9, 0) <= now.time() <= dtime(13, 36)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-date"); ap.add_argument("--test-msg", action="store_true")
    a = ap.parse_args()
    ns = load_secrets(); token = ns["TELEGRAM_BOT_TOKEN"]
    if a.test_msg:
        print("sent" if tg(token, f"[TEST] {NAME} {CODE} 5m MA60 watcher 測試訊息，非交易訊號") else "fail"); return
    api = login(ns)
    if a.dry_date:
        d = datetime.fromisoformat(a.dry_date).date()
        o = fetch_5m(api, end=d)
        day = o[o.index.date == d]
        print(f"bars total={len(o)} day={len(day)}")
        print(day[["Close", "MA5", "MA10", "MA20", "MA60", "sig"]].round(2).to_string())
        hits = day[day.sig]
        print("SIGNALS:", [f"{t:%H:%M}" for t in hits.index] or "none")
        for t, r in hits.iterrows(): print(fmt(t, r))
        api.logout(); return
    seen = set(json.loads(SEEN.read_text())) if SEEN.exists() else set()
    log("watcher started")
    while True:
        now = datetime.now(TPE)
        if not in_session(now):
            time.sleep(60); continue
        # wake ~25s after each 5m boundary
        nxt = (pd.Timestamp(now).floor("5min") + pd.Timedelta(minutes=5, seconds=25)).to_pydatetime()
        time.sleep(max(1, (nxt - datetime.now(TPE)).total_seconds()))
        now = datetime.now(TPE)
        try:
            o = fetch_5m(api)
        except Exception as e:
            log("fetch error, relogin", e)
            try: api.logout()
            except Exception: pass
            time.sleep(10)
            try: api = login(ns)
            except Exception as e2: log("relogin failed", e2)
            continue
        if o.empty: continue
        c = closed_only(o, pd.Timestamp(now.replace(tzinfo=None)))
        today = c[c.index.date == now.date()]
        if today.empty: continue
        t, r = today.index[-1], today.iloc[-1]
        log(f"bar {t:%H:%M} C={r.Close} MA5={r.MA5:.2f} MA10={r.MA10:.2f} MA20={r.MA20:.2f} MA60={r.MA60:.2f} sig={r.sig}")
        for t2, r2 in today[today.sig].iterrows():
            key = f"{t2:%Y%m%d%H%M}"
            if key in seen: continue
            if (pd.Timestamp(now.replace(tzinfo=None)) - t2) > pd.Timedelta(minutes=15):
                seen.add(key); continue  # stale (e.g. restart), don't spam
            if tg(token, fmt(t2, r2)):
                seen.add(key); log("ALERT sent", key)
        SEEN.write_text(json.dumps(sorted(seen)))

if __name__ == "__main__":
    main()
