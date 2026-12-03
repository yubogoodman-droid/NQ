#!/usr/bin/env python3
"""SOXL 1 分起跌空：短均線束被一根 K 打穿，確認後才續抱。

圖上要抓的是平台剛裂開的那一根，不是已經跌到所有均線下面之後。

進場（做空，收盤價）須同時成立：
- 高點還在 MA7/14/25 最高那條之上，收盤落到這三條最低那條之下
- 收在該根振幅下緣 35%
- 量 ≥ 前 20 根均量 × 1.8，振幅 ≥ 0.35%
- 短均線彼此寬度 ≤ 0.35%（還是一束，不是已經散開的空頭排列）
- 收盤仍在 MA60/99/120/200 最下面那條之上（慢線還沒破，才叫起跌）
- 前 10 根裡有收盤站上過短均線束
- 停損放在近 30 根最高價外 0.05%，風險 0.12%～1.6% 才做

出場：
- 碰到平台高點停損
- 慢線還沒破之前，若先走到 1 倍風險，先落袋
- 收盤站回短均線束 → 當假跌破出場
- 收盤跌破最慢那條均線，且後面 3 根沒站回短均線束 → 確認，改抱到再站回短均線束或滿 120 根
- 15 根內都沒碰到慢線 → 出場

手續費照幣安合約來回 0.08%。

    python3 examples/soxl_1m_breakdown.py
    python3 examples/soxl_1m_breakdown.py --days 60
    python3 examples/soxl_1m_breakdown.py --from 2026-09-28 --to 2026-11-27
"""
from __future__ import annotations

import argparse
import io
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

TZ = timezone(timedelta(hours=8))
FEE_PCT = 0.08
POS_MAX = 0.35
VOL_MULT = 1.8
RANGE_MIN_PCT = 0.35
WIDTH_MAX_PCT = 0.35
LOOKBACK = 30
STOP_BUFFER = 0.0005
RISK_MIN_PCT = 0.12
RISK_MAX_PCT = 1.60
RECENT_BARS = 10
CONFIRM_WAIT = 15
WATCH = 3
HOLD = 120
TARGET_R = 1.0

VISION = "https://data.binance.vision/data/futures/um/daily/klines"
CACHE = Path("/tmp/soxl-vision")

REASON = {
    "SL": "停損",
    "TP": "1R落袋",
    "reclaim": "收回短均",
    "reclaim3": "確認失敗",
    "no_follow": "未破慢線",
    "time": "時間到",
}


def sma(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        cs = np.cumsum(np.insert(np.asarray(a, dtype=np.float64), 0, 0.0))
        out[n - 1 :] = (cs[n:] - cs[:-n]) / n
    return out


def indicators(d: dict) -> dict:
    if "m7" in d:
        return d
    c, v = d["c"], d["v"]
    d = dict(d)
    d["m7"], d["m14"], d["m25"] = sma(c, 7), sma(c, 14), sma(c, 25)
    d["m60"], d["m99"], d["m120"], d["m200"] = sma(c, 60), sma(c, 99), sma(c, 120), sma(c, 200)
    d["v20"] = sma(v, 20)
    return d


def _short(d: dict, i: int) -> tuple[float, float]:
    vals = (d["m7"][i], d["m14"][i], d["m25"][i])
    return float(max(vals)), float(min(vals))


def _slow_min(d: dict, i: int) -> float:
    return float(min(d["m60"][i], d["m99"][i], d["m120"][i], d["m200"][i]))


def signal_at(d: dict, i: int) -> dict | None:
    """i 這根已收盤。沒有用到 i 之後的資料。"""
    n = len(d["c"])
    if i < 210 or i >= n:
        return None
    if np.isnan(d["m200"][i]) or not (d["v20"][i - 1] > 0):
        return None
    smax, smin = _short(d, i)
    slow = _slow_min(d, i)
    high, low, close = float(d["h"][i]), float(d["l"][i]), float(d["c"][i])
    rng = high - low
    if rng <= 0 or smin <= 0 or slow <= 0:
        return None
    pos = (close - low) / rng
    width = (smax / smin - 1.0) * 100.0
    range_pct = rng / close * 100.0
    vol_ok = float(d["v"][i]) >= VOL_MULT * float(d["v20"][i - 1])
    if not (high >= smax and close < smin and close > slow):
        return None
    if not (pos <= POS_MAX and vol_ok and range_pct >= RANGE_MIN_PCT and width <= WIDTH_MAX_PCT):
        return None
    recent = False
    for j in range(max(200, i - RECENT_BARS), i):
        if d["c"][j] >= max(d["m7"][j], d["m14"][j], d["m25"][j]):
            recent = True
            break
    if not recent:
        return None
    plat = float(np.max(d["h"][i - LOOKBACK : i + 1]))
    stop = plat * (1.0 + STOP_BUFFER)
    risk = (stop - close) / close * 100.0
    if not (RISK_MIN_PCT <= risk <= RISK_MAX_PCT):
        return None
    return {
        "i": i,
        "entry": close,
        "stop": stop,
        "risk_pct": risk,
        "pos": pos,
        "vol_mult": float(d["v"][i]) / float(d["v20"][i - 1]),
        "range_pct": range_pct,
        "width_pct": width,
    }


def _sl_fill(o: float, stop: float) -> float:
    return float(o if o >= stop else stop)


def _tp_fill(o: float, target: float) -> float:
    return float(o if o <= target else target)


def simulate(d: dict, *, mode: str = "hybrid") -> list[dict]:
    """mode=hybrid：確認前走到 1R 先落袋，確認後抱到收回。mode=reclaim：不設 1R。"""
    if mode not in ("hybrid", "reclaim"):
        raise ValueError(mode)
    d = indicators(d)
    o, h, l, c = d["o"], d["h"], d["l"], d["c"]
    n = len(c)
    trades: list[dict] = []
    i = 210
    while i < n - 1:
        sig = signal_at(d, i)
        if sig is None:
            i += 1
            continue
        entry = float(sig["entry"])
        stop = float(sig["stop"])
        risk = (stop - entry) / entry
        target = entry * (1.0 - TARGET_R * risk)
        end = min(i + HOLD, n - 1)
        confirmed = False
        mfe = 0.0
        exit_px = exit_i = reason = None
        k = i + 1
        while k <= end:
            mfe = max(mfe, (entry - l[k]) / entry / risk)
            hit_sl = h[k] >= stop
            hit_tp = mode == "hybrid" and (not confirmed) and l[k] <= target
            if hit_sl and hit_tp:
                if o[k] <= target:
                    exit_px, exit_i, reason = _tp_fill(o[k], target), k, "TP"
                else:
                    exit_px, exit_i, reason = _sl_fill(o[k], stop), k, "SL"
                break
            if hit_sl:
                exit_px, exit_i, reason = _sl_fill(o[k], stop), k, "SL"
                break
            if hit_tp:
                exit_px, exit_i, reason = _tp_fill(o[k], target), k, "TP"
                break
            smax = float(max(d["m7"][k], d["m14"][k], d["m25"][k]))
            slow = _slow_min(d, k)
            if not confirmed:
                if c[k] > smax:
                    exit_px, exit_i, reason = float(c[k]), k, "reclaim"
                    break
                if c[k] < slow:
                    last = min(k + WATCH, end)
                    failed = False
                    kk = k + 1
                    while kk <= last:
                        mfe = max(mfe, (entry - l[kk]) / entry / risk)
                        if h[kk] >= stop:
                            exit_px, exit_i, reason = _sl_fill(o[kk], stop), kk, "SL"
                            failed = True
                            break
                        if c[kk] > float(max(d["m7"][kk], d["m14"][kk], d["m25"][kk])):
                            exit_px, exit_i, reason = float(c[kk]), kk, "reclaim3"
                            failed = True
                            break
                        kk += 1
                    if failed:
                        break
                    confirmed = True
                    k = last
                elif k - i >= CONFIRM_WAIT:
                    exit_px, exit_i, reason = float(c[k]), k, "no_follow"
                    break
            elif c[k] > smax:
                exit_px, exit_i, reason = float(c[k]), k, "reclaim"
                break
            k += 1
        else:
            exit_px, exit_i, reason = float(c[end]), end, "time"
        gross = (entry - float(exit_px)) / entry * 100.0
        trades.append(
            {
                **sig,
                "exit": float(exit_px),
                "exit_i": int(exit_i),
                "reason": reason,
                "gross": gross,
                "net": gross - FEE_PCT,
                "mfe_r": mfe,
                "hold": int(exit_i) - i,
                "confirmed": confirmed and reason not in ("reclaim3", "SL"),
            }
        )
        i = int(exit_i) + 1
    return trades


def summarize(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0}
    nets = np.array([t["net"] for t in trades], dtype=np.float64)
    wins = nets[nets > 0].sum()
    losses = -nets[nets <= 0].sum()
    return {
        "n": len(trades),
        "win": float((nets > 0).mean() * 100.0),
        "avg": float(nets.mean()),
        "median": float(np.median(nets)),
        "pf": float(wins / max(losses, 1e-9)),
        "sum": float(nets.sum()),
    }


def _fmt_px(px: float) -> str:
    return f"{px:.2f}" if px >= 20 else f"{px:.4f}"


def _hm(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%Y-%m-%d %H:%M")


def print_report(symbol: str, d: dict, trades_h: list[dict], trades_r: list[dict]) -> None:
    t0 = datetime.fromtimestamp(int(d["t"][0]) / 1000, TZ)
    t1 = datetime.fromtimestamp(int(d["t"][-1]) / 1000, TZ)
    print(
        f"{symbol} 1 分起跌空  {t0.strftime('%Y-%m-%d %H:%M')} → {t1.strftime('%Y-%m-%d %H:%M')} 台北"
        f"  共 {len(d['c'])} 根",
        flush=True,
    )
    print("手續費來回 0.08%。下面兩列是同一組進場、兩種出場。", flush=True)
    for label, trades in (("確認前 1R、確認後抱到收回", trades_h), ("只抱到收回短均、不設 1R", trades_r)):
        s = summarize(trades)
        if s["n"] == 0:
            print(f"[{label}] 沒有成交", flush=True)
            continue
        print(
            f"[{label}] n={s['n']} 勝率={s['win']:.1f}% 平均={s['avg']:+.3f}% "
            f"中位數={s['median']:+.3f}% PF={s['pf']:.2f} 累計={s['sum']:+.2f}%",
            flush=True,
        )
    print("\n逐筆（確認前 1R、確認後抱到收回）", flush=True)
    for tr in trades_h:
        print(
            f"  {_hm(int(d['t'][tr['i']]))}  進 {_fmt_px(tr['entry'])}  停 {_fmt_px(tr['stop'])}"
            f"  出 {_fmt_px(tr['exit'])}  {REASON.get(tr['reason'], tr['reason'])}"
            f"  {tr['hold']:3d}分  扣費 {tr['net']:+6.2f}%  最大 {tr['mfe_r']:.1f}R",
            flush=True,
        )


def _parse_vision_csv(blob: bytes) -> list:
    import csv

    z = zipfile.ZipFile(io.BytesIO(blob))
    text = z.read(z.namelist()[0]).decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if rows and rows[0] and rows[0][0].lower().startswith("open"):
        rows = rows[1:]
    out = []
    for row in rows:
        if len(row) < 6:
            continue
        try:
            out.append(
                (
                    int(float(row[0])),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                )
            )
        except (TypeError, ValueError):
            continue
    return out


def _vision_zip(symbol: str, day) -> bytes | None:
    ds = day.strftime("%Y-%m-%d")
    path = CACHE / f"{symbol}-1m-{ds}.zip"
    if path.is_file() and path.stat().st_size > 64:
        blob = path.read_bytes()
        if blob[:2] == b"PK":
            return blob
    url = f"{VISION}/{symbol}/1m/{symbol}-1m-{ds}.zip"
    try:
        r = requests.get(url, timeout=40)
    except requests.RequestException:
        return None
    if r.status_code == 200 and r.content[:2] == b"PK":
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
        return r.content
    return None


def _latest_vision_day(symbol: str):
    day = datetime.now(TZ).date()
    for _ in range(6):
        if _vision_zip(symbol, day):
            return day
        day -= timedelta(days=1)
    raise RuntimeError(f"{symbol} 近幾天沒有 Vision 1 分資料")


def fetch_1m(symbol: str, start, end) -> dict:
    """抓 UTC 日檔 start～end（含）。日檔從 UTC 0 點起算。"""
    rows: list = []
    day = start
    got = 0
    while day <= end:
        blob = _vision_zip(symbol, day)
        if blob:
            rows.extend(_parse_vision_csv(blob))
            got += 1
        day += timedelta(days=1)
        if got and got % 15 == 0 and day <= end:
            print(f"  已取 {got} 天", flush=True)
    if len(rows) < 250:
        raise RuntimeError(f"{symbol} K 線不足（{len(rows)} 根）")
    seen = {row[0]: row for row in rows}
    kl = [seen[k] for k in sorted(seen)]
    return {
        "t": np.array([r[0] for r in kl], np.int64),
        "o": np.array([r[1] for r in kl], np.float64),
        "h": np.array([r[2] for r in kl], np.float64),
        "l": np.array([r[3] for r in kl], np.float64),
        "c": np.array([r[4] for r in kl], np.float64),
        "v": np.array([r[5] for r in kl], np.float64),
    }


def run_backtest(symbol: str, start, end) -> int:
    print(f"下載 {symbol} 1 分 {start} → {end}（UTC 日檔）", flush=True)
    d = fetch_1m(symbol, start, end)
    d = indicators(d)
    trades_h = simulate(d, mode="hybrid")
    trades_r = simulate(d, mode="reclaim")
    print_report(symbol, d, trades_h, trades_r)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="SOXL 1 分均線束起跌空回測")
    p.add_argument("--symbol", default="SOXLUSDT")
    p.add_argument("--days", type=int, default=60, help="往回幾個 UTC 日，預設 60")
    p.add_argument("--from", dest="start", default="", help="UTC 起始日 YYYY-MM-DD")
    p.add_argument("--to", dest="end", default="", help="UTC 結束日 YYYY-MM-DD")
    args = p.parse_args()
    if args.start or args.end:
        if not (args.start and args.end):
            p.error("--from 和 --to 要一起給")
        start = datetime.strptime(args.start, "%Y-%m-%d").date()
        end = datetime.strptime(args.end, "%Y-%m-%d").date()
    else:
        end = _latest_vision_day(args.symbol)
        start = end - timedelta(days=max(args.days, 1) - 1)
    if start > end:
        p.error("起始日晚於結束日")
    return run_backtest(args.symbol, start, end)


if __name__ == "__main__":
    raise SystemExit(main())
