#!/usr/bin/env python3
"""
幣安 USDT 永續 V4（15m + 1H + 4H）— 單月回測，只讀行情、不下單。

預設區間：2026-11-03 00:00 ～ 2026-12-02 23:59（台北時間）。
進場、濾網、停損、停利與 examples/binance_15m_ma200_6m.py 的 V4 相同。
均線暖機使用 2026-10、2026-11 月檔；12/1 之後改拉已收盤的 15m K 線。

用法:
    python3 examples/binance_15m_ma200_1m.py
"""
from __future__ import annotations

import html
import importlib.util
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("binance_15m_ma200_6m", HERE / "binance_15m_ma200_6m.py")
m6 = importlib.util.module_from_spec(spec)
sys.modules["binance_15m_ma200_6m"] = m6
spec.loader.exec_module(m6)

TZ = m6.TZ
REPO = m6.REPO
FEE = m6.DEFAULT_FEE_PCT
CACHE_DIR = Path("/tmp/binance_15m_1m_cache")

# 使用者指定的回測窗（進場時間，含首不含尾一日）
WINDOW_START = datetime(2026, 11, 3, 0, 0, tzinfo=TZ)
WINDOW_END = datetime(2026, 12, 3, 0, 0, tzinfo=TZ)  # 不含 12/3，即做到 12/2 23:45 這根進場


def parse_live_klines(sess: requests.Session, sym: str, start_ms: int, rows_map: dict) -> None:
    cur = start_ms
    for _ in range(6):
        try:
            r = sess.get(
                "https://www.binance.com/fapi/v1/klines",
                params={"symbol": sym, "interval": "15m", "startTime": cur, "limit": 1500},
                timeout=20,
            )
            if r.status_code == 429:
                time.sleep(2.5)
                continue
            arr = r.json()
            if not isinstance(arr, list) or not arr:
                return
            # 最後一根可能尚未收盤，丟掉
            closed = arr[:-1] if len(arr) > 1 else []
            for k in closed:
                ts = int(k[0])
                rows_map[ts] = (ts, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]))
            if len(arr) < 1500:
                return
            nxt = int(arr[-1][0])
            if nxt <= cur:
                return
            cur = nxt
        except Exception:
            return


def ensure_cache(
    limit: int = 190,
    months: list[str] | None = None,
    cache_dir: Path | None = None,
) -> tuple[list[Path], set[str], str]:
    cache = cache_dir or CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    syms, top110 = m6.fetch_top_symbols(limit=limit)
    months = months or ["2026-10", "2026-11"]
    dec_start = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    note_bits = []

    def fetch_one(sym: str):
        cf = cache / f"{sym}.npz"
        if cf.exists():
            return sym, "cached"
        rows_map: dict[int, tuple] = {}
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        got_zip = []
        for ym in months:
            url = f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/15m/{sym}-15m-{ym}.zip"
            try:
                r = sess.get(url, timeout=20)
                if r.status_code == 200:
                    got_zip.append(ym)
                    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                        for name in zf.namelist():
                            for row in m6.parse_csv_bytes(zf.read(name)):
                                rows_map[row[0]] = row
            except Exception:
                pass
        if "2026-11" not in got_zip:
            nov_ms = int(datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
            parse_live_klines(sess, sym, nov_ms, rows_map)
        parse_live_klines(sess, sym, dec_start, rows_map)
        if len(rows_map) < 1500:
            return sym, f"skip({len(rows_map)})"
        sr = [rows_map[k] for k in sorted(rows_map)]
        np.savez_compressed(
            cf,
            t=np.array([r[0] for r in sr], dtype=np.int64),
            o=np.array([r[1] for r in sr], dtype=np.float64),
            h=np.array([r[2] for r in sr], dtype=np.float64),
            l=np.array([r[3] for r in sr], dtype=np.float64),
            c=np.array([r[4] for r in sr], dtype=np.float64),
            v=np.array([r[5] for r in sr], dtype=np.float64),
        )
        return sym, "ok"

    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(fetch_one, syms))
    ok = [s for s, st in res if st in ("ok", "cached") or st.startswith("ok")]
    skipped = [s for s, st in res if str(st).startswith("skip")]
    files = sorted(cache.glob("*.npz"))
    src = (
        f"data.binance.vision 月檔 {'、'.join(months)}，加上 www.binance.com 15m K 線補 2026-12-01 之後已收盤棒；"
        f"成功 {len(files)} 檔，略過資料不足 {len(skipped)} 檔"
    )
    note_bits.append(src)
    print(src)
    if skipped[:8]:
        print("skipped sample", skipped[:8])
    return files, top110, src


def load_market(files: list[Path]) -> dict:
    market = {}
    for f in files:
        d = np.load(f)
        t, o, h, l, c, v = d["t"], d["o"], d["h"], d["l"], d["c"], d["v"]
        if len(t) < 1500:
            continue
        m7, m14, m25 = m6.sma_np(c, 7), m6.sma_np(c, 14), m6.sma_np(c, 25)
        m99, m120, m200 = m6.sma_np(c, 99), m6.sma_np(c, 120), m6.sma_np(c, 200)
        v5, v10, v20 = m6.sma_np(v, 5), m6.sma_np(v, 10), m6.sma_np(v, 20)
        is_h1_close = (t % 3600_000) == 2700_000
        h1_close_idx = np.where(is_h1_close)[0]
        if len(h1_close_idx) < 220:
            continue
        h1_t = t[h1_close_idx] - 2700_000
        h1_c = c[h1_close_idx]
        h1_o = np.array([o[max(0, idx - 3)] for idx in h1_close_idx])
        h1_h = np.array([h[max(0, idx - 3) : idx + 1].max() for idx in h1_close_idx])
        h1_l = np.array([l[max(0, idx - 3) : idx + 1].min() for idx in h1_close_idx])
        h1_v = np.array([v[max(0, idx - 3) : idx + 1].sum() for idx in h1_close_idx])
        h1_m7, h1_m14, h1_m25 = m6.sma_np(h1_c, 7), m6.sma_np(h1_c, 14), m6.sma_np(h1_c, 25)
        h1_m99, h1_m120, h1_m200 = m6.sma_np(h1_c, 99), m6.sma_np(h1_c, 120), m6.sma_np(h1_c, 200)
        k1_for_15m = np.searchsorted(h1_close_idx, np.arange(len(t)), side="right") - 1
        is_h4_close = (h1_t % (4 * 3600_000)) == 3 * 3600_000
        h4_close_idx = np.where(is_h4_close)[0]
        h4_c = h1_c[h4_close_idx]
        h4_m25 = m6.sma_np(h4_c, 25)
        h4_m99 = m6.sma_np(h4_c, 99)
        k4_for_1h = np.searchsorted(h4_close_idx, np.arange(len(h1_c)), side="right") - 1
        market[f.stem] = {
            "t": t, "o": o, "h": h, "l": l, "c": c, "v": v,
            "m7": m7, "m14": m14, "m25": m25, "m99": m99, "m120": m120, "m200": m200,
            "v5": v5, "v10": v10, "v20": v20, "k1_map": k1_for_15m,
            "h1_t": h1_t, "h1_o": h1_o, "h1_h": h1_h, "h1_l": h1_l, "h1_c": h1_c, "h1_v": h1_v,
            "h1_m7": h1_m7, "h1_m14": h1_m14, "h1_m25": h1_m25,
            "h1_m99": h1_m99, "h1_m120": h1_m120, "h1_m200": h1_m200,
            "h4_m25": h4_m25, "h4_m99": h4_m99, "k4_map": k4_for_1h,
        }
    return market


def collect(market: dict, top110: set[str], scan_from_ms: int) -> list[dict]:
    btc = market["BTCUSDT"]
    btc_ts_to_idx = {int(ts): idx for idx, ts in enumerate(btc["t"])}
    all_cands = []
    for sym, d in market.items():
        t, o, h, l, c, v = d["t"], d["o"], d["h"], d["l"], d["c"], d["v"]
        m7, m14, m25 = d["m7"], d["m14"], d["m25"]
        m99, m120, m200, v20 = d["m99"], d["m120"], d["m200"], d["v20"]
        hi_long = np.maximum(m99, np.maximum(m120, m200))
        lo_long = np.minimum(m99, np.minimum(m120, m200))
        long_spread = (hi_long - lo_long) / m200 * 100.0
        hi_all6 = np.maximum(hi_long, np.maximum(m7, np.maximum(m14, m25)))
        lo_all6 = np.minimum(lo_long, np.minimum(m7, np.minimum(m14, m25)))
        all6_spread = (hi_all6 - lo_all6) / m200 * 100.0
        slope200 = np.zeros_like(m200)
        slope200[12:] = (m200[12:] - m200[:-12]) / m200[:-12] * 100.0
        dist200 = (c - m200) / m200 * 100.0
        rng = h - l
        close_pos = np.where(rng > 0, (c - l) / np.maximum(rng, 1e-12), 0.0)
        vol_ratio = np.where(v20 > 0, v / np.maximum(v20, 1e-9), 0.0)
        mask = (
            (t >= scan_from_ms)
            & (~np.isnan(m200))
            & (long_spread <= 1.5)
            & (all6_spread <= 2.2)
            & (slope200 >= -0.15) & (slope200 <= 0.40)
            & (dist200 >= 0.05) & (dist200 <= 1.8)
            & (c > hi_long)
            & (c > o) & (close_pos >= 0.65)
            & (m7 > m14) & (m14 >= m25)
            & (vol_ratio >= 1.8)
        )
        for i in np.where(mask)[0]:
            # 只要求下一根開盤存在；持倉若超出資料尾端，回測迴圈再截斷
            if i < 240 or i >= len(c) - 2:
                continue
            if m7[i] <= m7[i - 1] or c[i] <= c[i - 12 : i].max():
                continue
            if not (c[i - 1] <= hi_long[i - 1] * 1.003 or c[i - 2] <= hi_long[i - 2] * 1.003):
                continue
            box_hi = float(h[i - 20 : i].max())
            box_lo = float(l[i - 20 : i].min())
            box_width = (box_hi - box_lo) / float(m200[i]) * 100.0
            if not (0.8 <= box_width <= 4.5):
                continue
            lo_first = float(l[i - 24 : i - 8].min())
            lo_second = float(l[i - 8 : i + 1].min())
            if not (lo_second > lo_first and lo_first < float(m200[i])):
                continue
            k1 = int(d["k1_map"][i])
            if k1 < 205 or np.isnan(d["h1_m200"][k1]):
                continue
            px = float(c[i])
            h1_m7, h1_m14, h1_m25 = float(d["h1_m7"][k1]), float(d["h1_m14"][k1]), float(d["h1_m25"][k1])
            h1_m99, h1_m120, h1_m200 = float(d["h1_m99"][k1]), float(d["h1_m120"][k1]), float(d["h1_m200"][k1])
            h1_hi24 = float(d["h1_h"][k1 - 24 : k1 + 1].max())
            room_1h = (h1_hi24 - px) / px * 100.0
            h1_hi_l = max(h1_m99, h1_m120, h1_m200)
            h1_lo_l = min(h1_m99, h1_m120, h1_m200)
            h1_long_spread = (h1_hi_l - h1_lo_l) / h1_m200 * 100.0
            h1_hl = float(d["h1_l"][k1 - 5 : k1 + 1].min()) > float(d["h1_l"][k1 - 20 : k1 - 5].min())
            h1_slp99 = (h1_m99 - float(d["h1_m99"][k1 - 6])) / float(d["h1_m99"][k1 - 6]) * 100.0
            above_1h_all = px > max(h1_m7, h1_m14, h1_m25, h1_m99, h1_m120, h1_m200)
            dist_h1_m25 = (px - h1_m25) / h1_m25 * 100.0
            b_idx = btc_ts_to_idx.get(int(t[i]), -1)
            rs_3h = 0.0
            rs_24h = 0.0
            if b_idx >= 96:
                rs_3h = (px / float(c[i - 12]) - float(btc["c"][b_idx]) / float(btc["c"][b_idx - 12])) * 100.0
                rs_24h = (px / float(c[i - 96]) - float(btc["c"][b_idx]) / float(btc["c"][b_idx - 96])) * 100.0
            k4 = int(d["k4_map"][k1])
            h4_m25_v = float(d["h4_m25"][k4]) if (k4 >= 25 and not np.isnan(d["h4_m25"][k4])) else float("nan")
            h4_m99_v = float(d["h4_m99"][k4]) if (k4 >= 99 and not np.isnan(d["h4_m99"][k4])) else float("nan")
            h4_above99 = (not np.isnan(h4_m99_v)) and (px > h4_m99_v)
            h4_m25_gt_99 = (not np.isnan(h4_m99_v)) and (not np.isnan(h4_m25_v)) and (h4_m25_v >= h4_m99_v)
            body_pct = (float(c[i]) - float(o[i])) / float(o[i]) * 100.0
            all_cands.append({
                "ts": int(t[i]),
                "symbol": sym,
                "group": "top110" if sym in top110 else "mid80",
                "entry_idx": int(i),
                "h1_entry_idx": k1,
                "signal_close": px,
                "entry_price": float(o[i + 1]),
                "entry_ts": int(t[i + 1]),
                "ma200": float(m200[i]),
                "dist200_pct": float(dist200[i]),
                "long_spread_pct": float(long_spread[i]),
                "all6_spread_pct": float(all6_spread[i]),
                "body_pct": float(body_pct),
                "box_hi": box_hi,
                "box_lo": box_lo,
                "box_width_pct": box_width,
                "vol_ratio": float(vol_ratio[i]),
                "lo_second": lo_second,
                "lo_long": float(lo_long[i]),
                "above_1h_all": above_1h_all,
                "room_1h": room_1h,
                "h1_hi24": h1_hi24,
                "h1_long_spread": h1_long_spread,
                "h1_hl": h1_hl,
                "h1_slp99": h1_slp99,
                "dist_h1_m25": dist_h1_m25,
                "rs_3h": rs_3h,
                "rs_24h": rs_24h,
                "v5_gt_v10": float(d["v5"][i]) > float(d["v10"][i]),
                "h1_m99_gt_200": h1_m99 >= h1_m200,
                "h1_m25": h1_m25,
                "h1_m99": h1_m99,
                "h1_m200": h1_m200,
                "h4_m25": h4_m25_v,
                "h4_m99": h4_m99_v,
                "h4_above99": h4_above99,
                "h4_m25_gt_99": h4_m25_gt_99,
            })
    return all_cands


def passes_v4(s: dict) -> bool:
    return (
        s["above_1h_all"]
        and s["room_1h"] >= 1.1
        and s["h1_hl"]
        and s["h1_long_spread"] <= 3.5
        and s["h1_slp99"] >= -0.05
        and s["dist_h1_m25"] <= 2.5
        and s["v5_gt_v10"]
        and s["h1_m99_gt_200"]
        and s["h4_above99"]
        and s["h4_m25_gt_99"]
        and s["rs_3h"] >= 0.8
        and s["rs_24h"] >= 0.0
        and s["all6_spread_pct"] <= 1.8
        and s["body_pct"] >= 0.20
    )


def simulate(market: dict, all_cands: list[dict], window_start: datetime, window_end: datetime) -> tuple[list[dict], dict]:
    ts_counts = Counter(x["ts"] for x in all_cands)
    start_ms = int(window_start.timestamp() * 1000)
    end_ms = int(window_end.timestamp() * 1000)
    in_win = [s for s in all_cands if start_ms <= s["entry_ts"] < end_ms]
    funnel = {
        "base_15m": len(in_win),
        "after_spike": 0,
        "after_v4": 0,
        "taken": 0,
        "blocked_position": 0,
    }
    trades = []
    last_exit: dict[str, int] = {}
    for sig in sorted(all_cands, key=lambda x: (x["ts"], x["symbol"])):
        near_cnt = ts_counts[sig["ts"]] + ts_counts[sig["ts"] - 900_000] + ts_counts[sig["ts"] - 1800_000]
        spiked = ts_counts[sig["ts"]] >= 6 or near_cnt >= 10
        in_window = start_ms <= sig["entry_ts"] < end_ms
        if spiked:
            continue
        if in_window:
            funnel["after_spike"] += 1
        if not passes_v4(sig):
            continue
        if in_window:
            funnel["after_v4"] += 1
        sym, i = sig["symbol"], sig["entry_idx"]
        if i <= last_exit.get(sym, -1):
            if in_window:
                funnel["blocked_position"] += 1
            continue
        d = market[sym]
        h, l, c, m14, t_arr = d["h"], d["l"], d["c"], d["m14"], d["t"]
        entry = sig["entry_price"]
        raw_stop = min(sig["lo_second"] * 0.998, sig["lo_long"] * 0.990)
        stop = min(entry * (1.0 - 0.014), max(raw_stop, entry * (1.0 - 0.025)))
        risk = entry - stop
        hard_stop = entry - risk * 1.35
        target = entry + risk * 5.0
        hold = 64
        last_i = len(c) - 1
        hold_end = min(i + hold, last_i)
        truncated = hold_end < i + hold
        cur_stop = stop
        be = False
        peak_r = 0.0
        exit_idx = hold_end
        exit_price = float(c[exit_idx])
        reason = "資料截止（未滿16h）" if truncated else "時間到期(16h)"
        cat = "cutdata" if truncated else "time"
        mfe_pct = 0.0
        mae_pct = 0.0
        for j in range(i + 1, hold_end + 1):
            hj, lj, cj = float(h[j]), float(l[j]), float(c[j])
            mfe_pct = max(mfe_pct, (hj - entry) / entry * 100.0)
            mae_pct = min(mae_pct, (lj - entry) / entry * 100.0)
            if not be:
                if lj <= hard_stop:
                    exit_idx, exit_price, reason, cat = j, hard_stop, "硬停損(-1.35R)", "sl"
                    break
                if cj <= stop:
                    exit_idx, exit_price, reason, cat = j, cj, "收盤停損(-1R)", "sl"
                    break
            else:
                if lj <= cur_stop:
                    exit_idx, exit_price, reason, cat = j, cur_stop, "移動保本(+0.30R)", "be"
                    break
            if hj >= target:
                exit_idx, exit_price, reason, cat = j, target, "達標停利(+5.0R)", "tp"
                break
            bar_r = (hj - entry) / risk
            peak_r = max(peak_r, bar_r)
            if peak_r >= 1.3:
                be = True
                cur_stop = max(cur_stop, entry + risk * 0.30)
            if peak_r >= 2.5 and cj < float(m14[j]):
                exit_idx, exit_price, reason, cat = j, cj, "破MA14波段停利", "tp"
                break
            if (j - i) == 24 and peak_r < 0.3 and cj < entry:
                exit_idx, exit_price, reason, cat = j, cj, "6h停滯剪枝", "cut"
                break
        else:
            if truncated:
                reason, cat = "資料截止（未滿16h）", "cutdata"
        last_exit[sym] = exit_idx
        if not in_window:
            continue
        gross = (exit_price - entry) / entry * 100.0
        net = gross - FEE
        r_net = (exit_price - entry - entry * FEE / 100.0) / risk
        tr = dict(sig)
        tr.update({
            "stop_price": stop,
            "target_price": target,
            "risk_pct": risk / entry * 100.0,
            "exit_idx": exit_idx,
            "exit_ts": int(t_arr[exit_idx]),
            "exit_price": exit_price,
            "entry_dt": datetime.fromtimestamp(sig["entry_ts"] / 1000, TZ).strftime("%Y-%m-%d %H:%M"),
            "exit_time": datetime.fromtimestamp(int(t_arr[exit_idx]) / 1000, TZ).strftime("%Y-%m-%d %H:%M"),
            "gross_pct": gross,
            "net_pct": net,
            "r_net": r_net,
            "mfe_pct": mfe_pct,
            "mae_pct": mae_pct,
            "reason": reason,
            "cat": cat,
            "side": "做多",
        })
        trades.append(tr)
        funnel["taken"] += 1
    return trades, funnel


def metrics(trades: list[dict]) -> dict:
    n = len(trades)
    if n == 0:
        return {"n": 0, "wins": 0, "wr": 0.0, "net": 0.0, "gross": 0.0, "r": 0.0,
                "avg": 0.0, "avg_r": 0.0, "max_loss": 0.0, "max_loss_r": 0.0, "mdd": 0.0}
    wins = sum(1 for x in trades if x["net_pct"] > 0)
    net = sum(x["net_pct"] for x in trades)
    gross = sum(x["gross_pct"] for x in trades)
    rsum = sum(x["r_net"] for x in trades)
    worst = min(trades, key=lambda x: x["net_pct"])
    eq = pk = mdd = 0.0
    for x in sorted(trades, key=lambda z: (z["exit_ts"], z["symbol"])):
        eq += x["net_pct"]
        pk = max(pk, eq)
        mdd = min(mdd, eq - pk)
    return {
        "n": n, "wins": wins, "wr": wins / n * 100.0,
        "net": net, "gross": gross, "r": rsum,
        "avg": net / n, "avg_r": rsum / n,
        "max_loss": worst["net_pct"], "max_loss_r": worst["r_net"],
        "max_loss_sym": worst["symbol"], "max_loss_dt": worst["entry_dt"],
        "mdd": mdd,
    }


def draw_btc_context(btc: dict, out_path: Path, btc_chg: float, window_start: datetime, window_end: datetime) -> None:
    start_ms = int(window_start.timestamp() * 1000)
    end_ms = int(window_end.timestamp() * 1000)
    t = btc["t"]
    sel = np.where((t >= start_ms - 3 * 86400_000) & (t < end_ms))[0]
    if len(sel) < 10:
        return
    # 用 1H 收線比較乾淨
    h1_sel = [k for k, ts in enumerate(btc["h1_t"]) if start_ms - 5 * 86400_000 <= int(ts) < end_ms]
    if len(h1_sel) < 10:
        return
    a0, a1 = h1_sel[0], h1_sel[-1]
    xs = list(range(a1 - a0 + 1))
    o, h, l, c = btc["h1_o"][a0:a1+1], btc["h1_h"][a0:a1+1], btc["h1_l"][a0:a1+1], btc["h1_c"][a0:a1+1]
    tt = btc["h1_t"][a0:a1+1]
    fig, ax = plt.subplots(figsize=(14.2, 5.2), facecolor="#0c1210")
    ax.set_facecolor("#101814")
    ax.tick_params(colors="#8aa193", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a3a33")
    for k in xs:
        col = "#3dba7a" if c[k] >= o[k] else "#e35d5d"
        ax.vlines(k, l[k], h[k], color=col, lw=0.7)
        y0, y1 = min(o[k], c[k]), max(o[k], c[k])
        if y1 == y0:
            y1 = y0 * 1.0001
        ax.add_patch(Rectangle((k - 0.35, y0), 0.7, y1 - y0, facecolor=col, edgecolor=col, lw=0.2))
    ax.plot(xs, btc["h1_m99"][a0:a1+1], color="#ab47bc", lw=1.2, label="1H MA99")
    ax.plot(xs, btc["h1_m200"][a0:a1+1], color="#ffffff", lw=1.5, label="1H MA200")
    # 標回測窗起點
    start_x = next((k for k, ts in enumerate(tt) if int(ts) >= start_ms), 0)
    ax.axvline(start_x, color="#79c0ff", ls="--", lw=1.0)
    ax.set_title(
        f"BTCUSDT 1H 背景  {window_start.strftime('%Y-%m-%d')}～{(window_end - timedelta(minutes=15)).strftime('%m-%d')} 漲跌 {btc_chg:+.2f}%（台北時間）",
        color="#e8f0ea", fontsize=12,
    )
    ax.legend(loc="upper right", frameon=False, labelcolor="#c8d5cc")
    step = max(1, len(xs) // 8)
    ticks = list(range(0, len(xs), step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([datetime.fromtimestamp(int(tt[k]) / 1000, TZ).strftime("%m-%d %H:%M") for k in ticks], color="#8aa193")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_report(trades: list[dict], meta: dict, out_html: Path) -> None:
    m = meta["metrics"]
    rows = []
    cards = []
    for i, tr in enumerate(trades, 1):
        cls = "pnl-win" if tr["net_pct"] > 0 else "pnl-loss"
        rows.append(
            "<tr>"
            f"<td>{i}</td><td>{tr['entry_dt']}</td><td>{tr['exit_time']}</td>"
            f"<td><b>{html.escape(tr['symbol'])}</b></td><td>做多</td>"
            f"<td>{tr['entry_price']:.6g}</td><td>{tr['exit_price']:.6g}</td>"
            f"<td>{tr['stop_price']:.6g}</td>"
            f"<td class='{cls}'><b>{tr['net_pct']:+.2f}%</b></td>"
            f"<td class='{cls}'>{tr['r_net']:+.2f} R</td>"
            f"<td>{html.escape(tr['reason'])}</td>"
            "</tr>"
        )
        cards.append(
            f"<article class='trade-card'><h3>#{i} {html.escape(tr['symbol'])} 做多 "
            f"<span class='{cls}'>{tr['net_pct']:+.2f}% ({tr['r_net']:+.2f}R)</span></h3>"
            f"<p class='muted'>{tr['entry_dt']} 進 {tr['entry_price']:.6g} → {tr['exit_time']} 出 {tr['exit_price']:.6g} · {html.escape(tr['reason'])}</p>"
            f"<img src='{tr['img_file']}' alt='{html.escape(tr['symbol'])}'/>"
            "</article>"
        )
    if not trades:
        rows.append("<tr><td colspan='10'>這個區間沒有任何一筆同時滿足全部進場條件。</td></tr>")
        cards.append("<p class='muted'>沒有進場，因此沒有可標進出場的個股 K 線。下方是同期 BTC 1 小時圖，用來說明策略為什麼空手。</p>")

    page = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>V4 回測 2026-11-03～2026-12-02（台北時間）</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0b0e11;color:#e6edf3;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans TC",sans-serif}}
.page{{max-width:1040px;margin:0 auto;padding:16px 12px 48px}}
h1{{font-size:22px;margin:0 0 8px}} h2{{font-size:16px;margin:22px 0 8px}}
.muted{{color:#8b949e;font-size:13px;line-height:1.65}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:12px 0}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:10px 12px}}
.card span{{color:#8b949e;font-size:12px}} .card b{{display:block;font-size:20px;margin-top:4px}}
.pnl-win{{color:#3ddc68}} .pnl-loss{{color:#ff7b72}}
ol{{color:#c9d1d9;font-size:14px;line-height:1.65}}
code{{background:#0d1117;padding:1px 5px;border-radius:4px;color:#79c0ff}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;background:#0d1117;border:1px solid #21262d}}
th,td{{padding:7px 8px;border-bottom:1px solid #21262d;text-align:left;white-space:nowrap}}
th{{background:#161b22;color:#8b949e}}
.tbl{{overflow-x:auto}}
img{{width:100%;height:auto;border-radius:10px;background:#101814}}
.trade-card{{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:12px;margin:12px 0}}
.trade-card h3{{margin:0 0 6px;font-size:16px}}
</style>
</head>
<body>
<div class="page">
  <h1>{html.escape(meta['title'])}</h1>
  <p class="muted">只回測、沒有下單。標的是幣安 USDT 永續，24 小時連續交易，不套用台股 09:00–13:30。{html.escape(meta['data_note'])}。實際進場窗：{meta['entry_from']} ～ {meta['entry_to']}。K 線最後一根已收盤：{meta['last_bar']}（台北時間）。BTC 同期間漲跌 {meta['btc_chg']:+.2f}%。</p>

  <h2>1. 觸發規則</h2>
  <ol>
    <li><b>時間框架</b>：訊號用 15 分 K；結構確認用由 15 分 K 合成的 1 小時與 4 小時均線。只做多。</li>
    <li><b>標的</b>：回測當下幣安 USDT 永續流動性前 {meta['n_syms']} 檔（排除 USDCUSDT、BTCDOMUSDT）。同幣上一筆還沒出場前不重複進場。</li>
    <li><b>15 分進場條件</b>（全部要成立，且對齊上一根剛突破）：
      MA99/120/200 黏度 ≤ 1.5%；六線（7/14/25/99/120/200）黏度 ≤ 1.8%；MA200 近 12 根斜率在 -0.15%～+0.40%；前 20 根箱體振幅 0.8%～4.5%，且低點墊高（近 8 根低點高於更早 16 根低點，前段低點在 MA200 之下）；收盤站上長均帶與近 12 根收盤高、離 MA200 在 +0.05%～+1.8%；MA7 &gt; MA14 ≥ MA25 且 MA7 上升；陽線實體收在振幅上方 65% 以上，實體漲幅 ≥ 0.20%；量 ≥ 1.8 倍 20 均量，且 Vol MA5 &gt; Vol MA10。同一根 ≥ 6 檔，或含過去 30 分鐘合計 ≥ 10 檔一起噴出，整段跳過（不看未來）。</li>
    <li><b>1 小時條件</b>：價格高於 1H MA7/14/25/99/120/200；1H MA99 ≥ 1H MA200；長均黏度 ≤ 3.5%；1H MA99 近 6 根斜率 ≥ -0.05%；近 6 根低點高於更早 15 根低點；距 1H 近 24 根高點 ≥ 1.1%；離 1H MA25 ≤ 2.5%。</li>
    <li><b>4 小時與相對強弱</b>：價格 &gt; 4H MA99，且 4H MA25 ≥ 4H MA99；近 3 小時相對 BTC ≥ +0.8%；近 24 小時相對 BTC ≥ 0%。</li>
    <li><b>成交</b>：上述條件用該根 15 分<b>收盤</b>確認，下一根 15 分<b>開盤價</b>進場。每筆扣 0.12%（雙邊手續費與滑價）。</li>
    <li><b>停損</b>：初始停損取 min(近段低點×0.998, 長均下緣×0.990)，並夾在進場價下方 1.4%～2.5%。未保本前，15 分收盤跌破停損線才出場；盤中若打到 -1.35R 則硬停損。</li>
    <li><b>停利</b>：浮盈達 1.3R 把停損推到 +0.30R；持倉最高浮盈達 2.5R 之後，收盤跌破 15 分 MA14 就停利；價格觸及 +5.0R 停利。</li>
    <li><b>時間出場</b>：最長持有 64 根 15 分 K（約 16 小時）。進場滿 24 根（6 小時）若最高浮盈仍不到 +0.3R 且收盤仍虧損，提前剪枝。資料尾端若不夠 16 小時，用最後一根已收盤價結算並標成「資料截止」。</li>
  </ol>

  <h2>2. 結果</h2>
  <div class="cards">
    <div class="card"><span>交易筆數</span><b>{m['n']}</b></div>
    <div class="card"><span>勝率（淨額&gt;0）</span><b>{m['wr']:.1f}%</b><span>{m['wins']} 勝 / {m['n']-m['wins']} 敗</span></div>
    <div class="card"><span>總報酬（淨，單利加總）</span><b class="{'pnl-win' if m['net']>=0 else 'pnl-loss'}">{m['net']:+.2f}%</b><span>毛額 {m['gross']:+.2f}%</span></div>
    <div class="card"><span>總 R（淨）</span><b class="{'pnl-win' if m['r']>=0 else 'pnl-loss'}">{m['r']:+.2f} R</b></div>
    <div class="card"><span>平均每筆</span><b>{m['avg']:+.2f}%</b><span>{m['avg_r']:+.2f} R</span></div>
    <div class="card"><span>最大單筆虧損</span><b class="pnl-loss">{m['max_loss']:+.2f}%</b><span>{meta['max_loss_label']}</span></div>
    <div class="card"><span>最大回撤（逐筆淨額累計）</span><b class="pnl-loss">{m['mdd']:.2f}%</b></div>
  </div>
  <p class="muted">15 分突破候選 {meta['funnel']['base_15m']} 筆，去掉齊插針後 {meta['funnel']['after_spike']} 筆，通過全部 V4 條件 {meta['funnel']['after_v4']} 筆，實際進場 {meta['funnel']['taken']} 筆（同幣未平倉擋下 {meta['funnel']['blocked_position']} 筆）。</p>
  <div class="tbl"><table>
    <thead><tr><th>#</th><th>進場（台北）</th><th>出場（台北）</th><th>標的</th><th>方向</th><th>進場價</th><th>出場價</th><th>停損價</th><th>淨損益</th><th>淨 R</th><th>出場原因</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></div>

  <h2>3. K 線（進場 ▲、出場 ✕）</h2>
  <h3>BTC 同期背景</h3>
  <img src="img/btc_1h_context.png" alt="BTC 1H"/>
  {''.join(cards)}

  <h2>4. 結論</h2>
  <p>{html.escape(meta['conclusion'])}</p>
</div>
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")
    rel = out_html.parent.relative_to(REPO).as_posix()
    raw = f"https://raw.githubusercontent.com/yubogoodman-droid/NQ/{m6.git_branch()}/{rel}/"
    view = page.replace("src='img/", f"src='{raw}img/").replace('src="img/', f'src="{raw}img/')
    out_html.with_name("view.html").write_text(view, encoding="utf-8")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-03")
    ap.add_argument("--end", default="2026-12-02", help="含這一天（台北時間）")
    ap.add_argument("--out", default="docs/binance-15m-ma200-1m/index.html")
    ap.add_argument("--months", default="2026-10,2026-11")
    ap.add_argument("--cache", default="/tmp/binance_15m_1m_cache")
    ap.add_argument("--prefix", default="m1")
    ap.add_argument("--label", default="這個月")
    args = ap.parse_args()

    window_start = datetime.fromisoformat(args.start).replace(tzinfo=TZ)
    window_end_day = datetime.fromisoformat(args.end).replace(tzinfo=TZ)
    window_end = window_end_day + timedelta(days=1)
    months = [x.strip() for x in args.months.split(",") if x.strip()]

    m6.setup_cjk()
    files, top110, data_note = ensure_cache(190, months=months, cache_dir=Path(args.cache))
    market = load_market(files)
    if "BTCUSDT" not in market:
        print("BTCUSDT 資料不足，無法回測")
        return 1
    btc = market["BTCUSDT"]
    first_open = datetime.fromtimestamp(int(btc["t"][0]) / 1000, TZ)
    last_open = datetime.fromtimestamp(int(btc["t"][-1]) / 1000, TZ)
    last_close = last_open + timedelta(minutes=15)
    start_ms = int(window_start.timestamp() * 1000)
    end_ms = int(window_end.timestamp() * 1000)
    in_win = np.where((btc["t"] >= start_ms) & (btc["t"] < end_ms))[0]
    if len(in_win) == 0:
        print(f"BTC 在指定區間沒有 K 線。快取第一根 {first_open}，最後一根 {last_close}")
        return 1
    btc_chg = (float(btc["c"][in_win[-1]]) / float(btc["c"][in_win[0]]) - 1.0) * 100.0
    covered_from = datetime.fromtimestamp(int(btc["t"][in_win[0]]) / 1000, TZ)

    scan_from = int((window_start - timedelta(days=20)).timestamp() * 1000)
    cands = collect(market, top110, scan_from)
    trades, funnel = simulate(market, cands, window_start, window_end)
    m = metrics(trades)

    out_html = (REPO / args.out).resolve()
    img_dir = out_html.parent / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    for p in img_dir.glob("*.png"):
        p.unlink()
    draw_btc_context(btc, img_dir / "btc_1h_context.png", btc_chg, window_start, window_end)
    for i, tr in enumerate(trades, 1):
        stamp = tr["entry_dt"].replace("-", "").replace(" ", "_").replace(":", "")
        fname = f"{args.prefix}_{i:02d}_{tr['symbol']}_{stamp}.png"
        tr["img_file"] = f"img/{fname}"
        m6.draw_dual_chart_v4(tr["symbol"], market[tr["symbol"]], tr, i, img_dir / fname)

    by_month = defaultdict(list)
    for tr in trades:
        by_month[tr["entry_dt"][:7]].append(tr)
    month_bits = []
    for ym in sorted(by_month):
        arr = by_month[ym]
        month_bits.append(f"{ym} {len(arr)} 筆 {sum(x['net_pct'] for x in arr):+.2f}%")

    if m["n"] == 0:
        conclusion = (
            f"{args.label}是空手，沒有虧損也沒有獲利。BTC 同期 {btc_chg:+.2f}%，"
            f"15 分突破候選有 {funnel['base_15m']} 筆，通過全部 V4 條件的只有 {funnel['after_v4']} 筆。"
        )
        max_loss_label = "無交易"
    else:
        losers = [x for x in trades if x["net_pct"] < 0]
        loss_sum = sum(x["net_pct"] for x in losers)
        by_reason = defaultdict(float)
        for x in losers:
            by_reason[x["reason"]] += x["net_pct"]
        worst_reason = min(by_reason.items(), key=lambda kv: kv[1])[0] if by_reason else "無"
        conclusion = (
            f"{args.label}淨額 {m['net']:+.2f}%（{m['r']:+.2f} R），勝率 {m['wr']:.1f}%。"
            f"虧損單合計 {loss_sum:+.2f}%，主要出在「{worst_reason}」。"
            f"最大單筆是 {m['max_loss_sym']} {m['max_loss_dt']} 的 {m['max_loss']:+.2f}%。"
            f"分月：{'；'.join(month_bits)}。"
        )
        max_loss_label = f"{m['max_loss_r']:+.2f} R · {m['max_loss_sym']}"

    entry_to = (window_end - timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M")
    meta = {
        "metrics": m,
        "funnel": funnel,
        "data_note": data_note + f"。BTC 快取自 {first_open.strftime('%Y-%m-%d %H:%M')}，區間內第一根 {covered_from.strftime('%Y-%m-%d %H:%M')}",
        "title": f"V4 策略回測：{window_start.strftime('%Y-%m-%d')} ～ {window_end_day.strftime('%Y-%m-%d')}（台北時間）",
        "entry_from": window_start.strftime("%Y-%m-%d %H:%M"),
        "entry_to": entry_to,
        "last_bar": last_close.strftime("%Y-%m-%d %H:%M"),
        "btc_chg": btc_chg,
        "n_syms": len(market),
        "conclusion": conclusion,
        "max_loss_label": max_loss_label,
    }
    write_report(trades, meta, out_html)
    clean = []
    for tr in trades:
        clean.append({k: (None if isinstance(v, float) and (np.isnan(v)) else v) for k, v in tr.items() if k not in ("box_hi",)})
    (out_html.parent / "hits.json").write_text(json.dumps({"meta": {k: meta[k] for k in meta if k != "metrics"}, "metrics": m, "trades": clean}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"metrics": m, "funnel": funnel, "btc_chg": btc_chg, "last_bar": meta["last_bar"], "n_syms": len(market), "n_trades": len(trades)}, ensure_ascii=False, indent=2))
    for tr in trades:
        print(f"{tr['entry_dt']} {tr['symbol']} {tr['side']} in={tr['entry_price']:.6g} out={tr['exit_price']:.6g} net={tr['net_pct']:+.2f}% {tr['r_net']:+.2f}R {tr['reason']} exit={tr['exit_time']}")
    print("HTML", out_html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
