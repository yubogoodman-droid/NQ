#!/usr/bin/env python3
"""離線測試：多空微發散站上／跌破 MA200。不打幣安、不送通知。"""
from __future__ import annotations

import json
import sys
import tempfile
import urllib.error
import urllib.request
from email.message import EmailMessage
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import watch_binance_ma_fan as fan  # noqa: E402
from watch_binance_ma_fan import (  # noqa: E402
    MIN_BARS,
    check_signal,
    fetch_klines,
    format_alert,
    interval_ms,
    iter_signals,
    load_csv_candles,
    load_state,
    maybe_alert,
    parse_klines,
    rolling_sma,
    save_state,
    scan_csv,
    simulate_trade,
)


def interp(points, n):
    pts = list(points)
    if pts[0][0] != 0:
        pts = [(0, pts[0][1])] + pts
    if pts[-1][0] != n - 1:
        pts = pts + [(n - 1, pts[-1][1])]
    closes = []
    j = 0
    for i in range(n):
        while j + 1 < len(pts) and pts[j + 1][0] < i:
            j += 1
        i0, p0 = pts[j]
        i1, p1 = pts[min(j + 1, len(pts) - 1)]
        if i1 == i0:
            closes.append(p0)
        else:
            closes.append(p0 + (p1 - p0) * (i - i0) / (i1 - i0))
    return closes


def make_closes():
    """高檔 → 回檔 → 拉回 MA200。第 286 根同時滿足 balanced 與 sniper 的多頭條件。"""
    return interp([(0, 102.0), (40, 103.0), (210, 96.0), (310, 101.0), (339, 101.0)], 340)


SIGNAL_AT = 286


def make_candles(closes, boost_at=None, boost=2800.0, rng=0.004, start_ms=1_700_000_000_000):
    vols = [1000.0] * len(closes)
    if boost_at is not None:
        vols[boost_at] = boost
    out = []
    for i, c in enumerate(closes):
        out.append({
            "ts": start_ms + i * 300_000,
            "o": c,
            "h": c * (1.0 + rng),
            "l": c * (1.0 - rng),
            "c": c,
            "v": vols[i],
        })
    return out


def long_book():
    closes = make_closes()
    return make_candles(closes, boost_at=SIGNAL_AT)


def test_rolling_sma_and_interval() -> None:
    sma = rolling_sma([2.0, 4.0, 6.0, 8.0], 2)
    assert sma[0] is None
    assert abs(sma[1] - 3.0) < 1e-9
    assert abs(sma[3] - 7.0) < 1e-9
    assert interval_ms("5m") == 300_000
    assert interval_ms("1h") == 3_600_000
    assert interval_ms("2h") == 7_200_000


def test_long_signal_has_no_lookahead_and_rejects_later_bars() -> None:
    full = long_book()
    cut = full[: SIGNAL_AT + 1]
    at_bar = check_signal(full, preset_name="balanced", idx=SIGNAL_AT)
    at_end = check_signal(cut, preset_name="balanced", idx=-1)
    assert at_bar is not None and at_end is not None
    assert at_bar["side"] == at_end["side"] == "LONG"
    assert at_bar["price"] == at_end["price"] == 99.8
    assert abs(at_bar["spread"] - at_end["spread"]) < 1e-9
    assert at_bar["sl"] < at_bar["price"] < at_bar["be_trigger"]
    assert at_bar["trail_ma"] == "MA14"
    # 後面的 K 還在，不該把已經走完的第一波再報一次，也不該用未來價格改寫第 286 根。
    assert check_signal(full, preset_name="balanced", idx=-1) is None
    assert check_signal(full, preset_name="balanced", idx=SIGNAL_AT + 8) is None
    sniper = check_signal(cut, preset_name="sniper", idx=-1)
    assert sniper is not None and sniper["side"] == "LONG" and sniper["trail_ma"] == "MA25"


def test_volume_filter_splits_presets_and_dry_tape_is_rejected() -> None:
    closes = make_closes()[: SIGNAL_AT + 1]
    mid = make_candles(closes, boost_at=SIGNAL_AT, boost=1100.0)
    assert check_signal(mid, preset_name="balanced")["side"] == "LONG"
    assert check_signal(mid, preset_name="sniper") is None

    dry = make_candles(closes, boost_at=SIGNAL_AT, boost=1000.0)
    for i in range(len(dry) - 25, len(dry) - 3):
        dry[i] = dict(dry[i], v=4000.0)
    assert check_signal(dry, preset_name="balanced") is None


def test_short_signal_and_long_only_switch() -> None:
    mirrored = [200.0 - c for c in make_closes()]
    candles = make_candles(mirrored, boost_at=SIGNAL_AT)
    sig = check_signal(candles, preset_name="balanced", enable_short=True, idx=SIGNAL_AT)
    assert sig is not None and sig["side"] == "SHORT"
    assert sig["price"] == 100.2
    assert sig["sl"] > sig["price"] > sig["be_trigger"]
    assert check_signal(candles, preset_name="balanced", enable_short=False, idx=SIGNAL_AT) is None
    text = format_alert("SOXSUSDT", "5m", sig, "balanced")
    assert "🔴 做空" in text
    assert "站回 MA14" in text
    assert "100.2000" in text

    long_sig = check_signal(long_book(), preset_name="balanced", idx=SIGNAL_AT)
    long_text = format_alert("SOXSUSDT", "5m", long_sig, "balanced")
    assert "🟢 做多" in long_text
    assert "跌破 MA14" in long_text
    assert "收盤價: 99.8000" in long_text
    assert "2023-11-16 06:03" in long_text  # 1_700_000_000_000 + 286*300_000 ms，UTC+8


def test_open_candle_is_dropped_before_the_signal_can_fire() -> None:
    cut = long_book()[: SIGNAL_AT + 1]
    now_ms = cut[-1]["ts"] + 10_000  # 這根 K 理論上 5 分鐘後才收
    raw = []
    for i, c in enumerate(cut):
        close_ts = c["ts"] + 300_000 - 1
        if i == len(cut) - 1:
            close_ts = now_ms + 60_000
        raw.append([str(c["ts"]), str(c["o"]), str(c["h"]), str(c["l"]), str(c["c"]), str(c["v"]), str(close_ts)])
    closed = parse_klines(raw, now_ms)
    assert len(closed) == len(cut) - 1
    assert check_signal(closed, preset_name="balanced", idx=-1) is None
    # 收盤時間已過的同一份資料要留著，而且訊號還在。
    raw[-1][6] = str(now_ms - 1)
    kept = parse_klines(raw, now_ms)
    assert len(kept) == len(cut)
    assert check_signal(kept, preset_name="balanced", idx=-1)["side"] == "LONG"


def test_cooldown_same_bar_and_state_file() -> None:
    candles = long_book()[: SIGNAL_AT + 1]
    bar_ms = interval_ms("5m")
    sig, bars, alerts, reason = maybe_alert("SOXSUSDT", candles, "balanced", True, {}, {}, bar_ms)
    assert reason == "alert" and sig["side"] == "LONG"

    again, bars2, alerts2, reason2 = maybe_alert("SOXSUSDT", candles, "balanced", True, bars, alerts, bar_ms)
    assert reason2 == "same_bar" and again is None
    assert alerts2 == alerts

    nudged = [dict(c) for c in candles]
    nudged[-1] = dict(nudged[-1], ts=nudged[-1]["ts"] + 15 * bar_ms)
    blocked, _, _, reason3 = maybe_alert("SOXSUSDT", nudged, "balanced", True, bars, alerts, bar_ms)
    assert reason3 == "cooldown" and blocked is None

    released = [dict(c) for c in candles]
    released[-1] = dict(released[-1], ts=released[-1]["ts"] + 16 * bar_ms)
    fired, _, _, reason4 = maybe_alert("SOXSUSDT", released, "balanced", True, bars, alerts, bar_ms)
    assert reason4 == "alert" and fired["side"] == "LONG"

    short, bars_s, alerts_s, reason_s = maybe_alert("SOXSUSDT", candles[:100], "balanced", True, {}, {}, bar_ms)
    assert reason_s == "short_history" and short is None and bars_s == {} and alerts_s == {}

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.json"
        save_state(path, bars, alerts)
        loaded_bars, loaded_alerts = load_state(path)
        assert loaded_bars == {k: int(v) for k, v in bars.items()}
        assert loaded_alerts["SOXSUSDT|LONG"] == alerts["SOXSUSDT|LONG"]
        path.write_text("{", encoding="utf-8")
        assert load_state(path) == ({}, {})


def test_csv_scan_finds_the_one_long() -> None:
    candles = long_book()
    hits = scan_csv(candles, "balanced", interval="5m")
    assert len(hits) == 1
    assert hits[0]["side"] == "LONG"
    assert hits[0]["ts"] == candles[SIGNAL_AT]["ts"]
    assert len(candles) > MIN_BARS

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bars.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write("open_time,open,high,low,close,volume\n")
            for c in candles:
                f.write(f"{c['ts']},{c['o']},{c['h']},{c['l']},{c['c']},{c['v']}\n")
        loaded = load_csv_candles(str(path))
        assert scan_csv(loaded, "sniper")[0]["side"] == "LONG"
        bad = Path(tmp) / "bad.csv"
        bad.write_text("datetime,close\n1,2\n", encoding="utf-8")
        try:
            load_csv_candles(str(bad))
        except SystemExit as e:
            assert "open_time" in str(e)
        else:
            raise AssertionError("missing columns should exit")


def test_fetch_falls_back_after_451_and_then_stays_there() -> None:
    calls = []

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            row = [1_700_000_000_000, "1", "2", "0.5", "1.5", "10", 1_700_000_299_999]
            return json.dumps([row]).encode()

    def fake_urlopen(req, timeout=10):
        calls.append(req.full_url)
        if "fapi.binance.com" in req.full_url:
            raise urllib.error.HTTPError(
                req.full_url, 451, "Unavailable", EmailMessage(), None
            )
        return FakeResp()

    old = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    fan._api_host = fan.API_HOSTS[0]
    fan._announced_fallback = False
    try:
        candles = fetch_klines("SOXSUSDT", now_ms=1_700_000_300_000)
        assert len(candles) == 1 and candles[0]["c"] == 1.5
        assert calls[0].startswith("https://fapi.binance.com/")
        assert calls[1].startswith("https://www.binance.com/")
        calls.clear()
        fetch_klines("SOXSUSDT", now_ms=1_700_000_300_000)
        assert len(calls) == 1 and calls[0].startswith("https://www.binance.com/")
    finally:
        urllib.request.urlopen = old
        fan._api_host = fan.API_HOSTS[0]
        fan._announced_fallback = False


def _flat_candles(prices, ma14):
    start = 1_700_000_000_000
    candles = []
    for i, c in enumerate(prices):
        candles.append({
            "ts": start + i * 300_000,
            "o": c, "h": c, "l": c, "c": c, "v": 1.0,
        })
    series = {"ma": {14: list(ma14), 25: list(ma14)}}
    return candles, series


def test_iter_signals_matches_bar_by_bar_check() -> None:
    full = long_book()
    _series, found = iter_signals(full, "balanced", True, "5m")
    manual = [i for i in range(len(full)) if check_signal(full, preset_name="balanced", idx=i)]
    assert [s["idx"] for s in found] == manual
    assert SIGNAL_AT in manual
    mirrored = make_candles([200.0 - c for c in make_closes()], boost_at=SIGNAL_AT)
    _s2, shorts = iter_signals(mirrored, "balanced", True, "5m")
    assert any(s["idx"] == SIGNAL_AT and s["side"] == "SHORT" for s in shorts)


def test_simulate_stop_gap_trail_and_breakeven() -> None:
    # 跳空穿停損，用開盤價出
    candles, series = _flat_candles([100, 97, 96], [99, 99, 99])
    candles[1]["o"] = 97
    candles[1]["h"] = 97.2
    candles[1]["l"] = 96.5
    sig = {"side": "LONG", "price": 100.0, "sl": 99.0, "be_trigger": 103.0, "trail_ma": "MA14"}
    out = simulate_trade(candles, series, 0, sig)
    assert out["reason"] == "stop" and out["exit_px"] == 97 and out["exit_idx"] == 1

    # 先收在 MA14 上，下一根收盤跌破才移動停利；中間沒刺到停損
    prices = [100, 101, 100.4, 99.2]
    ma = [99.5, 100.2, 100.0, 100.0]
    candles, series = _flat_candles(prices, ma)
    for i, (h, l) in enumerate(((100.2, 99.8), (101.2, 100.6), (100.8, 100.1), (100.3, 99.0))):
        candles[i]["h"] = h
        candles[i]["l"] = l
        candles[i]["o"] = prices[i]
    sig = {"side": "LONG", "price": 100.0, "sl": 98.0, "be_trigger": 104.0, "trail_ma": "MA14"}
    out = simulate_trade(candles, series, 0, sig)
    assert out["reason"] == "trail" and out["exit_idx"] == 3 and abs(out["exit_px"] - 99.2) < 1e-9

    # +1.5R 那根沒停損，下一根才把停損掛在進場價
    prices = [100, 103.2, 100.4]
    ma = [99, 99, 99]
    candles, series = _flat_candles(prices, ma)
    candles[1].update(o=100.5, h=104.0, l=100.2, c=103.2)
    candles[2].update(o=103.0, h=103.1, l=99.4, c=100.4)
    sig = {"side": "LONG", "price": 100.0, "sl": 98.0, "be_trigger": 103.0, "trail_ma": "MA14"}
    out = simulate_trade(candles, series, 0, sig)
    assert out["reason"] == "be" and out["exit_idx"] == 2 and out["exit_px"] == 100.0


def test_cheap_price_formatting_and_error_payload() -> None:
    assert format_alert(
        "X",
        "5m",
        {
            "side": "LONG",
            "ts": 0,
            "price": 0.00001234,
            "ma200": 0.000012,
            "ext200": 1.2,
            "spread": 1.5,
            "vol_ratio": 1.4,
            "atr_pct": 0.5,
            "sl": 0.000011,
            "be_trigger": 0.000014,
            "trail_ma": "MA14",
        },
        "balanced",
    ).split("\n")[2].startswith("收盤價: 0.00001234")
    try:
        parse_klines({"code": -1121, "msg": "Invalid symbol."}, 0)
    except RuntimeError as e:
        assert "Invalid symbol" in str(e)
    else:
        raise AssertionError("binance error payload should raise")


if __name__ == "__main__":
    test_rolling_sma_and_interval()
    test_long_signal_has_no_lookahead_and_rejects_later_bars()
    test_volume_filter_splits_presets_and_dry_tape_is_rejected()
    test_short_signal_and_long_only_switch()
    test_open_candle_is_dropped_before_the_signal_can_fire()
    test_cooldown_same_bar_and_state_file()
    test_csv_scan_finds_the_one_long()
    test_fetch_falls_back_after_451_and_then_stays_there()
    test_iter_signals_matches_bar_by_bar_check()
    test_simulate_stop_gap_trail_and_breakeven()
    test_cheap_price_formatting_and_error_payload()
    print("ALL TESTS PASSED")
