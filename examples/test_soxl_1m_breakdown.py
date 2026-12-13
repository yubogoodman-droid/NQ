#!/usr/bin/env python3
"""離線測試：1 分短均線束起跌空。不打網路。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from soxl_1m_breakdown import indicators, signal_at, simulate, sma  # noqa: E402


def make_shelf(
    *,
    vol_mult: float = 3.0,
    close_at: float = 101.05,
    high: float = 101.75,
    low: float = 100.90,
) -> dict:
    """前段墊高，讓短均線在慢線上面擠在一起，第 255 根打穿短均線束。"""
    n = 320
    c = np.full(n, 100.0, dtype=np.float64)
    c[180:230] = 101.0
    c[230:256] = 101.6
    c[255] = close_at
    c[256:] = close_at
    o = np.concatenate([[c[0]], c[:-1]])
    o[255] = 101.6
    h = np.maximum(o, c) + 0.04
    l = np.minimum(o, c) - 0.04
    h[255] = high
    l[255] = low
    v = np.full(n, 1000.0, dtype=np.float64)
    v[255] = 1000.0 * vol_mult
    t = np.arange(n, dtype=np.int64) * 60_000 + 1_760_000_000_000
    return {"t": t, "o": o, "h": h, "l": l, "c": c, "v": v}


def test_sma() -> None:
    m = sma(np.array([2.0, 4.0, 6.0, 8.0]), 2)
    assert np.isnan(m[0])
    assert abs(m[1] - 3.0) < 1e-9
    assert abs(m[3] - 7.0) < 1e-9


def test_impulse_bar_is_a_signal() -> None:
    d = indicators(make_shelf())
    sig = signal_at(d, 255)
    assert sig is not None, "打穿短均線束、收在下緣、放量，應該是起跌"
    assert sig["entry"] < sig["stop"]
    assert 0.12 <= sig["risk_pct"] <= 1.6
    # 前一根還在束上，不是訊號
    assert signal_at(d, 254) is None


def test_rejects_quiet_bar_upper_close_and_chase() -> None:
    quiet = indicators(make_shelf(vol_mult=1.1))
    assert signal_at(quiet, 255) is None

    upper = indicators(make_shelf(close_at=101.55, high=101.80, low=101.20))
    assert signal_at(upper, 255) is None

    # 收盤已經掉到慢線下面，是追空不是起跌
    chase = indicators(make_shelf(close_at=100.20, high=101.70, low=100.05))
    assert signal_at(chase, 255) is None


def test_reclaim_scratches_the_short() -> None:
    raw = make_shelf()
    raw["c"][256:] = 101.7
    raw["o"][256:] = 101.2
    raw["h"][256:] = 101.8
    raw["l"][256:] = 101.1
    trades = simulate(indicators(raw), mode="hybrid")
    assert trades and trades[0]["i"] == 255
    assert trades[0]["reason"] == "reclaim"
    assert trades[0]["net"] < 0


def test_stop_and_confirmed_hold() -> None:
    stopped = make_shelf()
    stopped["o"][256] = 101.2
    stopped["h"][256] = 102.4
    stopped["l"][256] = 101.0
    stopped["c"][256] = 102.2
    trades = simulate(indicators(stopped), mode="hybrid")
    assert trades[0]["reason"] == "SL"
    assert trades[0]["net"] < -0.1

    held = make_shelf()
    # 收在慢線下，但低點還沒碰到 1R，先完成確認再續跌
    held["c"][256:280] = 100.40
    held["o"][256:280] = 100.48
    held["h"][256:280] = 100.50
    held["l"][256:280] = 100.36
    held["c"][280:] = 100.95
    held["o"][280:] = 100.50
    held["h"][280:] = 101.00
    held["l"][280:] = 100.45
    trades = simulate(indicators(held), mode="hybrid")
    assert trades[0]["i"] == 255
    assert trades[0]["reason"] == "reclaim"
    assert trades[0]["net"] > 0
    assert trades[0]["hold"] > 3


if __name__ == "__main__":
    test_sma()
    test_impulse_bar_is_a_signal()
    test_rejects_quiet_bar_upper_close_and_chase()
    test_reclaim_scratches_the_short()
    test_stop_and_confirmed_hold()
    print("ALL TESTS PASSED")
