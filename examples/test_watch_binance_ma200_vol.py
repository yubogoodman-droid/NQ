#!/usr/bin/env python3
"""離線測試：1h 收盤站上 MA200，且量能至少是前一根的 2 倍。"""
from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watch_binance_ma200_vol import (  # noqa: E402
    TZ,
    bars_to_dict,
    find_signals,
    format_alert,
    signal_at,
    sma,
    with_ma200,
    write_report,
)


def _flat(n: int = 230, close: float = 10.0, vol: float = 1000.0) -> dict:
    t = np.arange(n, dtype=np.int64) * 3_600_000 + 1_780_000_000_000
    c = np.full(n, close, dtype=np.float64)
    v = np.full(n, vol, dtype=np.float64)
    o = c.copy()
    h = c + 0.05
    l = c - 0.05
    return {"t": t, "o": o, "h": h, "l": l, "c": c, "v": v}


def test_sma() -> None:
    m = sma(np.array([2.0, 4.0, 6.0, 8.0]), 2)
    assert np.isnan(m[0])
    assert abs(m[1] - 3.0) < 1e-9
    assert abs(m[3] - 7.0) < 1e-9


def test_double_volume_cross_fires() -> None:
    d = _flat()
    d["c"][-2] = 9.0
    d["l"][-2] = 8.9
    d["c"][-1] = 10.5
    d["h"][-1] = 10.6
    d["v"][-1] = 2000.0
    hit = signal_at(with_ma200(d), len(d["c"]) - 1, 2.0)
    assert hit is not None
    assert hit["vol_ratio"] == 2.0
    assert hit["c"] > hit["ma200"]
    assert "2.00 倍" in format_alert("TESTUSDT", hit)


def test_below_double_volume_does_not_fire() -> None:
    d = _flat()
    d["c"][-2] = 9.0
    d["c"][-1] = 10.5
    d["v"][-1] = 1999.0
    assert signal_at(with_ma200(d), len(d["c"]) - 1, 2.0) is None


def test_already_above_ma200_does_not_fire() -> None:
    d = _flat()
    d["c"][-3] = 10.4
    d["c"][-2] = 10.6
    d["c"][-1] = 10.8
    d["v"][-1] = 5000.0
    assert signal_at(with_ma200(d), len(d["c"]) - 1, 2.0) is None


def test_trumpusdc_dec1_2100_is_the_only_hit() -> None:
    path = Path(__file__).resolve().parent / "fixtures" / "trumpusdc_1h_ma200_cross.json"
    raw = json.loads(path.read_text())
    hits = find_signals(bars_to_dict(raw["bars"]), vol_mult=2.0)
    assert len(hits) == 1, [(datetime.fromtimestamp(h["t"] / 1000, TZ), round(h["vol_ratio"], 3)) for h in hits]
    ev = hits[0]
    when = datetime.fromtimestamp(ev["t"] / 1000, TZ)
    assert when == datetime(2026, 12, 1, 21, 0, tzinfo=timezone(timedelta(hours=8)))
    assert abs(ev["vol_ratio"] - (1_127_312.29 / 515_676.57)) < 1e-9
    assert ev["c"] == 0.826
    assert ev["ma200"] < ev["c"]
    text = format_alert("TRUMPUSDC", ev)
    assert "TRUMPUSDC" in text
    assert "2.19 倍" in text


def test_report_lists_the_trump_hit() -> None:
    path = Path(__file__).resolve().parent / "fixtures" / "trumpusdc_1h_ma200_cross.json"
    raw = json.loads(path.read_text())
    hits = find_signals(bars_to_dict(raw["bars"]), vol_mult=2.0)
    assert len(hits) == 1
    hits[0]["symbol"] = "TRUMPUSDC"
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "index.html"
        write_report(
            out,
            hits,
            {
                "since": "2026-11-02 01:00",
                "until": "2026-12-02 01:00",
                "scanned": 1,
                "failed": 0,
                "min_quote": 1_000_000,
            },
        )
        text = out.read_text(encoding="utf-8")
    assert "1 根" in text
    assert "TRUMPUSDC" in text
    assert "2.19" in text
    assert "24 小時成交額至少 1,000,000。" in text


if __name__ == "__main__":
    test_sma()
    test_double_volume_cross_fires()
    test_below_double_volume_does_not_fire()
    test_already_above_ma200_does_not_fire()
    test_trumpusdc_dec1_2100_is_the_only_hit()
    test_report_lists_the_trump_hit()
    print("ok")
