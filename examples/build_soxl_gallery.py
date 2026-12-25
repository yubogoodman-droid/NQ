"""Rebuild the self-contained SOXL mobile charts from the same trades as the CLI."""
from datetime import date
from decimal import Decimal
import json
from pathlib import Path

from backtest_soxl_1214 import HOLD, compare
from watch_soxl_1214 import Bar, Detector, MINUTE, history, midnight, stamp


PAGE = Path(__file__).resolve().parents[1] / "docs/soxl-1214/index.html"
START = midnight(date(2026, 7, 12))
END = midnight(date(2026, 12, 12))
BASE = START - 1440 * MINUTE  # align to midnight; include 20 complete hourly candles


def candles(rows, index, minutes, count):
    """Only aggregate candles closed at the end of the signal minute."""
    end = (index + 1) // minutes * minutes
    for left in range(end - count * minutes, end, minutes):
        group = rows[left:left + minutes]
        yield [group[0][0], max(r[1] for r in group), min(r[2] for r in group), group[-1][3]]


def generate():
    rows = [r[:6] for r in history(BASE, END + 40 * MINUTE)]
    trades = compare(rows, START, END)
    selected = dict(trades["15m"])
    strict = dict(trades["both"])
    # Overlapping signals are suppressed independently by each backtest.
    prices = [[float(v) for v in row[1:5]] for row in rows]
    for ts in sorted(selected.keys() | strict.keys()):
        i = (ts - BASE) // MINUTE
        detector = Detector("raw")
        for row in rows[i - 250:i + 1]:
            warning = detector.armed
            signal = detector.update(Bar.parse(row))
        assert signal and signal.kind == "起跌確認" and warning and signal.context
        ctx = signal.context
        entry, exit_price = Decimal(rows[i + 1][1]), Decimal(rows[i + HOLD][4])
        v20 = sum(Decimal(row[5]) for row in rows[i - 20:i]) / 20
        yield {
            "at": stamp(ts), "lag": (ts - warning) // MINUTE,
            "strict": ts in strict, "general": ts in selected,
            "net": round(float(strict.get(ts, selected.get(ts))), 7),
            "entry": float(entry), "exit": float(exit_price),
            "floor": min(r[2] for r in prices[i - 30:i]),
            "volume": round(float(signal.bar.volume / v20), 2),
            "range": round(float(ctx.range60 * 100), 4),
            # First 24 minute and 13 quarter-hour candles warm up the plotted MAs.
            "minute": prices[i - 88:i + 38],
            "volumes": [round(float(r[5])) for r in rows[i - 64:i + 38]],
            "quarter": list(candles(prices, i, 15, 33)),
            "hour": list(candles(prices, i, 60, 20)),
        }


if __name__ == "__main__":
    page = PAGE.read_text(encoding="utf-8")
    before, after = page.split("/* BEGIN TRADES */")
    _, after = after.split("/* END TRADES */")
    records = [json.dumps(t, separators=(",", ":")) for t in generate()]
    payload = "[\n" + ",\n".join(records) + "\n]"
    PAGE.write_text(before + "/* BEGIN TRADES */" + payload + "/* END TRADES */" + after, encoding="utf-8")
