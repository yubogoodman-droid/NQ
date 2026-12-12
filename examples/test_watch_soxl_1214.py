"""SOXL 1214 離線測試。"""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from decimal import Decimal as D
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watch_soxl_1214 as soxl
from backtest_soxl_1214 import compare


def candle(i, high="100.1", low="99.9", close="100", volume="100"):
    return soxl.Bar(i * soxl.MINUTE, D(high), D(low), D(close), D(volume))


def warning(i):
    return candle(i, "100.1", "99.5", "99.52")


def breakdown(i, volume="180"):
    return candle(i, "99.45", "99.1", "99.12", volume)


class TestDetector(unittest.TestCase):
    def setUp(self):
        self.detector = soxl.Detector("raw")
        for i in range(30):
            self.assertIsNone(self.detector.update(candle(i)))

    def test_warning_then_confirmation_only_once(self):
        self.assertEqual(self.detector.update(warning(30)).kind, "起跌預警")
        self.assertIsNone(self.detector.update(warning(30)))
        signal = self.detector.update(breakdown(31))
        self.assertEqual(signal.kind, "起跌確認")
        self.assertIn("99.50", signal.detail)
        self.assertIn("1.80 倍", signal.detail)
        self.assertIsNone(self.detector.update(candle(32, "99.1", "99", "99", "500")))

    def test_no_confirmation_without_warning(self):
        self.assertIsNone(self.detector.update(breakdown(30)))
        self.detector.update(warning(31))
        self.assertIsNone(self.detector.armed)  # 未破前 10 根低點

    def test_no_confirmation_without_volume(self):
        self.detector.update(warning(30))
        self.assertIsNone(self.detector.update(breakdown(31, "179.99")))
        self.assertIsNotNone(self.detector.armed)

    def test_reclaim_cancels(self):
        self.detector.update(warning(30))
        self.assertEqual(self.detector.update(candle(31)).kind, "取消")
        self.assertIsNone(self.detector.update(breakdown(32)))

    def test_window(self):
        self.detector.update(warning(30))
        for i in range(31, 45):
            self.assertIsNone(self.detector.update(candle(i, "99.6", "99.5", "99.52")))
        self.assertEqual(self.detector.update(breakdown(45)).kind, "起跌確認")

    def test_expired_or_missing_bars(self):
        self.detector.update(warning(30))
        for i in range(31, 46):
            signal = self.detector.update(candle(i, "99.6", "99.5", "99.52"))
        self.assertEqual(signal.kind, "逾期")
        self.assertIsNone(self.detector.update(breakdown(46)))
        self.assertIsNone(self.detector.update(warning(48)))
        self.assertEqual(len(self.detector.history), 1)

    def test_live_ignores_open_candle_and_repeated_polls(self):
        bars = [candle(i) for i in range(60)] + [warning(60), breakdown(61)]
        rows = [[b.start, "100", str(b.high), str(b.low), str(b.close), str(b.volume)] for b in bars]
        out = io.StringIO()
        detector = soxl.Detector("raw")
        with patch.object(soxl, "urlopen", side_effect=lambda *a, **kw: io.StringIO(json.dumps(rows))), \
                patch.object(soxl.time, "time", side_effect=[61 * 60 + 59, 62 * 60, 62 * 60 + 1]), \
                redirect_stdout(out):
            soxl.poll(detector)
            self.assertIn("起跌預警", out.getvalue())
            self.assertNotIn("起跌確認", out.getvalue())
            soxl.poll(detector)
            soxl.poll(detector)
        self.assertEqual(out.getvalue().count("起跌確認"), 1)


class TestHigherTimeframes(unittest.TestCase):
    def test_exact_close_boundaries_and_unfinished_spike(self):
        bars = [candle(i) for i in range(239)]
        bars.append(candle(239, "103", "99", "102"))
        before = soxl.Context.from_bars(bars[:-1])
        self.assertFalse(before.passes("15m"))
        self.assertFalse(before.passes("60m"))
        at_close = soxl.Context.from_bars(bars)
        self.assertTrue(at_close.passes("both"))
        self.assertEqual(at_close.ma14, D(1402) / 14)
        bars.extend(candle(i, "150", "50", "51") for i in range(240, 254))
        self.assertEqual(soxl.Context.from_bars(bars[-soxl.CONTEXT_BARS:]), at_close)
        bars.append(candle(254, "150", "50", "51"))
        new = soxl.Context.from_bars(bars)
        self.assertFalse(new.passes("15m"))
        self.assertEqual(new.range60, at_close.range60)

    def test_thresholds_and_insufficient_history(self):
        ctx = soxl.Context(D(100), D(100), D("0.02"))
        for mode in ("15m", "60m", "both"):
            self.assertFalse(ctx.passes(mode))
        self.assertIsNone(soxl.Context.from_bars([candle(i) for i in range(209)]))
        detector = soxl.Detector()
        for i in range(30):
            detector.update(candle(i))
        detector.update(warning(30))
        self.assertEqual(detector.update(breakdown(31)).kind, "過濾")
        self.assertIsNone(detector.armed)

    def test_same_signal_filtered_by_hour_only_and_next_open_fill(self):
        bars = [candle(i, "99.1", "98.9", "99") for i in range(180)]
        bars.extend(candle(i) for i in range(180, 240))
        bars.extend([warning(240), breakdown(241)])
        bars.extend(candle(i) for i in range(242, 271))
        bars.append(candle(271, "100", "96", "97"))
        rows = [[b.start, "98", b.high, b.low, b.close, b.volume] for b in bars]
        results = compare(rows, 240 * soxl.MINUTE, 242 * soxl.MINUTE)
        for mode in soxl.FILTERS:
            detector = soxl.Detector(mode)
            for bar in bars[:242]:
                signal = detector.update(bar)
            if mode in ("15m", "raw"):
                self.assertEqual(signal.kind, "起跌確認")
                self.assertEqual(results[mode], [(241 * soxl.MINUTE, D(1) / 98 * 100 - D("0.08"))])
            else:
                self.assertEqual(signal.kind, "過濾")
                self.assertEqual(results[mode], [])


if __name__ == "__main__":
    unittest.main()
