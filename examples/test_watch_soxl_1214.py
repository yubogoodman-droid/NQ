"""SOXL 1214 離線測試。"""
import io
import json
import unittest
from contextlib import redirect_stdout
from decimal import Decimal as D
from unittest.mock import patch

import watch_soxl_1214 as soxl


def candle(i, high="100.1", low="99.9", close="100", volume="100"):
    return soxl.Bar(i * soxl.MINUTE, D(high), D(low), D(close), D(volume))


def warning(i):
    return candle(i, "100.1", "99.5", "99.52")


def breakdown(i, volume="180"):
    return candle(i, "99.45", "99.1", "99.12", volume)


class TestDetector(unittest.TestCase):
    def setUp(self):
        self.detector = soxl.Detector()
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
        detector = soxl.Detector()
        with patch.object(soxl, "urlopen", side_effect=lambda *a, **kw: io.StringIO(json.dumps(rows))), \
                patch.object(soxl.time, "time", side_effect=[61 * 60 + 59, 62 * 60, 62 * 60 + 1]), \
                redirect_stdout(out):
            soxl.poll(detector)
            self.assertIn("起跌預警", out.getvalue())
            self.assertNotIn("起跌確認", out.getvalue())
            soxl.poll(detector)
            soxl.poll(detector)
        self.assertEqual(out.getvalue().count("起跌確認"), 1)


if __name__ == "__main__":
    unittest.main()
