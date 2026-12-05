import csv
import io
import unittest
from pathlib import Path
from unittest.mock import patch

from soxs_breakdown import Bar, Detector, MIN, closed_page, live


FIXTURE = Path(__file__).with_name("fixtures") / "soxsusdt_20261129_1900_1m.csv"


def bar(i, close=100, low=99, volume=10):
    return Bar(i * MIN, 100, low, close, volume)


def warmed():
    d = Detector()
    for i in range(30):
        # 近五分鐘支撐 99，近六根 5m 支撐 95。
        d.feed(bar(i, low=95 if i == 0 else 99))
    return d


class BreakdownTest(unittest.TestCase):
    def test_screenshot_minute_by_minute(self):
        with FIXTURE.open() as f:
            rows = csv.reader(f)
            next(rows)
            bars = [Bar.from_kline(row) for row in rows]
        d = Detector()
        hits = {}
        for b in bars:
            for s in d.feed(b):
                self.assertEqual(s.at, b.start + MIN)
                hits[s.at] = s
        start = bars[0].start  # 台北 19:00
        self.assertEqual(list(hits), [start + 31 * MIN, start + 40 * MIN])
        early, confirmed = hits.values()
        self.assertEqual((early.stage, early.price, early.support), ("1m 預警", 53.60, 53.64))
        self.assertAlmostEqual(early.ratio, 6.52, places=2)
        self.assertEqual((confirmed.stage, confirmed.price, confirmed.floor5), ("5m 確認", 52.93, 53.45))

    def test_wick_or_low_volume_not_a_break(self):
        for candidate in (bar(30, close=99, low=98, volume=100),
                          bar(30, close=98, low=97, volume=10)):
            self.assertEqual(warmed().feed(candidate), [])

    def test_five_minute_close_and_rearm(self):
        d = warmed()
        early = bar(30, close=97, low=94, volume=20)
        self.assertEqual([s.stage for s in d.feed(early)], ["1m 預警"])
        self.assertEqual(d.feed(early), [])  # 重送同根
        for i in range(31, 39):
            self.assertEqual(d.feed(bar(i, close=96, low=93)), [])
        self.assertEqual([s.stage for s in d.feed(bar(39, close=94, low=93))], ["5m 確認"])
        for i in range(40, 45):
            self.assertEqual(d.feed(bar(i, close=92, low=91, volume=50)), [])
        self.assertTrue(d.locked)
        for i in range(45, 50):
            d.feed(bar(i, close=100, low=99))
        self.assertFalse(d.locked)
        # 解鎖不等於馬上預警：剛反彈時 MA7 還在 MA25 上方。
        self.assertEqual(d.feed(bar(50, close=90, low=89, volume=100)), [])
        for i in range(51, 56):
            self.assertEqual(d.feed(bar(i, close=90, low=89)), [])
        self.assertEqual([s.stage for s in d.feed(bar(56, close=88, low=87, volume=100))], ["1m 預警"])

    def test_reclaim_expiry_and_gap_invalidate_warning(self):
        for case in ("reclaim", "expiry", "gap"):
            with self.subTest(case=case):
                d = warmed()
                self.assertTrue(d.feed(bar(30, close=96, low=95, volume=30)))
                if case == "reclaim":
                    d.feed(bar(31))  # 站回 99
                    end = 35
                    following = range(32, end)
                elif case == "expiry":
                    end = 50
                    following = range(31, end)
                else:
                    end = 35
                    following = range(34, end)  # 缺了三根 1m
                for i in following:
                    self.assertEqual(d.feed(bar(i, close=94 if i == end - 1 else 96, low=93)), [])
                self.assertIsNone(d.pending)

    def test_live_excludes_unclosed_bar(self):
        response = b'[[0,"10","11","9","10","4"],[60000,"10","10","8","9","8"]]'
        with patch("soxs_breakdown.urlopen", return_value=io.BytesIO(response)):
            self.assertEqual([b.start for b in closed_page("SOXSUSDT", MIN)], [0])

    def test_watch_warms_up_silently_then_emits_new_confirmation(self):
        history = [bar(i) for i in range(30)] + [bar(30, close=96, low=95, volume=30),
                                                   bar(31, close=96, low=95)]
        updates = [bar(i, close=96, low=95) for i in range(32, 35)]
        with (patch("soxs_breakdown.closed_page", side_effect=[history, updates]) as fetch,
              patch("soxs_breakdown.time.time", side_effect=[32 * 60, 32 * 60, 35 * 60, 35 * 60]),
              patch("soxs_breakdown.time.sleep", side_effect=[None, KeyboardInterrupt]),
              patch("soxs_breakdown.emit") as emit, patch("builtins.print"),
              self.assertRaises(KeyboardInterrupt)):
            live("SOXSUSDT", Detector(), watch=True)
        self.assertEqual(fetch.call_args.args, ("SOXSUSDT", 35 * MIN, 32 * MIN))
        emit.assert_called_once()
        self.assertEqual(emit.call_args.args[1].stage, "5m 確認")


if __name__ == "__main__":
    unittest.main()
