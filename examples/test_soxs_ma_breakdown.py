"""離線測試：python3 examples/test_soxs_ma_breakdown.py"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests

from soxs_ma_breakdown import TZ, below_all, load_bars, signals, simulate, summary


def flat_bars(count=1020):
    index = pd.date_range("2026-10-01", periods=count, freq="min", tz=TZ)
    return pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0},
        index=index,
    )


class BreakdownTests(unittest.TestCase):
    def test_requires_all_averages_and_strict_break(self):
        self.assertFalse(below_all(pd.Series([100.0] * 198 + [90.0])).any())
        self.assertFalse(below_all(pd.Series([52.21] * 210)).any())
        # 低於所有短均線，但沒有跌破 MA200。
        self.assertFalse(below_all(pd.Series([50.0] * 80 + [100.0] * 119 + [99.0])).iloc[-1])

    def test_closed_five_minute_only_and_no_repeat(self):
        bars = flat_bars()
        bars.loc[bars.index[1001]:, ["low", "close"]] = 95.0
        result = signals(bars)
        self.assertEqual(list(result.index[result["1m+low20"]]), [bars.index[1002]])
        self.assertEqual(list(result.index[result["5m"]]), [bars.index[1005]])
        self.assertEqual(list(result.index[result["both"]]), [bars.index[1005]])
        self.assertFalse(result["both+low20"].any())  # 前低相等不算再破低
        # 即使當前 5m 最後一分鐘拉回，之前的訊號也不能被重寫。
        bars.loc[bars.index[1004]:, "close"] = 101.0
        changed = signals(bars)
        pd.testing.assert_frame_equal(result.iloc[:1005], changed.iloc[:1005])
        self.assertFalse(changed["both"].any())

    def test_five_minute_state_persists_and_low_excludes_signal_bar(self):
        bars = flat_bars()
        bars.loc[bars.index[1004], ["low", "close"]] = [97, 98]
        bars.loc[bars.index[1006], ["low", "close"]] = [94, 96]
        result = signals(bars)
        self.assertTrue(result["both+low20"].iloc[1007])
        self.assertFalse(result["5m"].iloc[1007])
        bars.loc[bars.index[986], "low"] = 95  # 仍在前 20 根內
        self.assertFalse(signals(bars)["both+low20"].iloc[1007])

    def test_execution_cost_no_overlap_and_no_incomplete_exit(self):
        bars = flat_bars(8)
        bars.loc[bars.index[0], "volume"] = 0  # 無法進場
        bars.loc[bars.index[3], "volume"] = 0  # 延後一分鐘出場
        bars.loc[bars.index[2], "low"] = 96
        bars.loc[bars.index[4], ["open", "low"]] = [98, 90]
        trigger = pd.Series([True, True, True, False, False, False, True, True], index=bars.index)
        trades = simulate(bars, trigger, hold=2, cost_bps=10)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.entry_time.iloc[0], bars.index[1])
        self.assertEqual(trades.exit_time.iloc[0], bars.index[4])
        self.assertAlmostEqual(trades.net_pct.iloc[0], 1.9)
        self.assertAlmostEqual(trades.mfe_pct.iloc[0], 4.0)  # 出場後的低點不算
        self.assertEqual(summary(trades)["勝率%"], 100)
        self.assertEqual(summary(simulate(bars, trigger, 8, 10)), {"筆數": 0})

    def test_cached_archive_warmup_and_gap_check(self):
        bars = flat_bars()
        bars["open_time"] = bars.index.as_unit("ms").asi8
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            # 台北時間 10 月 1 日早上 8 點才切換 UTC 月檔。
            bars.iloc[:480].to_csv(cache / "SOXSUSDT-1m-2026-09.zip", index=False)
            path = cache / "SOXSUSDT-1m-2026-10.zip"
            october = bars.iloc[480:]
            october.to_csv(path, index=False)
            loaded = load_bars(bars.index[1005], bars.index[-1], cache)
            self.assertEqual(len(loaded), len(bars) - 1)
            october.drop(bars.index[500]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "缺漏"):
                load_bars(bars.index[1005], bars.index[-1], cache)

    def test_missing_month_falls_back_to_utc_days(self):
        bars = flat_bars()
        bars["open_time"] = bars.index.as_unit("ms").asi8
        missing = requests.Response()
        missing.status_code = 404
        with tempfile.TemporaryDirectory() as folder, patch("requests.get", return_value=missing):
            cache = Path(folder)
            bars.iloc[:480].to_csv(cache / "SOXSUSDT-1m-2026-09-30.zip", index=False)
            bars.iloc[480:].to_csv(cache / "SOXSUSDT-1m-2026-10-01.zip", index=False)
            loaded = load_bars(bars.index[1005], bars.index[-1], cache)
            self.assertEqual(len(loaded), len(bars) - 1)


if __name__ == "__main__":
    unittest.main()
