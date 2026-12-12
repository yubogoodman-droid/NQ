"""離線測試：python3 examples/test_soxs_failed_bounce.py"""
import unittest

import numpy as np
import pandas as pd

from soxs_failed_bounce import backtest, setups, stats
from test_soxs_ma_breakdown import flat_bars


def failed_bounce():
    bars = flat_bars(500)
    bars["high"] = 100.1
    bars["low"] = 99.9
    # 上一根 5m 收上 MA60，下一根 5m 收回下方，最後一分鐘長黑破低。
    bars.loc[bars.index[399], ["high", "close"]] = [100.6, 100.5]
    bars.loc[bars.index[404], ["low", "close"]] = [99.4, 99.5]
    # 確認棒收破前低，但實體不夠長，不是另一根破位棒。
    bars.loc[bars.index[405], ["open", "high", "low", "close"]] = [99.5, 100.7, 99.2, 99.3]
    return bars


class FailedBounceTests(unittest.TestCase):
    def test_confirm_after_close_and_keep_original_stop(self):
        bars = failed_bounce()
        plans = setups(bars)
        self.assertEqual(plans["長黑破位"].dropna().index.tolist(), [bars.index[405]])
        self.assertEqual(plans["續跌確認"].dropna().index.tolist(), [bars.index[406]])
        self.assertEqual(plans["續跌確認"].iloc[406], 100.1)
        bars.loc[bars.index[406]:, "close"] = 90.0
        pd.testing.assert_frame_equal(plans.iloc[:407], setups(bars).iloc[:407])

    def test_need_failed_bounce_and_strict_confirmation(self):
        bars = failed_bounce()
        bars.loc[bars.index[405], "close"] = 99.4
        self.assertFalse(setups(bars)["續跌確認"].notna().any())
        bars.loc[bars.index[399], "close"] = 100
        self.assertFalse(setups(bars)["長黑破位"].notna().any())

    def test_incomplete_five_minute_close_cannot_confirm(self):
        bars = failed_bounce()
        bars.iloc[403] = bars.iloc[404]
        self.assertTrue(pd.isna(setups(bars)["長黑破位"].iloc[404]))

    def test_same_bar_stop_before_target_and_gap(self):
        bars = flat_bars(90)
        stops = pd.Series(np.nan, index=bars.index)
        stops.iloc[[0, 1, 4]] = 101
        bars.loc[bars.index[2], ["high", "low"]] = [101, 97]
        bars.loc[bars.index[5], ["open", "high"]] = [102, 102]
        trades = backtest(bars, stops)
        self.assertEqual(trades.exit.tolist(), [101, 102])
        self.assertAlmostEqual(stats(trades)["最大回撤%"], 3.2)

    def test_target_timeout_and_ineligible_entries(self):
        bars = flat_bars(100)
        stops = pd.Series(np.nan, index=bars.index)
        stops.iloc[[0, 1, 2, 3, 4, 90]] = [100.2, 102, 101, 101, 101, 101]
        bars.loc[bars.index[2], "volume"] = 0
        bars.loc[bars.index[3], "low"] = 97
        bars.loc[bars.index[64], "volume"] = 0
        bars.loc[bars.index[65], "low"] = 96  # 已在開盤出場
        trades = backtest(bars, stops)
        self.assertEqual(trades.reason.tolist(), ["停利", "時間"])
        self.assertEqual(trades.exit_bar.tolist(), [bars.index[3], bars.index[65]])
        self.assertAlmostEqual(trades.net_pct.iloc[0], 2.9)
        self.assertAlmostEqual(trades.net_pct.iloc[1], -0.1)
        self.assertAlmostEqual(trades.drop_60m_pct.iloc[1], 0.0)
        self.assertAlmostEqual(stats(trades)["60分曾跌2%占比"], 50.0)


if __name__ == "__main__":
    unittest.main()
