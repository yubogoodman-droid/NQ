"""離線測試：均線收斂、回抽、移動停利與逐月選擇。"""
import unittest

import numpy as np
import pandas as pd

from soxs_failed_bounce import backtest
from soxs_squeeze import EXAMPLE_DAY, choose, compare, retest, squeeze_plans
from test_soxs_ma_breakdown import flat_bars


class SqueezeTests(unittest.TestCase):
    def test_signal_uses_prior_range_and_closed_bars(self):
        bars = flat_bars(1100)
        bars.loc[bars.index[1004], ["high", "low", "close"]] = [102, 99, 99]
        plans = squeeze_plans(bars)
        self.assertEqual(plans["收斂"].iloc[1005], 102)
        self.assertTrue(plans["活躍收斂"].isna().all())  # 本棒波幅不能算進去
        bars.loc[bars.index[950], "high"] = 102
        active = squeeze_plans(bars)
        self.assertEqual(active["活躍收斂"].iloc[1005], 102)
        bars.loc[bars.index[1005]:, "close"] = 110
        pd.testing.assert_frame_equal(active.iloc[:1006], squeeze_plans(bars).iloc[:1006])

    def test_retest_first_only_with_expiry(self):
        seed = pd.Series(False, index=range(100))
        seed.iloc[[20, 23, 50, 80]] = True
        rejected = pd.Series(False, index=seed.index)
        rejected.iloc[[20, 24, 28, 65, 96]] = True
        hit = retest(seed, rejected)
        self.assertEqual(hit[hit].index.tolist(), [24, 65])

    def test_trail_only_from_next_bar_and_never_loosens(self):
        bars = flat_bars(80)
        stops = pd.Series(np.nan, index=bars.index)
        stops.iloc[0] = 101.01
        # 跌超過 3R，同一根高點仍低於原停損。新停損 98.315 向上取整。
        bars.loc[bars.index[0], "low"] = 96.8
        bars.loc[bars.index[1], ["open", "high", "low", "close"]] = [97, 98, 97, 97]
        bars.loc[bars.index[2], ["open", "high", "low", "close"]] = [97, 98.32, 97, 98]
        trade = backtest(bars, stops, trailing=True).iloc[0]
        self.assertEqual(trade.reason, "移動停利")
        self.assertEqual(trade.exit, 98.32)
        self.assertEqual(trade.exit_bar, bars.index[2])
        self.assertTrue(pd.isna(trade.target))
        self.assertEqual(backtest(bars, stops).iloc[0].reason, "停利")

    def test_gap_against_trail_and_old_stop_priority(self):
        bars = flat_bars(80)
        stops = pd.Series(np.nan, index=bars.index)
        stops.iloc[0] = 101
        bars.loc[bars.index[0], "low"] = 98
        trade = backtest(bars, stops, trailing=True).iloc[0]
        self.assertEqual(trade.exit, 100)
        self.assertAlmostEqual(trade.net_pct, -0.1)
        bars.loc[bars.index[0], "high"] = 101
        self.assertEqual(backtest(bars, stops, trailing=True).iloc[0].exit, 101)

    def test_selection_excludes_example_and_non_candidates(self):
        times = pd.date_range(end=EXAMPLE_DAY, periods=26, freq="D")
        history = pd.DataFrame({
            "strategy": "收斂移動", "net_pct": 0.2, "entry_time": times, "exit_bar": times,
        })
        history.loc[25, "net_pct"] = -100
        self.assertIsNone(choose(history.iloc[1:]))
        other = history.assign(strategy="全破加破低3R", net_pct=2)
        self.assertEqual(choose(pd.concat([history, other])), "收斂移動")
        self.assertIsNone(choose(history.assign(net_pct=-0.1)))

    def test_no_signals_across_four_months(self):
        bars = flat_bars(1200)
        # 僅供測試分月選擇，使用四段平盤交易資料。
        parts = [bars.set_axis(bars.index + pd.DateOffset(months=i)) for i in range(4)]
        trades, choices = compare(pd.concat(parts), bars.index[0], 10, 0.3)
        self.assertTrue(trades.empty)
        self.assertEqual(choices, [{"month": "2027-01", "winner": "空手"}])


if __name__ == "__main__":
    unittest.main()
