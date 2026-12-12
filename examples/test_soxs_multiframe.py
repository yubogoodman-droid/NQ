"""離線測試：5 分 K 方向、收盤回補與一分成交的時間對齊。"""
import unittest

import numpy as np
import pandas as pd

from soxs_multiframe import backtest, five_minute, plans
from test_soxs_ma_breakdown import flat_bars


class MultiframeTests(unittest.TestCase):
    def test_closed_state_persists_but_cover_is_one_open_only(self):
        bars = flat_bars(400)
        bars.loc[bars.index[344], "close"] = 101
        bars.loc[bars.index[349], "close"] = 98
        context = five_minute(bars)
        self.assertFalse(context.down.iloc[349])
        self.assertTrue(context.down.iloc[350:355].all())
        self.assertTrue(context.reversal.iloc[350:355].all())
        self.assertTrue(context.tight.iloc[350])
        self.assertTrue(context.spread.iloc[350])
        self.assertFalse(context.MA7.iloc[350:355].any())
        self.assertTrue(context.MA7.iloc[355])
        self.assertFalse(context.MA7.iloc[356])
        self.assertFalse(context.MA14.iloc[356])
        bars.loc[bars.index[354]:, "close"] = 80
        pd.testing.assert_frame_equal(context.iloc[:355], five_minute(bars).iloc[:355])

    def test_prior_range_and_trigger_stop_do_not_use_entry_bar(self):
        bars = flat_bars(1100)
        bars.loc[bars.index[950], "high"] = 103
        bars.loc[bars.index[1004], ["low", "close"]] = 99
        stops = plans(bars, five_minute(bars), 0.30)
        self.assertEqual(stops["五分下彎"].iloc[1005], 100)
        self.assertTrue(pd.isna(stops["再加反彈失敗"].iloc[1005]))
        bars.loc[bars.index[1005]:, ["close", "high"]] = 105
        changed = plans(bars, five_minute(bars), 0.30)
        pd.testing.assert_frame_equal(stops.iloc[:1006], changed.iloc[:1006])

    def test_recovery_at_next_open_beats_later_intrabar_stop(self):
        bars = flat_bars(120)
        bars.loc[bars.index[39], "close"] = 98
        bars.loc[bars.index[40], "low"] = 95  # 無固定 3R 停利
        bars.loc[bars.index[45], ["open", "high", "low"]] = [99, 102, 99]
        stops = pd.Series(np.nan, index=bars.index)
        stops.iloc[40] = 101
        trades = backtest(bars, stops, cover=five_minute(bars).MA7)
        self.assertEqual(trades.exit_bar.iloc[0], bars.index[45])
        self.assertEqual(trades.reason.iloc[0], "均線回補")
        self.assertAlmostEqual(trades.net_pct.iloc[0], 0.9)
        self.assertTrue(pd.isna(trades.target.iloc[0]))
        bars.loc[bars.index[44], "high"] = 102
        self.assertEqual(backtest(bars, stops, cover=five_minute(bars).MA7).reason.iloc[0], "停損")

    def test_ignore_entry_pulse_then_wait_for_tradable_open(self):
        bars = flat_bars(100)
        stops = pd.Series(np.nan, index=bars.index)
        stops.iloc[0] = 101
        cover = pd.Series(False, index=bars.index)
        cover.iloc[[0, 5]] = True
        bars.loc[bars.index[5], "volume"] = 0
        trades = backtest(bars, stops, cover=cover)
        self.assertEqual(trades.exit_bar.iloc[0], bars.index[6])
        with self.assertRaises(ValueError):
            backtest(bars, stops, trailing=True, cover=cover)


if __name__ == "__main__":
    unittest.main()
