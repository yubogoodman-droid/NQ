#!/usr/bin/env python3
"""BTC 1h 多頭排列上 MA200：進場與出場，不打網路。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from btc_1h_stack200 import entry_bar, regime_broken, simulate  # noqa: E402


def _arr(*rows: tuple[float, float, float, float, float]):
    data = np.array(rows, dtype=float)
    return data[:, 0], data[:, 1], data[:, 2], data[:, 3], data[:, 4]


def test_entry_on_ma25_cross_with_bull_stack():
    # 前一根 MA25 在 MA200 下；當根站上，而且 7 > 14 > 25、收盤在 MA7 上。
    close, ma7, ma14, ma25, ma200 = _arr(
        (100, 103, 102, 99, 101),
        (112, 110, 106, 102, 101),
    )
    assert entry_bar(close, ma7, ma14, ma25, ma200, 1)
    assert not entry_bar(close, ma7, ma14, ma25, ma200, 0)


def test_reject_cross_when_ma14_still_under_ma25():
    # 11/27 那種：MA25 穿過 MA200，但 MA14 還沒超過 MA25。
    close, ma7, ma14, ma25, ma200 = _arr(
        (100, 108, 106, 99, 101),
        (112, 110, 100, 102, 101),
    )
    assert not entry_bar(close, ma7, ma14, ma25, ma200, 1)


def test_reject_when_close_is_under_ma7():
    close, ma7, ma14, ma25, ma200 = _arr(
        (100, 103, 102, 99, 101),
        (105, 110, 106, 102, 101),
    )
    assert not entry_bar(close, ma7, ma14, ma25, ma200, 1)


def test_reject_when_ma25_was_already_above():
    close, ma7, ma14, ma25, ma200 = _arr(
        (100, 110, 106, 102, 101),
        (112, 111, 107, 103, 101),
    )
    assert not entry_bar(close, ma7, ma14, ma25, ma200, 1)


def test_exit_ignores_a_close_under_ma7_if_stack_holds():
    close, ma7, ma14, ma25, ma200 = _arr(
        (100, 103, 102, 99, 101),
        (112, 110, 106, 102, 101),
        (109, 110, 106, 103, 101),  # 收盤 < MA7，排列仍在，價仍在 MA200 上
    )
    assert regime_broken(close, ma7, ma14, ma25, ma200, 2) is None
    trades = simulate(close, ma7, ma14, ma25, ma200)
    assert len(trades) == 1
    assert trades[0].entry_idx == 1
    assert not trades[0].closed


def test_exit_when_bull_order_breaks():
    close, ma7, ma14, ma25, ma200 = _arr(
        (100, 103, 102, 99, 101),
        (112, 110, 106, 102, 101),
        (108, 104, 106, 103, 101),  # MA7 < MA14
    )
    assert regime_broken(close, ma7, ma14, ma25, ma200, 2) == "排列破壞"
    trades = simulate(close, ma7, ma14, ma25, ma200)
    assert trades[0].exit_idx == 2
    assert trades[0].exit_price == 108
    assert trades[0].reason == "排列破壞"


def test_exit_when_close_loses_ma200():
    close, ma7, ma14, ma25, ma200 = _arr(
        (100, 103, 102, 99, 101),
        (112, 110, 106, 102, 101),
        (100, 110, 106, 103, 101),
    )
    assert regime_broken(close, ma7, ma14, ma25, ma200, 2) == "收盤跌破MA200"
    trades = simulate(close, ma7, ma14, ma25, ma200)
    assert trades[0].pnl_pct == 100 / 112 - 1


if __name__ == "__main__":
    test_entry_on_ma25_cross_with_bull_stack()
    test_reject_cross_when_ma14_still_under_ma25()
    test_reject_when_close_is_under_ma7()
    test_reject_when_ma25_was_already_above()
    test_exit_ignores_a_close_under_ma7_if_stack_holds()
    test_exit_when_bull_order_breaks()
    test_exit_when_close_loses_ma200()
    print("ok")
