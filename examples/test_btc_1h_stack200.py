#!/usr/bin/env python3
"""BTC 1h 多頭排列上 MA200：進場與出場，不打網路。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from btc_1h_stack200 import (  # noqa: E402
    Trade,
    alert_indexes,
    candle_svg,
    entry_bar,
    four_h_asof,
    four_h_view,
    regime_broken,
    render_html,
    simulate,
    summed_drawdown,
)
from watch_btc_1h_stack200 import pending_alerts  # noqa: E402


def _arr(*rows: tuple[float, float, float, float, float]):
    data = np.array(rows, dtype=float)
    return data[:, 0], data[:, 1], data[:, 2], data[:, 3], data[:, 4]


def test_entry_on_ma25_cross_with_bull_stack():
    # 前一根收盤在 MA200 下；當根收盤站上，而且 7 > 14 > 25、收盤在 MA7 上。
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


def test_reject_when_price_was_already_above_ma200():
    close, ma7, ma14, ma25, ma200 = _arr(
        (112, 110, 106, 102, 101),
        (114, 111, 107, 103, 101),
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


def test_alert_is_only_the_cross_bar():
    close, ma7, ma14, ma25, ma200 = _arr(
        (100, 103, 102, 99, 101),
        (112, 110, 106, 102, 101),
        (114, 111, 107, 103, 101),
    )
    assert alert_indexes(close, ma7, ma14, ma25, ma200) == [1]


def test_pending_alert_does_not_repeat_on_the_next_bar():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    tpe = ZoneInfo("Asia/Taipei")
    start = datetime(2026, 9, 1, 0, tzinfo=tpe)
    closes = [100.0] * 200 + [110.0]
    idx = [start + timedelta(hours=i) for i in range(len(closes))]
    df = _ohlc(idx, closes)
    seen: set[str] = set()
    first = pending_alerts(df, seen, lookback_bars=6)
    assert len(first) == 1
    assert "09-09 08:00" in first[0]
    assert "110.00" in first[0]
    closes.append(111.0)
    idx.append(start + timedelta(hours=len(closes) - 1))
    nxt = _ohlc(idx, closes)
    assert pending_alerts(nxt, seen, lookback_bars=6) == []


def _ohlc(idx, closes):
    import pandas as pd

    closes = list(closes)
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [1.0] * len(closes),
        },
        index=idx,
    )


def test_four_h_snapshot_stops_at_the_signal_close():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    import pandas as pd

    tpe = ZoneInfo("Asia/Taipei")
    start = datetime(2026, 9, 18, 8, tzinfo=tpe)
    idx = [start + timedelta(hours=i) for i in range(5)]  # 08 09 10 11 12
    df = pd.DataFrame(
        {
            "open": [10, 11, 12, 13, 20],
            "high": [15, 16, 17, 18, 25],
            "low": [9, 10, 11, 12, 19],
            "close": [11, 12, 13, 14, 21],
        },
        index=idx,
    )
    # 11:00 收盤時，08:00 開的 4 小時剛好走完；12:00 是下一根，不能混進來。
    bars = four_h_asof(df, 3)
    assert len(bars) == 1
    assert bars.index[0].to_pydatetime() == start
    assert bars["open"].iloc[0] == 10
    assert bars["high"].iloc[0] == 18
    assert bars["low"].iloc[0] == 9
    assert bars["close"].iloc[0] == 14
    view = four_h_view(df, 3)
    assert view["hour"] == 4 and view["closed"]
    mid = four_h_view(df, 1)
    assert mid["hour"] == 2 and not mid["closed"]
    assert mid["c"] == 12 and mid["h"] == 16
    later = four_h_asof(df, 4)
    assert len(later) == 2
    assert later["close"].iloc[0] == 14
    assert later["open"].iloc[1] == 20


def test_report_shows_the_4h_candle_at_the_alert():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    import pandas as pd

    tpe = ZoneInfo("Asia/Taipei")
    start = datetime(2026, 9, 18, 8, tzinfo=tpe)
    idx = [start + timedelta(hours=i) for i in range(6)]
    df = pd.DataFrame(
        {
            "open": [100, 101, 102, 103, 104, 105],
            "high": [102, 104, 106, 108, 110, 112],
            "low": [99, 100, 101, 102, 103, 104],
            "close": [101, 103, 105, 107, 109, 111],
            "volume": [1.0] * 6,
        },
        index=idx,
    )
    trade = Trade(3, 5, 107.0, 111.0, "排列破壞")
    html = render_html(
        df,
        [trade],
        [],
        window_start=idx[0],
        window_end=idx[-1],
        days=1,
    )
    assert "當下的 4 小時" in html
    assert "09-18 08:00" in html
    assert "第 4/4 根已收" in html
    assert "通知" in html and "當下" in html
    assert "plotly" not in html.lower()


def test_summed_drawdown_is_the_drop_from_the_peak():
    assert summed_drawdown([0.10, -0.04, -0.03]) == 0.07
    assert summed_drawdown([-0.02, 0.05]) == 0.02


def test_svg_draws_candles_without_script():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    import pandas as pd

    tpe = ZoneInfo("Asia/Taipei")
    start = datetime(2026, 9, 18, 20, tzinfo=tpe)
    idx = [start + timedelta(hours=i) for i in range(6)]
    close = [101.0, 103.0, 102.0, 104.0, 103.0, 102.0]
    df = pd.DataFrame(
        {
            "open": [100, 101, 103, 102, 104, 103],
            "high": [102, 104, 106, 105, 107, 104],
            "low": [99, 100, 102, 101, 103, 101],
            "close": close,
        },
        index=idx,
    )
    ma = df["close"].to_numpy(float)
    trade = Trade(1, 4, 103.0, 103.0, "排列破壞")
    svg = candle_svg(df, ma, ma, ma, ma, 0, len(df) - 1, trade)
    assert svg.startswith("<svg")
    assert svg.count("<rect") >= 6
    assert "通知" in svg and "出場" in svg
    assert "plotly" not in svg.lower()


if __name__ == "__main__":
    test_entry_on_ma25_cross_with_bull_stack()
    test_reject_cross_when_ma14_still_under_ma25()
    test_reject_when_close_is_under_ma7()
    test_reject_when_price_was_already_above_ma200()
    test_exit_ignores_a_close_under_ma7_if_stack_holds()
    test_exit_when_bull_order_breaks()
    test_exit_when_close_loses_ma200()
    test_four_h_snapshot_stops_at_the_signal_close()
    test_report_shows_the_4h_candle_at_the_alert()
    test_summed_drawdown_is_the_drop_from_the_peak()
    test_svg_draws_candles_without_script()
    test_alert_is_only_the_cross_bar()
    test_pending_alert_does_not_repeat_on_the_next_bar()
    print("ok")
