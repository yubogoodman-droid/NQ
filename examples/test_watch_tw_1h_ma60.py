#!/usr/bin/env python3
"""Synthetic tests for 台股一小時K 站上 MA60 (no network)."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from watch_tw_1h_ma60 import (  # noqa: E402
    TPE,
    add_mas,
    completed_bar_count,
    detect_stand_above,
    drop_close_print,
    filter_hits_days,
    format_hit,
    format_hit_line,
    hit_from_row,
    hour_bar_close,
    market_session,
    next_session_open,
    pair_stand_trades,
    pair_trend_bracket_trades,
    trend_entry_ok,
    pin_keep,
    seconds_until_next_1h,
    seconds_until_next_scan,
    session_dates_back,
)


def _bars(close: np.ndarray) -> pd.DataFrame:
    n = len(close)
    idx = pd.date_range("2026-06-01 09:00", periods=n, freq="h", tz=TPE)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.3,
            "Low": close - 0.3,
            "Close": close,
            "Volume": np.full(n, 1000.0),
        },
        index=idx,
    )


def test_detect_stand_above_cross() -> None:
    close = np.full(80, 100.0)
    close[-1] = 102.0
    df = add_mas(_bars(close))
    hits = detect_stand_above(df)
    assert hits == [len(df) - 1], hits
    row = {"code": "1815", "name": "富喬", "symbol": "1815.TWO", "rank": 1, "amount": 1}
    hit = hit_from_row(df, hits[-1], row)
    assert hit.close == 102.0
    assert hit.prev_close == 100.0
    assert hit.dist_pct > 0
    assert hit.prev_dist_pct <= 0
    text = format_hit(hit)
    assert "1815" in text and "60MA" in text and "一小時" in text
    assert "1815" in format_hit_line(hit)


def test_already_above_does_not_fire() -> None:
    close = np.full(80, 102.0)
    df = add_mas(_bars(close))
    assert detect_stand_above(df) == []


def test_only_first_cross_fires() -> None:
    close = np.full(90, 100.0)
    close[70:] = 105.0
    df = add_mas(_bars(close))
    hits = detect_stand_above(df)
    assert hits == [70], hits


def test_close_must_be_above_ma() -> None:
    close = np.full(80, 100.0)
    close[-1] = 99.5
    df = add_mas(_bars(close))
    assert detect_stand_above(df) == []


def test_drop_1330_print() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-08-28 13:00", tz=TPE),
            pd.Timestamp("2026-08-28 13:30", tz=TPE),
        ]
    )
    df = pd.DataFrame(
        {"Open": [1, 1], "High": [1, 1], "Low": [1, 1], "Close": [1, 1], "Volume": [10, 0]},
        index=idx,
    )
    out = drop_close_print(df)
    assert list(out.index) == [idx[0]]


def test_hour_bar_close_and_completed() -> None:
    ts = pd.Timestamp("2026-08-28 10:00", tz=TPE)
    assert hour_bar_close(ts) == pd.Timestamp("2026-08-28 11:00", tz=TPE)
    ts13 = pd.Timestamp("2026-08-28 13:00", tz=TPE)
    assert hour_bar_close(ts13) == pd.Timestamp("2026-08-28 13:30", tz=TPE)
    close = np.full(70, 100.0)
    df = _bars(close)
    df.index = pd.DatetimeIndex(
        [pd.Timestamp("2026-08-28 09:00", tz=TPE) + pd.Timedelta(hours=i) for i in range(5)]
        + list(df.index[5:])
    )
    df = df.iloc[:5]
    # 10:30 → 09:00 bar is closed, 10:00 still forming
    n = completed_bar_count(df, datetime(2026, 8, 28, 10, 30, tzinfo=TPE))
    assert n == 1, n
    n2 = completed_bar_count(df, datetime(2026, 8, 28, 14, 0, tzinfo=TPE))
    assert n2 == 5


def test_pin_keep_puts_1815_first() -> None:
    rows = [
        {"code": "2330", "name": "台積電", "market": "tse", "amount": 9, "close": 1, "symbol": "2330.TW", "rank": 1},
        {"code": "1815", "name": "1815", "market": "otc", "amount": 8, "close": 1, "symbol": "1815.TWO", "rank": 2},
    ]
    out = pin_keep(rows, ["1815"])
    assert out[0]["code"] == "1815"
    assert out[0]["name"] == "富喬"
    assert out[0]["pinned"] is True
    missing = pin_keep([{"code": "2330", "name": "台積電"}], ["1815"])
    assert missing[0]["code"] == "1815"
    assert missing[0]["symbol"] == "1815.TWO"


def test_is_financial_drops_banks_and_brokers() -> None:
    from watch_tw_1h_ma60 import is_financial

    listed = {"2881", "2884", "2801"}
    assert is_financial({"code": "2881", "name": "富邦金"}, listed)
    assert is_financial({"code": "2884", "name": "玉山金"}, listed)
    assert is_financial({"code": "6015", "name": "宏遠證"}, set())
    assert is_financial({"code": "9999", "name": "台中銀"}, set()) is False
    assert is_financial({"code": "2812", "name": "台中銀"}, set())
    assert is_financial({"code": "2897", "name": "王道銀行"}, set())
    assert not is_financial({"code": "2049", "name": "上銀"}, set())
    assert not is_financial({"code": "3049", "name": "精金"}, set())
    assert not is_financial({"code": "1815", "name": "富喬"}, listed)
    assert not is_financial({"code": "2303", "name": "聯電"}, listed)
    assert not is_financial({"code": "2368", "name": "金像電"}, listed)
    assert not is_financial({"code": "2312", "name": "金寶"}, listed)


def test_select_universe_drops_price_over_700() -> None:
    from watch_tw_1h_ma60 import select_universe

    rows = [
        {"code": "2330", "name": "台積電", "close": 1400.0, "amount": 9, "rank": 1, "market": "tse", "symbol": "2330.TW"},
        {"code": "1815", "name": "1815", "close": 125.0, "amount": 8, "rank": 2, "market": "otc", "symbol": "1815.TWO"},
        {"code": "2881", "name": "富邦金", "close": 80.0, "amount": 7.5, "rank": 3, "market": "tse", "symbol": "2881.TW"},
        {"code": "2303", "name": "聯電", "close": 55.0, "amount": 7, "rank": 4, "market": "tse", "symbol": "2303.TW"},
        {"code": "2454", "name": "聯發科", "close": 4100.0, "amount": 6, "rank": 5, "market": "tse", "symbol": "2454.TW"},
    ]
    kept, fin, px = select_universe(
        rows, limit=200, keep=["1815"], max_price=700, drop_finance=True, finance_codes={"2881"}
    )
    assert [r["code"] for r in kept] == ["1815", "2303"]
    assert {r["code"] for r in fin} == {"2881"}
    assert {r["code"] for r in px} == {"2330", "2454"}


def test_cli_defaults() -> None:
    from watch_tw_1h_ma60 import build_parser

    args = build_parser().parse_args([])
    assert args.max_price == 700
    assert args.ma == 60
    assert args.range == "3mo"


def test_market_session_hours() -> None:
    assert market_session(datetime(2026, 8, 28, 10, 0, tzinfo=TPE))
    assert market_session(datetime(2026, 8, 28, 13, 30, tzinfo=TPE))
    assert not market_session(datetime(2026, 8, 28, 13, 40, tzinfo=TPE))
    assert not market_session(datetime(2026, 8, 29, 10, 0, tzinfo=TPE))


def test_next_session_skips_weekend() -> None:
    friday_close = datetime(2026, 8, 28, 15, 0, tzinfo=TPE)
    nxt = next_session_open(friday_close)
    assert nxt.date().isoformat() == "2026-08-31"
    assert nxt.hour == 9


def test_wait_helpers() -> None:
    wait = seconds_until_next_1h(datetime(2026, 8, 28, 10, 1, 0, tzinfo=TPE), extra=8)
    assert 50 * 60 < wait < 60 * 60
    after = datetime(2026, 8, 28, 14, 0, tzinfo=TPE)
    wait2 = seconds_until_next_scan(after)
    assert wait2 > 3600


def test_pair_stand_trades_round_trip_and_month_end() -> None:
    close = np.full(90, 100.0)
    close[70:75] = 110.0
    close[75] = 90.0
    idx = pd.bdate_range("2026-08-03", periods=90, tz=TPE)
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.3,
            "Low": close - 0.3,
            "Close": close,
            "Volume": np.full(90, 1000.0),
        },
        index=idx,
    )
    trips = pair_stand_trades(df, idx[0].date(), idx[-1].date())
    assert len(trips) == 1, trips
    assert trips[0][0] == 70
    assert trips[0][1] == 75
    assert trips[0][2] == "收盤跌回60MA"
    cut = pair_stand_trades(df, idx[60].date(), idx[72].date())
    assert cut == [(70, 72, "期末平倉")], cut
    early = pair_stand_trades(df, idx[0].date(), idx[69].date())
    assert early == []


def _session_frame(day_closes: list[float]) -> pd.DataFrame:
    idx = []
    rows = []
    days = pd.bdate_range("2026-08-03", periods=len(day_closes), tz=TPE)
    for day, px in zip(days, day_closes):
        for hour in (9, 10, 11, 12, 13):
            idx.append(pd.Timestamp(day).replace(hour=hour))
            rows.append(px)
    close = np.array(rows, dtype=float)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.2,
            "Low": close - 0.2,
            "Close": close,
            "Volume": np.full(len(close), 1000.0),
        },
        index=pd.DatetimeIndex(idx),
    )


def test_trend_filter_and_bracket() -> None:
    # 30 天墊高後，倒數第二根跌破 60MA，最後一根站回，均線仍維持 5>20>60。
    df = add_mas(_session_frame([80.0 + i * 0.8 for i in range(30)]))
    prev = len(df) - 2
    df.iloc[prev, df.columns.get_loc("Close")] = float(df["MA60"].iloc[prev]) - 0.3
    df = add_mas(df)
    df.iloc[-1, df.columns.get_loc("Close")] = 104.5
    df.iloc[-1, df.columns.get_loc("Open")] = 104.4
    df.iloc[-1, df.columns.get_loc("High")] = 104.7
    df.iloc[-1, df.columns.get_loc("Low")] = 104.3
    df = add_mas(df)
    assert trend_entry_ok(df, len(df) - 1)

    flat = add_mas(_session_frame([100.0] * 24))
    flat.iloc[-1, flat.columns.get_loc("Close")] = 102.0
    flat = add_mas(flat)
    assert not trend_entry_ok(flat, len(flat) - 1)

    # 停損：下一根低點穿過 -2%。
    stop_df = df.copy()
    nxt = stop_df.iloc[-1].copy()
    stop_df.loc[stop_df.index[-1] + pd.Timedelta(hours=1)] = nxt
    stop_df.iloc[-1, stop_df.columns.get_loc("Open")] = 104.4
    stop_df.iloc[-1, stop_df.columns.get_loc("Low")] = 104.5 * 0.97
    stop_df.iloc[-1, stop_df.columns.get_loc("High")] = 104.8
    stop_df.iloc[-1, stop_df.columns.get_loc("Close")] = 103.0
    trips = pair_trend_bracket_trades(stop_df, stop_df.index[0].date(), stop_df.index[-1].date())
    assert len(trips) == 1, trips
    assert trips[0][2] == "停損"
    assert abs(trips[0][3] - 104.5 * 0.98) < 1e-9

    # 同一根又停損又停利，先算停損。
    both = stop_df.copy()
    both.iloc[-1, both.columns.get_loc("High")] = 104.5 * 1.04
    trips = pair_trend_bracket_trades(both, both.index[0].date(), both.index[-1].date())
    assert trips[0][2] == "停損"


def test_filter_hits_days() -> None:
    close = np.full(80, 100.0)
    close[-1] = 102.0
    df = add_mas(_bars(close))
    row = {"code": "2330", "name": "台積電", "symbol": "2330.TW", "rank": 1, "amount": 1}
    old = hit_from_row(df, len(df) - 1, row)
    old.ts = pd.Timestamp("2026-08-20 11:00", tz=TPE)
    new = hit_from_row(df, len(df) - 1, row)
    new.ts = pd.Timestamp("2026-08-27 11:00", tz=TPE)
    kept = filter_hits_days([old, new], 3, datetime(2026, 8, 28, 16, 0, tzinfo=TPE))
    assert [h.ts.day for h in kept] == [27]


def test_session_dates_back() -> None:
    friday = datetime(2026, 8, 28, 16, 0, tzinfo=TPE)
    got = {d.isoformat() for d in session_dates_back(3, friday)}
    assert got == {"2026-08-26", "2026-08-27", "2026-08-28"}


def test_write_html_report() -> None:
    from watch_tw_1h_ma60 import write_html_report

    close = np.full(80, 100.0)
    close[-1] = 102.0
    df = add_mas(_bars(close))
    hits_i = detect_stand_above(df)
    row = {"code": "1815", "name": "富喬", "symbol": "1815.TWO", "rank": 20, "amount": 1}
    hit = hit_from_row(df, hits_i[-1], row)
    hit.ts = pd.Timestamp("2026-08-28 10:00", tz=TPE)
    hit._df = df  # type: ignore[attr-defined]
    out_dir = Path("/tmp/tw-1h-ma60-html-test")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = write_html_report(
        out_dir / "index.html",
        [hit],
        [row],
        "近10個交易日",
        "20260828",
        chart_mode="all",
        max_price=700,
    )
    text = path.read_text(encoding="utf-8")
    assert "1815" in text
    assert "站上" in text
    assert "不含金融股" in text
    assert "data:image/png;base64," in text
    assert "src='img/" not in text
    assert (out_dir / "index.html").exists()


def main() -> int:
    test_detect_stand_above_cross()
    test_already_above_does_not_fire()
    test_only_first_cross_fires()
    test_close_must_be_above_ma()
    test_drop_1330_print()
    test_hour_bar_close_and_completed()
    test_pin_keep_puts_1815_first()
    test_is_financial_drops_banks_and_brokers()
    test_select_universe_drops_price_over_700()
    test_cli_defaults()
    test_market_session_hours()
    test_next_session_skips_weekend()
    test_wait_helpers()
    test_pair_stand_trades_round_trip_and_month_end()
    test_trend_filter_and_bracket()
    test_filter_hits_days()
    test_session_dates_back()
    test_write_html_report()
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
