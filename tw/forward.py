"""訊號進場後，同一交易日往後看固定分鐘的漲跌。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tw.backtest_5m import BacktestHit


HOLD_MINUTES = 60


@dataclass(frozen=True)
class HourLater:
    entry: float
    later: float
    later_ts: pd.Timestamp
    side: str = "long"

    @property
    def ret_pct(self) -> float:
        if not self.entry:
            return 0.0
        raw = (self.later / self.entry - 1.0) * 100.0
        return -raw if self.side == "short" else raw

    @property
    def win(self) -> bool:
        if self.side == "short":
            return self.later < self.entry
        return self.later > self.entry

    @property
    def flat(self) -> bool:
        return self.later == self.entry


@dataclass(frozen=True)
class HourLaterStats:
    n_hits: int
    n_scored: int
    n_short: int
    wins: int
    flats: int
    losses: int
    avg_pct: float | None
    med_pct: float | None

    @property
    def win_rate(self) -> float | None:
        if self.n_scored <= 0:
            return None
        return self.wins / self.n_scored * 100.0


@dataclass(frozen=True)
class BookStats:
    """等權逐筆。沒有停損，所以沒有 R，損益是進場價的百分比。"""

    n_hits: int
    n_scored: int
    n_open: int
    wins: int
    flats: int
    losses: int
    win_rate: float | None
    sum_pct: float | None
    avg_pct: float | None
    max_loss_pct: float | None
    compound_pct: float | None
    max_drawdown_pct: float | None


def hour_later(
    frame: pd.DataFrame | None,
    ts: pd.Timestamp,
    entry: float,
    minutes: int = HOLD_MINUTES,
    side: str = "long",
) -> HourLater | None:
    """進場收盤 vs 同一交易日 +minutes 那根五分K收盤。尾盤不夠則 None。空方以價格下跌為贏。"""
    if frame is None or frame.empty or "close" not in frame.columns or not entry:
        return None
    work = frame.sort_index()
    mark = pd.Timestamp(ts)
    idx = work.index
    if not isinstance(idx, pd.DatetimeIndex):
        return None
    if idx.tz is not None:
        mark = mark.tz_convert(idx.tz) if mark.tzinfo else mark.tz_localize(idx.tz)
    elif mark.tzinfo is not None:
        mark = mark.tz_localize(None)
    target = mark + pd.Timedelta(minutes=minutes)
    day = mark.date()
    later = work[(idx >= target) & (pd.Series(idx.date, index=idx) == day)]
    if later.empty:
        return None
    row = later.iloc[0]
    return HourLater(
        entry=float(entry),
        later=float(row["close"]),
        later_ts=later.index[0],
        side=side,
    )


def book_stats(hits: list[BacktestHit], minutes: int = HOLD_MINUTES) -> BookStats:
    """依進場時間把每一筆獨立複利串起來。同時持倉沒有拆資金，回撤是這條串接曲線。"""
    scored: list[tuple[pd.Timestamp, HourLater]] = []
    open_n = 0
    for hit in hits:
        move = hour_later_for_hit(hit, minutes=minutes)
        if move is None:
            open_n += 1
            continue
        scored.append((pd.Timestamp(hit.snapshot.timestamp), move))
    scored.sort(key=lambda item: item[0])
    rets = [move.ret_pct for _, move in scored]
    if not rets:
        return BookStats(
            n_hits=len(hits),
            n_scored=0,
            n_open=open_n,
            wins=0,
            flats=0,
            losses=0,
            win_rate=None,
            sum_pct=None,
            avg_pct=None,
            max_loss_pct=None,
            compound_pct=None,
            max_drawdown_pct=None,
        )
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for ret in rets:
        equity *= 1.0 + ret / 100.0
        peak = max(peak, equity)
        if peak > 0:
            max_dd = max(max_dd, (peak - equity) / peak * 100.0)
    wins = sum(1 for ret in rets if ret > 0)
    flats = sum(1 for ret in rets if ret == 0)
    return BookStats(
        n_hits=len(hits),
        n_scored=len(rets),
        n_open=open_n,
        wins=wins,
        flats=flats,
        losses=len(rets) - wins - flats,
        win_rate=wins / len(rets) * 100.0,
        sum_pct=sum(rets),
        avg_pct=sum(rets) / len(rets),
        max_loss_pct=min(rets),
        compound_pct=(equity - 1.0) * 100.0,
        max_drawdown_pct=max_dd,
    )


def hour_later_for_hit(hit: BacktestHit, minutes: int = HOLD_MINUTES) -> HourLater | None:
    side = getattr(hit.snapshot, "side", "long")
    return hour_later(
        hit.frame, hit.snapshot.timestamp, hit.snapshot.close, minutes=minutes, side=side
    )


def summarize_hour_later(hits: list[BacktestHit], minutes: int = HOLD_MINUTES) -> HourLaterStats:
    scored: list[HourLater] = []
    short = 0
    for hit in hits:
        move = hour_later_for_hit(hit, minutes=minutes)
        if move is None:
            short += 1
        else:
            scored.append(move)
    rets = [m.ret_pct for m in scored]
    return HourLaterStats(
        n_hits=len(hits),
        n_scored=len(scored),
        n_short=short,
        wins=sum(1 for m in scored if m.win),
        flats=sum(1 for m in scored if m.flat),
        losses=sum(1 for m in scored if not m.win and not m.flat),
        avg_pct=(sum(rets) / len(rets)) if rets else None,
        med_pct=(float(pd.Series(rets).median()) if rets else None),
    )
