"""台股五分／十五分 K 回測：成交額前 N、多方站上或空方跌破 MA240。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from tw.kline import fetch_bars_many, regular_session
from tw.ranking import (
    RankedStock,
    fetch_daily_turnover_ranking,
    filter_by_price,
    filter_etfs,
    filter_financials,
    filter_telecoms,
)
from tw.signals import AlertSnapshot, iter_15m_ma240_alerts, iter_5m_ma240_alerts

TAIPEI = ZoneInfo("Asia/Taipei")


@dataclass(frozen=True)
class BacktestConfig:
    days: int = 5
    top: int = 100
    max_price: float | None = 500.0
    exclude_etf: bool = True
    exclude_financial: bool = True
    exclude_telecom: bool = True
    kline_range: str = "1mo"
    daily_range: str = "2y"
    today: date | None = None
    start: date | None = None
    end: date | None = None
    timeout: int = 20
    side: str = "long"
    range_notes: list[str] = field(default_factory=list)


@dataclass
class DayUniverse:
    day: date
    rank_time: str | None
    universe: list[RankedStock]
    candidates: list[RankedStock]
    price_dropped: int
    etf_dropped: int
    financial_dropped: int
    telecom_dropped: int


@dataclass
class BacktestHit:
    day: date
    stock: RankedStock
    snapshot: AlertSnapshot
    frame: pd.DataFrame
    daily: pd.DataFrame | None = None
    signal_tf: str = "5m"


@dataclass
class BacktestResult:
    scanned_at: datetime
    days: list[date]
    universes: dict[date, DayUniverse]
    hits: list[BacktestHit]
    skipped: list[tuple[date, RankedStock, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    signal_tf: str = "5m"
    side: str = "long"
    top: int = 100

    def hits_on(self, day: date) -> list[BacktestHit]:
        return [h for h in self.hits if h.day == day]


def run_5m_backtest(
    config: BacktestConfig | None = None,
    session: requests.Session | None = None,
) -> BacktestResult:
    cfg = config or BacktestConfig()
    sess = session or requests.Session()
    as_of = cfg.today or datetime.now(TAIPEI).date()
    universes = _load_session_universes(cfg, as_of, sess)
    days = [item.day for item in universes]
    by_day = {item.day: item for item in universes}

    symbols = list(
        dict.fromkeys(stock.symbol for item in universes for stock in item.candidates)
    )
    frames = _fetch_five_minute(symbols, cfg)
    universes, days, by_day = _drop_days_without_bars(cfg, universes, frames)

    hits: list[BacktestHit] = []
    skipped: list[tuple[date, RankedStock, str]] = []
    for item in universes:
        since = pd.Timestamp(item.day, tz=TAIPEI)
        until = since + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        for stock in item.candidates:
            df = frames.get(stock.symbol)
            if df is None or df.empty:
                skipped.append((item.day, stock, "無五分 K 資料"))
                continue
            if len(df) < 241:
                skipped.append((item.day, stock, f"五分 K 不足 241 根（{len(df)}）"))
                continue
            alerts = iter_5m_ma240_alerts(df, since=since, until=until, side=cfg.side)
            if not alerts:
                continue
            for snap in alerts:
                hits.append(
                    BacktestHit(day=item.day, stock=stock, snapshot=snap, frame=df)
                )

    hits.sort(key=lambda h: (h.day, h.snapshot.timestamp, h.stock.rank))
    _attach_daily_frames(hits, cfg.daily_range)
    return BacktestResult(
        scanned_at=datetime.now(TAIPEI),
        days=days,
        universes=by_day,
        hits=hits,
        skipped=skipped,
        signal_tf="5m",
        side=cfg.side,
        top=cfg.top,
        errors=list(cfg.range_notes),
    )


def run_15m_backtest(
    config: BacktestConfig | None = None,
    session: requests.Session | None = None,
) -> BacktestResult:
    cfg = config or BacktestConfig()
    sess = session or requests.Session()
    as_of = cfg.today or datetime.now(TAIPEI).date()
    universes = _load_session_universes(cfg, as_of, sess)
    days = [item.day for item in universes]
    by_day = {item.day: item for item in universes}

    symbols = list(
        dict.fromkeys(stock.symbol for item in universes for stock in item.candidates)
    )
    frames = _fetch_five_minute(symbols, cfg, note="合成十五分")
    universes, days, by_day = _drop_days_without_bars(cfg, universes, frames)

    hits: list[BacktestHit] = []
    skipped: list[tuple[date, RankedStock, str]] = []
    for item in universes:
        since = pd.Timestamp(item.day, tz=TAIPEI)
        until = since + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        for stock in item.candidates:
            df = frames.get(stock.symbol)
            if df is None or df.empty:
                skipped.append((item.day, stock, "無五分 K 資料"))
                continue
            if len(df) < 721:
                skipped.append((item.day, stock, f"五分 K 不足 721 根（{len(df)}）"))
                continue
            alerts = iter_15m_ma240_alerts(df, since=since, until=until, side=cfg.side)
            if not alerts:
                continue
            for snap in alerts:
                hits.append(
                    BacktestHit(
                        day=item.day,
                        stock=stock,
                        snapshot=snap,
                        frame=df,
                        signal_tf="15m",
                    )
                )

    hits.sort(key=lambda h: (h.day, h.snapshot.timestamp, h.stock.rank))
    _attach_daily_frames(hits, cfg.daily_range)
    return BacktestResult(
        scanned_at=datetime.now(TAIPEI),
        days=days,
        universes=by_day,
        hits=hits,
        skipped=skipped,
        signal_tf="15m",
        side=cfg.side,
        top=cfg.top,
        errors=list(cfg.range_notes),
    )


def _fetch_five_minute(
    symbols: list[str],
    cfg: BacktestConfig,
    note: str = "",
) -> dict[str, pd.DataFrame]:
    suffix = f"，{note}" if note else ""
    start_d, end_d = _kline_window(cfg)
    if start_d is not None and end_d is not None:
        print(
            f"五分K下載 {len(symbols)} 檔（Yahoo {start_d.isoformat()}～{end_d.isoformat()}{suffix}）",
            flush=True,
        )
        frames = fetch_bars_many(
            symbols,
            interval="5m",
            start=start_d,
            end=end_d,
            closed_only=True,
        )
    else:
        print(f"五分K下載 {len(symbols)} 檔（Yahoo {cfg.kline_range}{suffix}）", flush=True)
        frames = fetch_bars_many(
            symbols, interval="5m", range_=cfg.kline_range, closed_only=True
        )
    kept = {symbol: regular_session(frame) for symbol, frame in frames.items()}
    spans = [frame.index.min() for frame in kept.values() if frame is not None and not frame.empty]
    if spans:
        first = min(spans)
        print(f"五分K實際起點 {first}", flush=True)
        if cfg.start is not None and cfg.start < first.date():
            missing_end = first.date() - timedelta(days=1)
            cfg.range_notes.append(
                f"Yahoo 五分K只留近 60 天，實際自 {first.date().isoformat()} 起；"
                f"{cfg.start.isoformat()}～{missing_end.isoformat()} 沒有K，無法回測"
            )
    return kept


def _drop_days_without_bars(
    cfg: BacktestConfig,
    universes: list[DayUniverse],
    frames: dict[str, pd.DataFrame],
) -> tuple[list[DayUniverse], list[date], dict[date, DayUniverse]]:
    """沒有任何五分K的交易日留在備註，不當成『掃過但沒訊號』。"""
    covered = {
        ts.date()
        for frame in frames.values()
        if frame is not None and not frame.empty
        for ts in frame.index
    }
    if not covered:
        days = [item.day for item in universes]
        return universes, days, {item.day: item for item in universes}
    kept = [item for item in universes if item.day in covered]
    dropped = [item.day for item in universes if item.day not in covered]
    if dropped and not any("沒有K" in note for note in cfg.range_notes):
        cfg.range_notes.append(
            f"{dropped[0].isoformat()}～{dropped[-1].isoformat()} 共 {len(dropped)} 個交易日沒有五分K"
        )
    days = [item.day for item in kept]
    return kept, days, {item.day: item for item in kept}


def _kline_window(cfg: BacktestConfig) -> tuple[date | None, date | None]:
    """日期區間回測才指定起迄。Yahoo 五分K大約只留近 60 天，起點不會再往前。"""
    if cfg.start is None or cfg.end is None:
        return None, None
    earliest = datetime.now(TAIPEI).date() - timedelta(days=58)
    start = max(cfg.start - timedelta(days=21), earliest)
    return start, cfg.end + timedelta(days=1)


def _load_range_universes(
    cfg: BacktestConfig,
    sess: requests.Session,
) -> list[DayUniverse]:
    if cfg.start is None or cfg.end is None:
        raise RuntimeError("日期區間回測需要起始日與結束日")
    if cfg.end < cfg.start:
        raise RuntimeError("結束日早於起始日")
    found: list[DayUniverse] = []
    current = cfg.start
    while current <= cfg.end:
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue
        try:
            universe, rank_time = fetch_daily_turnover_ranking(
                current, top=cfg.top, session=sess, timeout=cfg.timeout
            )
        except Exception as exc:  # noqa: BLE001
            print(f"{current.isoformat()} 排行略過：{exc}", flush=True)
            cfg.range_notes.append(f"{current.isoformat()} 無盤後成交額，略過")
            current += timedelta(days=1)
            continue
        if len(universe) < 50:
            print(f"{current.isoformat()} 排行略過：只有 {len(universe)} 檔", flush=True)
            cfg.range_notes.append(f"{current.isoformat()} 成交額名單不足，略過")
            current += timedelta(days=1)
            continue
        priced = (
            filter_by_price(universe, cfg.max_price)
            if cfg.max_price is not None
            else list(universe)
        )
        after_etf = filter_etfs(priced) if cfg.exclude_etf else priced
        after_fin = filter_financials(after_etf) if cfg.exclude_financial else after_etf
        candidates = filter_telecoms(after_fin) if cfg.exclude_telecom else after_fin
        found.append(
            DayUniverse(
                day=current,
                rank_time=rank_time,
                universe=universe,
                candidates=candidates,
                price_dropped=len(universe) - len(priced),
                etf_dropped=len(priced) - len(after_etf),
                financial_dropped=len(after_etf) - len(after_fin),
                telecom_dropped=len(after_fin) - len(candidates),
            )
        )
        print(
            f"{current.isoformat()} 成交額前 {len(universe)} → "
            f"價{found[-1].price_dropped}/ETF{found[-1].etf_dropped}/"
            f"金融{found[-1].financial_dropped}/電信{found[-1].telecom_dropped} "
            f"→ 掃描 {len(candidates)}",
            flush=True,
        )
        current += timedelta(days=1)
    if not found:
        raise RuntimeError(
            f"{cfg.start.isoformat()}～{cfg.end.isoformat()} 沒有可用的成交額交易日"
        )
    return found


def _load_session_universes(
    cfg: BacktestConfig,
    as_of: date,
    sess: requests.Session,
) -> list[DayUniverse]:
    if cfg.start is not None and cfg.end is not None:
        return _load_range_universes(cfg, sess)
    current = as_of
    found: list[DayUniverse] = []
    scanned = 0
    last_error: Exception | None = None
    while len(found) < cfg.days and scanned < 18:
        if current.weekday() < 5:
            scanned += 1
            try:
                universe, rank_time = fetch_daily_turnover_ranking(
                    current, top=cfg.top, session=sess, timeout=cfg.timeout
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"{current.isoformat()} 排行略過：{exc}", flush=True)
                current -= timedelta(days=1)
                continue
            if len(universe) < 50:
                last_error = ValueError(f"只有 {len(universe)} 檔")
                current -= timedelta(days=1)
                continue
            priced = (
                filter_by_price(universe, cfg.max_price)
                if cfg.max_price is not None
                else list(universe)
            )
            after_etf = filter_etfs(priced) if cfg.exclude_etf else priced
            after_fin = (
                filter_financials(after_etf) if cfg.exclude_financial else after_etf
            )
            candidates = (
                filter_telecoms(after_fin) if cfg.exclude_telecom else after_fin
            )
            found.append(
                DayUniverse(
                    day=current,
                    rank_time=rank_time,
                    universe=universe,
                    candidates=candidates,
                    price_dropped=len(universe) - len(priced),
                    etf_dropped=len(priced) - len(after_etf),
                    financial_dropped=len(after_etf) - len(after_fin),
                    telecom_dropped=len(after_fin) - len(candidates),
                )
            )
            print(
                f"{current.isoformat()} 成交額前 {len(universe)} → "
                f"價{found[-1].price_dropped}/ETF{found[-1].etf_dropped}/"
                f"金融{found[-1].financial_dropped}/電信{found[-1].telecom_dropped} "
                f"→ 掃描 {len(candidates)}",
                flush=True,
            )
        current -= timedelta(days=1)
    found.reverse()
    if len(found) < cfg.days:
        detail = f"（{last_error}）" if last_error else ""
        raise RuntimeError(f"湊不滿 {cfg.days} 個已公布交易日{detail}")
    return found


def _attach_daily_frames(hits: list[BacktestHit], range_: str) -> None:
    symbols = list(dict.fromkeys(hit.stock.symbol for hit in hits))
    if not symbols:
        return
    print(f"日K下載 {len(symbols)} 檔（Yahoo {range_}）", flush=True)
    dailies = fetch_bars_many(symbols, interval="1d", range_=range_, closed_only=False)
    for hit in hits:
        frame = dailies.get(hit.stock.symbol)
        hit.daily = None if frame is None or frame.empty else frame
