#!/usr/bin/env python3
"""畫 TQQQ 三個月回測圖。讀 /tmp/tqqq_1m.pkl，不下單。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nq_gork_linear_combo import OPTIMIZED, add_mas  # noqa: E402
from tqqq_gork_linear_pct import ET, TPE, run_pct, window  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "tqqq-gork-linear-202609" / "img"
font_manager.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")
plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
plt.rcParams["axes.unicode_minus"] = False


def candles(ax, ohlc: pd.DataFrame) -> None:
    if ohlc.empty:
        return
    width = (ohlc.index[1] - ohlc.index[0]) * 0.7 if len(ohlc) > 1 else pd.Timedelta(minutes=4)
    for ts, row in ohlc.iterrows():
        color = "#16a34a" if row.close >= row.open else "#dc2626"
        ax.vlines(ts, row.low, row.high, color=color, linewidth=0.6)
        ax.bar(
            ts, abs(row.close - row.open) or 0.01, bottom=min(row.open, row.close),
            width=width, color=color, align="center", linewidth=0,
        )


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = df.resample(rule, label="right", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")
    )
    return out.dropna()


def marks(ax, rows: pd.DataFrame) -> None:
    for r in rows.itertuples():
        color = "#15803d" if r.side == "L" else "#b91c1c"
        ax.scatter(r.tpe, r.entry, marker="^" if r.side == "L" else "v", s=36, color=color, zorder=5)
        ax.scatter(r.xtpe, r.exit, marker="x", s=28, color="#0f172a", zorder=5)


def main() -> None:
    df = pd.read_pickle("/tmp/tqqq_1m.pkl")
    df.index = df.index.tz_convert(ET)
    df = add_mas(df)
    tr = window(run_pct(df, OPTIMIZED, 3.0), "2026-09-03", "2026-12-03")
    dft = df.copy()
    dft.index = dft.index.tz_convert(TPE)
    dft = dft.loc["2026-09-03":"2026-12-02 23:59"]
    OUT.mkdir(parents=True, exist_ok=True)

    eq = tr.ret.cumsum() * 100
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(tr.tpe, eq, color="#1d4ed8", linewidth=1.4)
    ax.axhline(0, color="#94a3b8", linewidth=0.8)
    ax.fill_between(tr.tpe, eq, 0, where=eq >= 0, color="#16a34a", alpha=0.15)
    ax.fill_between(tr.tpe, eq, 0, where=eq < 0, color="#dc2626", alpha=0.15)
    ax.set_title("累計報酬％（每筆相加，進場時間，台北）")
    ax.set_ylabel("%")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "equity.png", dpi=120)
    plt.close()

    months = [("09", "2026-09-03", "2026-10-01"), ("10", "2026-10-01", "2026-11-01"), ("11", "2026-11-01", "2026-12-03")]
    h2 = resample(dft, "2h")
    for name, a, b in months:
        sl = h2.loc[a:b]
        sub = tr[(tr.tpe >= pd.Timestamp(a, tz=TPE)) & (tr.tpe < pd.Timestamp(b, tz=TPE))]
        fig, ax = plt.subplots(figsize=(16, 6))
        candles(ax, sl)
        marks(ax, sub)
        ax.set_title(f"{name} 月　2 小時 K　▲多進場　▼空進場　×出場")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d", tz=dft.index.tz))
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(OUT / f"month_{name}.png", dpi=110)
        plt.close()

    m5 = resample(dft, "5min")
    for day, g in tr.groupby(tr.tpe.dt.strftime("%m%d")):
        t0 = g.tpe.min() - pd.Timedelta(hours=2)
        t1 = g.xtpe.max() + pd.Timedelta(hours=1)
        sl = m5.loc[t0:t1]
        fig, ax = plt.subplots(figsize=(13, 5.2))
        candles(ax, sl)
        marks(ax, g)
        ax.set_title(f"{g.tpe.iloc[0].strftime('%m-%d')} 台北　5 分 K")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=dft.index.tz))
        fig.tight_layout()
        fig.savefig(OUT / f"day_{day}.png", dpi=100)
        plt.close()
    print(f"charts {len(list(OUT.glob('*.png')))} -> {OUT}")


if __name__ == "__main__":
    main()
