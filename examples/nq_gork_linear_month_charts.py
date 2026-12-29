#!/usr/bin/env python3
"""畫 2026-11 回測的權益曲線與每日 5 分 K（只讀 Yahoo，不下單）。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nq_gork_linear_combo import add_mas, htf_15m, run, OPTIMIZED  # noqa: E402

TPE = "Asia/Taipei"
OUT = Path(__file__).resolve().parents[1] / "docs" / "nq-gork-linear-202611" / "img"
font_manager.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")
plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
plt.rcParams["axes.unicode_minus"] = False


def candles(ax, ohlc: pd.DataFrame) -> None:
    if ohlc.empty:
        return
    width = (ohlc.index[1] - ohlc.index[0]) * 0.7 if len(ohlc) > 1 else pd.Timedelta(minutes=4)
    for ts, row in ohlc.iterrows():
        up = row.close >= row.open
        color = "#16a34a" if up else "#dc2626"
        ax.vlines(ts, row.low, row.high, color=color, linewidth=0.6)
        ax.bar(ts, abs(row.close - row.open) or 0.25, bottom=min(row.open, row.close),
               width=width, color=color, align="center", linewidth=0)


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = df.resample(rule, label="right", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")
    )
    return out.dropna()


def main() -> None:
    src = Path("/tmp/nq_nov3_dec2.pkl")
    df = pd.read_pickle(src)
    df.index = df.index.tz_convert("America/New_York")
    df = add_mas(df)
    ready_at = df.index[(htf_15m(df).ma60.notna() & df.ma200.notna())][0]
    tr, _ = run(df, OPTIMIZED)
    tr = tr.copy()
    tr["xt_tpe"] = tr.xt.dt.tz_convert(TPE)
    tr["risk_pts"] = tr.apply(lambda r: r.risk if r.side == "S" else r.dist200 + 10.0, axis=1)
    tr["R"] = tr.pnl / tr.risk_pts
    start = pd.Timestamp("2026-11-03", tz=TPE)
    end = pd.Timestamp("2026-12-03", tz=TPE)
    tr = tr[(tr.tpe >= start) & (tr.tpe < end) & (tr.et >= ready_at)].reset_index(drop=True)
    # 11/26 12:44 空單停損落在休市跳空之後。引擎記停損價，圖上改標重開盤的開盤價。
    gap = tr.tpe.dt.strftime("%m-%d %H:%M") == "11-26 12:44"
    tr.loc[gap, "exit"] = 26580.0
    tr.loc[gap, "pnl"] = tr.loc[gap, "entry"] - 26580.0

    dft = df.copy()
    dft.index = dft.index.tz_convert(TPE)
    OUT.mkdir(parents=True, exist_ok=True)

    eq = tr.pnl.cumsum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(tr.tpe, eq, color="#1d4ed8", linewidth=1.4)
    ax.axhline(0, color="#94a3b8", linewidth=0.8)
    ax.fill_between(tr.tpe, eq, 0, where=eq >= 0, color="#16a34a", alpha=0.15)
    ax.fill_between(tr.tpe, eq, 0, where=eq < 0, color="#dc2626", alpha=0.15)
    ax.set_title("累計點數（進場時間，台北）")
    ax.set_ylabel("點")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "equity.png", dpi=120)
    plt.close()

    m30 = resample(dft.loc["2026-11-04 23:00":"2026-12-02 23:59"], "30min")
    fig, ax = plt.subplots(figsize=(16, 6))
    candles(ax, m30)
    for r in tr.itertuples():
        c = "#15803d" if r.side == "L" else "#b91c1c"
        ax.scatter(r.tpe, r.entry, marker="^" if r.side == "L" else "v", s=28, color=c, zorder=5)
        ax.scatter(r.xt_tpe, r.exit, marker="x", s=22, color="#0f172a", zorder=5)
    ax.set_title("30 分 K　▲多進場　▼空進場　×出場")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d", tz=dft.index.tz))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "month_30m.png", dpi=110)
    plt.close()

    m5 = resample(dft, "5min")
    for day, g in tr.groupby(tr.tpe.dt.strftime("%m-%d")):
        t0 = g.tpe.min() - pd.Timedelta(hours=2)
        t1 = g.xt_tpe.max() + pd.Timedelta(hours=1)
        day_start = pd.Timestamp(g.tpe.min().strftime("%Y-%m-%d"), tz=TPE)
        t0 = max(t0, day_start - pd.Timedelta(hours=6))
        sl = m5.loc[t0:t1]
        fig, ax = plt.subplots(figsize=(13, 5.2))
        candles(ax, sl)
        for r in g.itertuples():
            c = "#15803d" if r.side == "L" else "#b91c1c"
            ax.scatter(r.tpe, r.entry, marker="^" if r.side == "L" else "v", s=60, color=c, zorder=5)
            ax.scatter(r.xt_tpe, r.exit, marker="x", s=40, color="#0f172a", zorder=5)
            ax.annotate(f"{'+' if r.pnl>=0 else ''}{r.pnl:.1f}", (r.xt_tpe, r.exit),
                        textcoords="offset points", xytext=(4, 6), fontsize=8, color="#0f172a")
        ax.set_title(f"{day} 台北　5 分 K")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=dft.index.tz))
        fig.tight_layout()
        fig.savefig(OUT / f"day_{day.replace('-', '')}.png", dpi=110)
        plt.close()
    print(f"charts {len(list(OUT.glob('*.png')))} -> {OUT}")


if __name__ == "__main__":
    main()
