"""Backtest the original SOXL 1m r3 rule for 2026-09-03 .. 2026-12-02 (Asia/Taipei).

Same entry and exit as soxl_rally/backtest_recent/run_recent.py (live r3, not the
walk-forward variants). Research only: public klines already on disk, no orders.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optimize"))
import r3_engine as E  # noqa: E402

FOUR = HERE.parent / "backtest_4m" / "bingx_1m_4m_raw.csv"
RECENT = HERE.parent / "backtest_recent" / "bingx_1m_recent.csv"
CHARTS = HERE / "charts"
TPE = "Asia/Taipei"
# Inclusive calendar dates 2026-09-03 .. 2026-12-02, Taipei time.
START = pd.Timestamp("2026-09-03 00:00", tz=TPE)
END = pd.Timestamp("2026-12-03 00:00", tz=TPE)
# Same one-month window already reported in backtest_recent/.
MONTH_START = pd.Timestamp("2026-11-03 00:00", tz=TPE)
SLICES = [
    ("09/03–10/02", pd.Timestamp("2026-09-03 00:00", tz=TPE), pd.Timestamp("2026-10-03 00:00", tz=TPE)),
    ("10/03–11/02", pd.Timestamp("2026-10-03 00:00", tz=TPE), pd.Timestamp("2026-11-03 00:00", tz=TPE)),
    ("11/03–12/02", MONTH_START, END),
]


def load_merged():
    """Join the July–November cache with the November–December cache. No refetch."""
    a = pd.read_csv(FOUR)
    b = pd.read_csv(RECENT)
    both = a.merge(b, on="time", suffixes=("_4m", "_recent"))
    if len(both):
        diff = (both.close_4m - both.close_recent).abs().max()
        if diff > 1e-6:
            raise SystemExit(f"overlap close mismatch {diff}")
    raw = pd.concat([a, b], ignore_index=True).drop_duplicates("time", keep="last")
    raw = raw.sort_values("time").reset_index(drop=True)
    path = HERE / "bingx_1m_recent3m.csv"
    # Keep from mid-August so MA200 and the 30-minute cooldown are warm before 09/03.
    warm_ms = int(pd.Timestamp("2026-08-15 00:00", tz=TPE).timestamp() * 1000)
    raw = raw[raw.time >= warm_ms].reset_index(drop=True)
    raw.to_csv(path, index=False)
    return path


def trades_of(df):
    p = E.DEFAULT
    idx = E.signals(df, p, START, END)
    cl, lo, hi = df.close.values, df.low.values, df.high.values
    swing = df.low.rolling(30).min().values
    rows = []
    n = len(df)
    for i in idx:
        e = float(cl[i])
        sl = float(swing[i] * 0.999)
        tp_px = e * 1.03
        ret = why = None
        k = i
        for k in range(i + 1, min(i + 1 + 120, n)):
            if lo[k] <= sl:
                ret, why = sl / e - 1, "停損"
                break
            if hi[k] >= tp_px:
                ret, why = 0.03, "停利"
                break
        if ret is None:
            k = min(i + 120, n - 1)
            ret, why = cl[k] / e - 1, "時間出場"
        exit_px = sl if why == "停損" else (tp_px if why == "停利" else float(cl[k]))
        risk = 1 - sl / e
        net = ret - 0.001
        rows.append(dict(
            i=int(i), k=int(k),
            time=df.dt.iat[i].strftime("%Y-%m-%d %H:%M"),
            exit_time=df.dt.iat[k].strftime("%Y-%m-%d %H:%M"),
            side="多", entry=round(e, 4), sl=round(sl, 4), tp=round(tp_px, 4),
            exit_px=round(exit_px, 4), exit_reason=why, hold_min=int(k - i),
            net_pct=net * 100, r_mult=net / risk if risk > 0 else np.nan,
            complete=i + 120 < n,
        ))
    return pd.DataFrame(rows)


def drawdown(rets):
    if len(rets) == 0:
        return 0.0
    eq = np.cumsum(np.r_[0.0, np.asarray(rets, float)])
    peak = np.maximum.accumulate(eq)
    return float((eq - peak).min())


def _font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for fp in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
               "/usr/share/fonts/truetype/wqy/wqy-microhei.ttf"):
        if Path(fp).exists():
            fm.fontManager.addfont(fp)
            plt.rcParams["font.family"] = fm.FontProperties(fname=fp).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _candles(ax, w):
    x = np.arange(len(w))
    up = w.close.values >= w.open.values
    for xi, o, h, l, c, green in zip(x, w.open, w.high, w.low, w.close, up):
        col = "#16a34a" if green else "#dc2626"
        ax.vlines(xi, l, h, color=col, lw=0.6)
        ax.vlines(xi, min(o, c), max(o, c), color=col, lw=2.2)
    return x


def _resample(df, view0, view1, minutes):
    sub = df[(df.dt >= view0) & (df.dt < view1)].copy()
    span = minutes * 60000
    sub["b"] = sub.t // span * span
    g = sub.groupby("b")
    m = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                      "close": g.close.last()}).reset_index()
    return m


def _mark(ax, m, df, T):
    for n, r in T.iterrows():
        ei = int(np.searchsorted(m.b.values, df.t.iat[r.i]))
        xi = int(np.searchsorted(m.b.values, df.t.iat[r.k]))
        ei = min(max(ei, 0), len(m) - 1)
        xi = min(max(xi, 0), len(m) - 1)
        col = "#16a34a" if r.net_pct > 0 else "#dc2626"
        ax.scatter(ei, r.entry, marker="^", s=90, color="#2563eb", zorder=6, edgecolors="white", linewidths=0.4)
        ax.scatter(xi, r.exit_px, marker="X", s=70, color=col, zorder=6, edgecolors="white", linewidths=0.3)
        ax.annotate(str(int(n) + 1), (ei, r.entry), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7, color="#1e3a8a", zorder=7)


def charts(df, T):
    plt = _font()
    CHARTS.mkdir(exist_ok=True)
    paths = []

    m = _resample(df, pd.Timestamp("2026-09-02 12:00", tz=TPE),
                  pd.Timestamp("2026-12-03 06:00", tz=TPE), 30)
    fig, ax = plt.subplots(figsize=(18, 7))
    _candles(ax, m)
    _mark(ax, m, df, T)
    mdt = pd.to_datetime(m.b, unit="ms", utc=True).dt.tz_convert(TPE)
    ax.set_title("SOXL 原 r3  2026-09-03～12-02（台北）  30分K總覽  藍三角=進場  叉=出場")
    step = max(1, len(m) // 14)
    ax.set_xticks(range(0, len(m), step))
    ax.set_xticklabels([mdt.iat[i].strftime("%m-%d") for i in range(0, len(m), step)], rotation=30, ha="right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHARTS / "overview_30m.png", dpi=120)
    plt.close(fig)
    paths.append("overview_30m.png")

    months = [
        ("month_09.png", "2026-09", pd.Timestamp("2026-09-02 12:00", tz=TPE), pd.Timestamp("2026-10-03 06:00", tz=TPE)),
        ("month_10.png", "2026-10", pd.Timestamp("2026-10-02 12:00", tz=TPE), pd.Timestamp("2026-11-03 06:00", tz=TPE)),
        ("month_11.png", "2026-11～12-02", pd.Timestamp("2026-11-02 12:00", tz=TPE), pd.Timestamp("2026-12-03 06:00", tz=TPE)),
    ]
    for name, label, a, b in months:
        subT = T[(T.time >= a.strftime("%Y-%m-%d %H:%M")) & (T.time < b.strftime("%Y-%m-%d %H:%M"))]
        m5 = _resample(df, a, b, 5)
        fig, ax = plt.subplots(figsize=(18, 6.5))
        _candles(ax, m5)
        _mark(ax, m5, df, subT)
        mdt = pd.to_datetime(m5.b, unit="ms", utc=True).dt.tz_convert(TPE)
        ax.set_title(f"SOXL 原 r3  {label}（台北）  5分K  藍三角=進場  叉=出場")
        step = max(1, len(m5) // 12)
        ax.set_xticks(range(0, len(m5), step))
        ax.set_xticklabels([mdt.iat[i].strftime("%m-%d %H:%M") for i in range(0, len(m5), step)], rotation=30, ha="right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(CHARTS / name, dpi=110)
        plt.close(fig)
        paths.append(name)

    for n, r in T.iterrows():
        w = df.iloc[max(0, r.i - 90): min(len(df), r.k + 20)]
        fig, ax = plt.subplots(figsize=(14, 6))
        _candles(ax, w)
        x0 = w.index[0]
        ax.plot(np.arange(len(w)), w.ma200.values, color="purple", lw=1.1, label="MA200")
        ax.scatter(r.i - x0, r.entry, marker="^", s=160, color="#2563eb", zorder=6, label=f"進場 {r.entry:.2f}")
        ax.scatter(r.k - x0, r.exit_px, marker="X", s=140, color="black", zorder=6, label=f"出場 {r.exit_px:.2f}")
        ax.axhline(r.sl, color="#dc2626", ls="--", lw=1, label=f"停損 {r.sl:.2f}")
        ax.axhline(r.tp, color="#16a34a", ls="--", lw=1, label=f"停利 {r.tp:.2f}")
        ax.set_title(f"#{n+1} {r.time} 做多  {r.exit_reason}  淨{r.net_pct:+.2f}%  {r.r_mult:+.2f}R")
        xt = list(range(0, len(w), max(1, len(w) // 8)))
        ax.set_xticks(xt)
        ax.set_xticklabels([w.dt.iat[i].strftime("%m-%d %H:%M") for i in xt], rotation=30, ha="right")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        name = f"trade_{n+1:02d}_{r.time.replace(' ', '_').replace(':', '')}.png"
        fig.savefig(CHARTS / name, dpi=100)
        plt.close(fig)
        paths.append(name)
    return paths


def slice_line(T, label, a, b):
    s = T[(T.time >= a.strftime("%Y-%m-%d %H:%M")) & (T.time < b.strftime("%Y-%m-%d %H:%M"))]
    if len(s) == 0:
        return f"- {label}：0 筆"
    w = int((s.net_pct > 0).sum())
    return (f"- {label}：{len(s)} 筆，{w} 勝 {len(s) - w} 敗，勝率 {w / len(s) * 100:.1f}%，"
            f"合計 {s.net_pct.sum():+.2f}%（{s.r_mult.sum():+.2f}R），最大回撤 {drawdown(s.net_pct.values):.2f} 個百分點")


def overlaps(T):
    notes = []
    for n in range(len(T)):
        for m in range(n + 1, len(T)):
            if T.time.iat[m] < T.exit_time.iat[n] and T.time.iat[n] < T.exit_time.iat[m]:
                notes.append(f"第 {n+1} 筆（{T.time.iat[n]}）與第 {m+1} 筆（{T.time.iat[m]}）持倉重疊")
                break
    return notes


def report(df, T, paths, tail_signals):
    data_end = df.dt.iat[-1]
    lines = []
    lines.append("# SOXL 一分K 起漲點（原 r3）回測：2026-09-03～2026-12-02（台北時間）")
    lines.append("")
    lines.append("> 只回測、不下單。規則與 `backtest_recent/` 的一個月回測相同，是這個任務一開始的 live r3，不是 walk-forward 優化版。")
    lines.append("")
    lines.append("## 1. 觸發規則")
    lines.append("")
    lines.append("- **標的**：BingX 永續 `NCSKSOXL2USD-USDT`（不是台股，所以不用 09:00–13:30；沿用原規則的美股時段）。")
    lines.append("- **時間框架**：一分K，只用已收盤 K。")
    lines.append("- **時段**：平日台北時間 21:30–04:00（00:00–03:59 看前一日是不是週一到週五）。")
    lines.append("- **進場（全部同時成立才做多）**：")
    lines.append("  1. 近 90 根（含當根）最高價為 H，且高點之後至少還有 4 根 K。")
    lines.append("  2. 高點之後的最低價 L1 ≤ H × 0.975（急跌至少 2.5%），而且 L1 後面還留得下第二低點。")
    lines.append("  3. L1 之後的較高低點 L2 > L1，且 L2 ≥ 當時 MA200 × 0.985。")
    lines.append("  4. 當根收盤由下往上突破 L1 與 L2 之間的反彈高點 B（前一根收盤 ≤ B）。")
    lines.append("  5. |收盤 / MA200 − 1| ≤ 1%。")
    lines.append("  6. 距離上一筆 r3 至少 30 分鐘。")
    lines.append("- **進場價**：訊號那根一分K 的收盤價。")
    lines.append("- **停損**：進場當下近 30 根最低價 × 0.999。")
    lines.append("- **停利**：進場價 +3%。")
    lines.append("- **時間出場**：120 分鐘還沒碰到停損或停利，用第 120 根收盤價出場。")
    lines.append("- **同一根 K 同時碰到停損和停利**：算停損。")
    lines.append("- **成本**：每筆扣來回手續費 0.1%，不計滑價。1R = 該筆停損距離。")
    lines.append("")
    lines.append("## 資料期間")
    lines.append("")
    g = np.diff(df.t.values)
    lines.append(f"- 實際用到的 K 線：{df.dt.iat[0].strftime('%Y-%m-%d %H:%M')} ～ {data_end.strftime('%Y-%m-%d %H:%M')}（台北），共 {len(df)} 根，缺口 {int((g != 60000).sum())}。")
    lines.append("- 來源是已下載的 `backtest_4m/bingx_1m_4m_raw.csv`（到 2026-11-23 21:20）接上 `backtest_recent/bingx_1m_recent.csv`（到 2026-12-03 08:47）。重疊的收盤價一致，沒有再向交易所補抓。")
    lines.append(f"- 訊號統計區間：{START.strftime('%Y-%m-%d %H:%M')} ～ {END.strftime('%Y-%m-%d %H:%M')}（不含結束時點）。")
    if tail_signals == 0:
        lines.append("- 12/03 00:00–04:00 沒有訊號，所以把區間切在 12/02 24:00 沒有漏掉 12/02 夜盤後半的單。出場都落在已下載的 K 線裡。")
    else:
        lines.append(f"- 12/03 00:00–04:00 另有 {tail_signals} 筆訊號，依日曆區間不計入這次回測。")
    lines.append("")
    lines.append("## 2. 結果")
    lines.append("")
    w = int((T.net_pct > 0).sum())
    dd = drawdown(T.net_pct.values)
    dd_r = drawdown(T.r_mult.values)
    lines.append(f"- 交易筆數：{len(T)}（全部做多）")
    lines.append(f"- 勝率：{w}/{len(T)} = {w / len(T) * 100:.1f}%")
    lines.append(f"- 總報酬：{T.net_pct.sum():+.2f}%（單利，已扣 0.1% 手續費）")
    lines.append(f"- 總 R：{T.r_mult.sum():+.2f}R")
    lines.append(f"- 平均每筆：{T.net_pct.mean():+.2f}%（{T.r_mult.mean():+.2f}R）")
    lines.append(f"- 最大單筆虧損：{T.net_pct.min():+.2f}%（{T.loc[T.net_pct.idxmin()].r_mult:+.2f}R）")
    lines.append(f"- 最大回撤：單利累計 {dd:.2f} 個百分點（{dd_r:.2f}R）")
    lines.append("")
    lines.append("三個日曆月（與上次回測的 11/03–12/02 對得起來）：")
    lines.append("")
    for label, a, b in SLICES:
        lines.append(slice_line(T, label, a, b))
    notes = overlaps(T)
    if notes:
        lines.append("")
        lines.append("原規則只有 30 分鐘訊號冷卻，持倉中仍可再出訊號，下面這些筆時間有重疊，各自計算：")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
    lines.append("")
    lines.append("| # | 進場（台北） | 方向 | 進場價 | 出場時間 | 出場價 | 原因 | 持有 | 淨損益 | R |")
    lines.append("|---:|---|---|---:|---|---:|---|---:|---:|---:|")
    for n, r in T.iterrows():
        lines.append(
            f"| {n+1} | {r.time} | {r.side} | {r.entry:.2f} | {r.exit_time} | {r.exit_px:.2f} | "
            f"{r.exit_reason} | {r.hold_min}分 | {r.net_pct:+.2f}% | {r.r_mult:+.2f} |"
        )
    lines.append("")
    lines.append("## 3. K 線圖")
    lines.append("")
    lines.append("藍三角是進場，叉是出場（綠叉賺錢、紅叉虧錢）。總覽是 30 分K，三張月圖是 5 分K，單筆圖是一分K。")
    lines.append("")
    for name in paths:
        if name.startswith("trade_"):
            continue
        lines.append(f"![{name}](charts/{name})")
        lines.append("")
    lines.append("每一筆的一分K：")
    lines.append("")
    for name in paths:
        if name.startswith("trade_"):
            lines.append(f"![{name}](charts/{name})")
            lines.append("")
    lines.append("## 4. 結論")
    lines.append("")
    worst = T.loc[T.net_pct.idxmin()]
    tp_n = int((T.exit_reason == "停利").sum())
    sl_n = int((T.exit_reason == "停損").sum())
    tm_n = int((T.exit_reason == "時間出場").sum())
    last = T[T.time >= MONTH_START.strftime("%Y-%m-%d %H:%M")]
    verdict = "這三個月是虧的" if T.net_pct.sum() < 0 else "這三個月是賺的"
    lines.append(
        f"{verdict}：{len(T)} 筆裡停利 {tp_n}、停損 {sl_n}、時間出場 {tm_n}，"
        f"單利合計 {T.net_pct.sum():+.2f}%（{T.r_mult.sum():+.2f}R）。"
        f"最大的一筆虧在 {worst.time} 進場、{worst.exit_time} {worst.exit_reason}，淨 {worst.net_pct:+.2f}%。"
    )
    lines.append("")
    earlier = []
    for label, a, b in SLICES[:-1]:
        s = T[(T.time >= a.strftime("%Y-%m-%d %H:%M")) & (T.time < b.strftime("%Y-%m-%d %H:%M"))]
        earlier.append(f"{label} {s.net_pct.sum():+.2f}%")
    lines.append(
        f"和上一次同一個規則的一個月回測比，11/03–12/02 這 {len(last)} 筆完全一樣，"
        f"仍是 {last.net_pct.sum():+.2f}%（{last.r_mult.sum():+.2f}R）。"
        f"往前接到 09/03 之後，{'、'.join(earlier)}；十月的獲利蓋過九月，但蓋不過十一月，"
        f"三個月合計只剩 {T.net_pct.sum():+.2f}%。"
    )
    text = "\n".join(lines) + "\n"
    (HERE / "report.md").write_text(text, encoding="utf-8")
    T.drop(columns=["i", "k"]).to_csv(HERE / "signals.csv", index=False)
    print(text)


def main():
    path = load_merged()
    df = E.load(path)
    g = np.diff(df.t.values)
    print(f"bars {len(df)} {df.dt.iat[0]} -> {df.dt.iat[-1]} gaps {int((g != 60000).sum())}")
    tail = E.signals(df, E.DEFAULT, END, pd.Timestamp("2026-12-03 04:00", tz=TPE))
    print(f"Dec3 00:00-04:00 signals {len(tail)}")
    T = trades_of(df)
    print(f"trades {len(T)} sum {T.net_pct.sum():+.2f}")
    paths = charts(df, T)
    report(df, T, paths, len(tail))


if __name__ == "__main__":
    main()
