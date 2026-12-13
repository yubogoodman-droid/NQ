"""Backtest the original SOXL 1m r3 rule for 2026-11-03 .. 2026-12-02 (Asia/Taipei).

Original live entry (rules.py eval_1m r3) plus the original research exit:
entry = signal close, SL = 30-bar low * 0.999, TP = +3%, time exit 120m,
same-bar stop-before-target, round-trip fee 0.1%, no slippage.

Research only. Never places orders and never calls a trading API.
Reads BingX public klines (quote only) and writes a report plus charts.
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optimize"))
import r3_engine as E  # noqa: E402

SEED = HERE.parent / "backtest_4m" / "bingx_1m_4m_raw.csv"
OUT_CSV = HERE / "bingx_1m_recent.csv"
CHARTS = HERE / "charts"
URL = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
TPE = "Asia/Taipei"
# Inclusive calendar dates 2026-11-03 .. 2026-12-02, Taipei time.
START = pd.Timestamp("2026-11-03 00:00", tz=TPE)
END = pd.Timestamp("2026-12-03 00:00", tz=TPE)
WARM = pd.Timestamp("2026-10-20 00:00", tz=TPE)


def fetch():
    """Seed from the November cache, then pull closed 1m bars forward."""
    seed = pd.read_csv(SEED)
    warm_ms = int(WARM.timestamp() * 1000)
    seed = seed[seed.time >= warm_ms]
    rows = {int(r.time): dict(open=float(r.open), close=float(r.close), high=float(r.high),
                              low=float(r.low), volume=float(r.volume), time=int(r.time))
            for _, r in seed.iterrows()}
    last_have = max(rows)
    now_ms = int(time.time() * 1000)
    end_target = (now_ms // 60000 - 1) * 60000
    print(f"Seeded {len(rows)} bars through "
          f"{pd.to_datetime(last_have, unit='ms', utc=True).tz_convert(TPE)}; "
          f"target {pd.to_datetime(end_target, unit='ms', utc=True).tz_convert(TPE)}")
    sess = requests.Session()
    cur_end = end_target
    for step in range(40):
        if cur_end <= last_have:
            break
        start_ms = max(last_have, cur_end - 1439 * 60000)
        data = None
        resp = {}
        for retry in range(6):
            resp = sess.get(URL, params=dict(symbol="NCSKSOXL2USD-USDT", interval="1m", limit=1440,
                                              startTime=start_ms, endTime=cur_end), timeout=20).json()
            if resp.get("code") == 0 and resp.get("data"):
                data = resp["data"]
                break
            time.sleep(1.5 * (retry + 1))
        if not data:
            print("Stopped early", step, resp)
            break
        for k in data:
            t = int(k["time"])
            if t <= end_target and t not in rows:
                rows[t] = dict(open=float(k["open"]), close=float(k["close"]), high=float(k["high"]),
                               low=float(k["low"]), volume=float(k["volume"]), time=t)
        mn = min(int(k["time"]) for k in data)
        if mn >= cur_end:
            break
        cur_end = mn - 1
        time.sleep(0.3)
    raw = pd.DataFrame(list(rows.values())).sort_values("time").reset_index(drop=True)
    raw = raw[raw.time + 60000 <= now_ms].reset_index(drop=True)
    raw = raw[["open", "close", "high", "low", "volume", "time"]]
    raw.to_csv(OUT_CSV, index=False)
    g = np.diff(raw.time.values)
    print(f"Saved {len(raw)} bars "
          f"{pd.to_datetime(raw.time.iat[0], unit='ms', utc=True).tz_convert(TPE)} -> "
          f"{pd.to_datetime(raw.time.iat[-1], unit='ms', utc=True).tz_convert(TPE)} "
          f"gaps={int((g != 60000).sum())}")
    return raw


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


def charts(df, T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    CHARTS.mkdir(exist_ok=True)
    for fp in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
               "/usr/share/fonts/truetype/wqy/wqy-microhei.ttf"):
        if Path(fp).exists():
            fm.fontManager.addfont(fp)
            plt.rcParams["font.family"] = fm.FontProperties(fname=fp).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False

    def candles(ax, w):
        x = np.arange(len(w))
        for xi, o, h, l, c in zip(x, w.open, w.high, w.low, w.close):
            col = "#16a34a" if c >= o else "#dc2626"
            ax.vlines(xi, l, h, color=col, lw=0.7)
            ax.vlines(xi, min(o, c), max(o, c), color=col, lw=2.4)
        return x

    # 5-minute overview across the evaluated month (plus a little warmup/aftermath).
    view0 = pd.Timestamp("2026-11-02 12:00", tz=TPE)
    view1 = pd.Timestamp("2026-12-03 06:00", tz=TPE)
    sub = df[(df.dt >= view0) & (df.dt < view1)].copy()
    sub["b"] = sub.t // 300000 * 300000
    g = sub.groupby("b")
    m5 = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                       "close": g.close.last()}).reset_index()
    fig, ax = plt.subplots(figsize=(18, 7))
    candles(ax, m5)
    m5dt = pd.to_datetime(m5.b, unit="ms", utc=True).dt.tz_convert(TPE)
    for n, r in T.iterrows():
        ei = int(np.searchsorted(m5.b.values, df.t.iat[r.i]))
        xi = int(np.searchsorted(m5.b.values, df.t.iat[r.k]))
        ei = min(ei, len(m5) - 1)
        xi = min(xi, len(m5) - 1)
        col = "#16a34a" if r.net_pct > 0 else "#dc2626"
        ax.scatter(ei, r.entry, marker="^", s=80, color="#2563eb", zorder=5)
        ax.scatter(xi, r.exit_px, marker="X", s=70, color=col, zorder=5)
    ax.set_title("SOXL 一分K 起漲點 r3  2026-11-03～12-02（台北）  5分K總覽  藍三角=進場  叉=出場")
    step = max(1, len(m5) // 12)
    ax.set_xticks(range(0, len(m5), step))
    ax.set_xticklabels([m5dt.iat[i].strftime("%m-%d %H:%M") for i in range(0, len(m5), step)], rotation=30, ha="right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHARTS / "overview_5m.png", dpi=120)
    plt.close(fig)

    paths = []
    for n, r in T.iterrows():
        w = df.iloc[max(0, r.i - 90): min(len(df), r.k + 20)]
        fig, ax = plt.subplots(figsize=(14, 6))
        candles(ax, w)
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
        fig.savefig(CHARTS / name, dpi=110)
        plt.close(fig)
        paths.append(name)
    return paths


def report(df, T, paths):
    data_end = df.dt.iat[-1]
    covered = data_end >= END + pd.Timedelta(hours=2)
    lines = []
    lines.append("# SOXL 一分K 起漲點（原 r3）回測：2026-11-03～2026-12-02（台北時間）")
    lines.append("")
    lines.append("> 只回測、不下單。規則是這個任務一開始的 live r3，不是後來 walk-forward 挑出的優化版。")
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
    lines.append(f"- 實際用到的 K 線：{df.dt.iat[0].strftime('%Y-%m-%d %H:%M')} ～ {data_end.strftime('%Y-%m-%d %H:%M')}（台北），共 {len(df)} 根。")
    lines.append(f"- 訊號統計區間：{START.strftime('%Y-%m-%d %H:%M')} ～ {END.strftime('%Y-%m-%d %H:%M')}（不含結束時點），也就是 11/03 00:00 到 12/02 24:00。")
    if covered:
        lines.append("- 這段的出場都落在已下載的 K 線裡。12/02 夜盤若延續到 12/03 00:00 之後才收的 K，不計入這個區間。")
    else:
        lines.append(f"- 資料在 {data_end.strftime('%Y-%m-%d %H:%M')} 截止，晚於這個時點的出場用最後一根收盤價結算，並在清單標成未完成。")
    lines.append("")
    lines.append("## 2. 結果")
    lines.append("")
    if len(T) == 0:
        lines.append("這個區間沒有訊號。")
    else:
        w = int((T.net_pct > 0).sum())
        dd = drawdown(T.net_pct.values)
        dd_r = drawdown(T.r_mult.values)
        lines.append(f"- 交易筆數：{len(T)}（全部做多）")
        lines.append(f"- 勝率：{w}/{len(T)} = {w / len(T) * 100:.1f}%")
        lines.append(f"- 總報酬：{T.net_pct.sum():+.2f}%（單利，已扣 0.1% 手續費）")
        lines.append(f"- 總 R：{T.r_mult.sum():+.2f}R")
        lines.append(f"- 平均每筆：{T.net_pct.mean():+.2f}%（{T.r_mult.mean():+.2f}R）")
        lines.append(f"- 最大單筆虧損：{T.net_pct.min():+.2f}%（{T.r_mult.min():+.2f}R）")
        lines.append(f"- 最大回撤：單利累計 {dd:.2f} 個百分點（{dd_r:.2f}R）")
        lines.append("")
        lines.append("| # | 進場（台北） | 方向 | 進場價 | 出場時間 | 出場價 | 原因 | 持有 | 淨損益 | R |")
        lines.append("|---:|---|---|---:|---|---:|---|---:|---:|---:|")
        for n, r in T.iterrows():
            lines.append(f"| {n+1} | {r.time} | {r.side} | {r.entry:.2f} | {r.exit_time} | {r.exit_px:.2f} | {r.exit_reason} | {r.hold_min}分 | {r.net_pct:+.2f}% | {r.r_mult:+.2f} |")
    lines.append("")
    lines.append("## 3. K 線圖")
    lines.append("")
    lines.append("藍三角是進場，叉是出場。總覽是 5 分K，單筆圖是一分K。")
    lines.append("")
    lines.append("![五分K總覽](charts/overview_5m.png)")
    lines.append("")
    for name in paths:
        lines.append(f"![{name}](charts/{name})")
        lines.append("")
    lines.append("## 4. 結論")
    lines.append("")
    if len(T) == 0:
        lines.append("這個月沒有觸發，無法評估賺賠。")
    else:
        worst = T.loc[T.net_pct.idxmin()]
        tp_n = int((T.exit_reason == "停利").sum())
        sl_n = int((T.exit_reason == "停損").sum())
        tm_n = int((T.exit_reason == "時間出場").sum())
        verdict = "這個月是虧的" if T.net_pct.sum() < 0 else "這個月是賺的"
        lines.append(
            f"{verdict}：{len(T)} 筆裡停利 {tp_n}、停損 {sl_n}、時間出場 {tm_n}，"
            f"單利合計 {T.net_pct.sum():+.2f}%（{T.r_mult.sum():+.2f}R）。"
            f"最大的一筆虧在 {worst.time} 進場、{worst.exit_time} {worst.exit_reason}，淨 {worst.net_pct:+.2f}%。"
        )
    text = "\n".join(lines) + "\n"
    (HERE / "report.md").write_text(text, encoding="utf-8")
    T.drop(columns=["i", "k"]).to_csv(HERE / "signals.csv", index=False)
    print(text)


def main():
    if not OUT_CSV.exists() or pd.to_datetime(pd.read_csv(OUT_CSV, usecols=["time"]).time.iloc[-1], unit="ms", utc=True).tz_convert(TPE) < END:
        fetch()
    df = E.load(OUT_CSV)
    g = np.diff(df.t.values)
    print(f"bars {len(df)} {df.dt.iat[0]} -> {df.dt.iat[-1]} gaps {int((g != 60000).sum())}")
    T = trades_of(df)
    paths = charts(df, T) if len(T) else []
    if len(T) == 0:
        CHARTS.mkdir(exist_ok=True)
    report(df, T, paths)


if __name__ == "__main__":
    main()
