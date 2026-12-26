"""原版 vs 優化版對照圖。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from .metrics import equity_curve
from .signals import add_indicators

FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
if Path(FONT_PATH).exists():
    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_price_signals(df: pd.DataFrame, events: pd.DataFrame, path: Path) -> None:
    o = add_indicators(df)
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    x = range(len(o))
    ax.plot(x, o["Close"], color="#24292f", lw=0.9, label="收盤")
    ax.plot(x, o["MA5"], color="#d4a017", lw=0.8, label="MA5")
    ax.plot(x, o["MA10"], color="#1f6feb", lw=0.8, label="MA10")
    ax.plot(x, o["MA20"], color="#db61a2", lw=0.8, label="MA20")
    ax.plot(x, o["MA60"], color="#8250df", lw=1.1, label="MA60")
    if events is not None and not events.empty:
        ts = pd.to_datetime(events["signal_time"])
        loc = o.index.get_indexer(ts)
        ok = loc >= 0
        ax.scatter(loc[ok], events["close"].to_numpy()[ok], s=28, c="#f0883e", zorder=5, label="原版訊號")
    ticks = []
    labels = []
    last = None
    for i, ts in enumerate(o.index):
        day = ts.strftime("%m-%d")
        if ts.hour == 9 and ts.minute == 0 and day != last:
            if last is None or len(ticks) == 0 or i - ticks[-1] >= 250:
                ticks.append(i)
                labels.append(ts.strftime("%m-%d"))
            last = day
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_title("智原 3035 5 分 K 與原版 MA60 站上訊號（橫軸為連續交易棒，略過隔夜空白）")
    ax.set_ylabel("價格")
    ax.set_xlabel("交易日")
    ax.legend(ncol=6, fontsize=8, loc="upper right")
    _save(fig, path)


def plot_equity(orig: pd.DataFrame, opt: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    if orig is not None and not orig.empty:
        eq = equity_curve(orig["net_return"])
        ax.plot(range(len(eq)), eq, color="#cf222e", lw=1.8, label="原版淨值")
        eqg = equity_curve(orig["gross_return"])
        ax.plot(range(len(eqg)), eqg, color="#cf222e", lw=1.0, ls="--", alpha=0.7, label="原版毛淨值")
    if opt is not None and not opt.empty:
        eq = equity_curve(opt["net_return"])
        ax.plot(range(len(eq)), eq, color="#1a7f37", lw=1.8, label="優化版淨值")
        eqg = equity_curve(opt["gross_return"])
        ax.plot(range(len(eqg)), eqg, color="#1a7f37", lw=1.0, ls="--", alpha=0.7, label="優化版毛淨值")
    ax.axhline(1.0, color="#8c959f", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("交易序號")
    ax.set_ylabel("權益（起始=1，逐筆複利）")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_drawdown(orig: pd.DataFrame, opt: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.6))

    def dd(series):
        eq = equity_curve(series)
        peak = np.maximum.accumulate(eq)
        return eq / peak - 1.0

    if orig is not None and not orig.empty:
        d = dd(orig["net_return"])
        ax.plot(range(len(d)), d * 100, color="#cf222e", label="原版淨報酬回撤")
    if opt is not None and not opt.empty:
        d = dd(opt["net_return"])
        ax.plot(range(len(d)), d * 100, color="#1a7f37", label="優化版淨報酬回撤")
    ax.set_title("淨報酬最大回撤路徑")
    ax.set_xlabel("交易序號")
    ax.set_ylabel("回撤 %")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_trade_bars(orig: pd.DataFrame, opt: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.4), sharex=False)
    for ax, df, title, color in [
        (axes[0], orig, "原版逐筆淨報酬", "#cf222e"),
        (axes[1], opt, "樣本內選出規則逐筆淨報酬", "#1a7f37"),
    ]:
        if df is None or df.empty:
            ax.set_title(title + "（無交易）")
            continue
        r = df["net_return"].to_numpy() * 100
        cols = ["#1a7f37" if x > 0 else "#cf222e" for x in r]
        ax.bar(range(len(r)), r, color=cols)
        ax.axhline(0, color="#8c959f", lw=0.8)
        ax.set_title(title)
        ax.set_ylabel("%")
    axes[1].set_xlabel("交易序號")
    _save(fig, path)


def plot_forward(events: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    cols = [("fwd_1", "1根"), ("fwd_3", "3根"), ("fwd_6", "6根"), ("fwd_12", "12根"), ("fwd_eod", "當日收"), ("fwd_nd_close", "次日收")]
    means = []
    labels = []
    for c, lab in cols:
        if c in events.columns:
            means.append(float(events[c].dropna().mean()) * 100)
            labels.append(lab)
    colors = ["#1a7f37" if m > 0 else "#cf222e" for m in means]
    ax.bar(labels, means, color=colors)
    ax.axhline(0, color="#8c959f", lw=0.8)
    ax.set_title("原版訊號後平均遠期報酬（未扣成本，以訊號收盤為基準）")
    ax.set_ylabel("%")
    _save(fig, path)


def plot_hour(events: pd.DataFrame, trades: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    if events is not None and not events.empty:
        vc = events.groupby("hour").size()
        axes[0].bar(vc.index.astype(str), vc.values, color="#8250df")
    axes[0].set_title("原版訊號時段分布")
    axes[0].set_xlabel("小時")
    axes[0].set_ylabel("次數")
    if trades is not None and not trades.empty:
        g = trades.groupby("hour")["net_return"].mean() * 100
        colors = ["#1a7f37" if v > 0 else "#cf222e" for v in g.values]
        axes[1].bar(g.index.astype(str), g.values, color=colors)
    axes[1].axhline(0, color="#8c959f", lw=0.8)
    axes[1].set_title("原版各時段平均淨報酬")
    axes[1].set_xlabel("小時")
    axes[1].set_ylabel("%")
    _save(fig, path)


def plot_mae_mfe(events: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    if events is not None and not events.empty:
        ax.scatter(events["mae_12"] * 100, events["mfe_12"] * 100, c="#0969da", s=36)
        for _, r in events.iterrows():
            ax.annotate(str(r["signal_time"])[5:16], (r["mae_12"] * 100, r["mfe_12"] * 100), fontsize=6, alpha=0.8)
    ax.axhline(0, color="#8c959f", lw=0.8)
    ax.axvline(0, color="#8c959f", lw=0.8)
    ax.set_xlabel("其後 12 根 MAE %")
    ax.set_ylabel("其後 12 根 MFE %")
    ax.set_title("原版訊號後 12 根最大有利／不利偏移")
    _save(fig, path)


def plot_candidates(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    t = table.sort_values("train_net_avg")
    colors = ["#1a7f37" if (v is not None and v > 0) else "#cf222e" for v in t["train_net_avg"]]
    ax.barh(t["name"], t["train_net_avg"] * 100, color=colors)
    ax.axvline(0, color="#8c959f", lw=0.8)
    ax.set_title("預先登記候選：樣本內平均每筆淨報酬")
    ax.set_xlabel("%")
    _save(fig, path)


def plot_train_test(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    t = table.sort_values("name")
    y = np.arange(len(t))
    ax.barh(y - 0.18, t["train_net_avg"] * 100, height=0.36, color="#0969da", label="樣本內")
    ax.barh(y + 0.18, t["test_net_avg"] * 100, height=0.36, color="#bf8700", label="樣本外")
    ax.set_yticks(y)
    ax.set_yticklabels(t["name"], fontsize=8)
    ax.axvline(0, color="#8c959f", lw=0.8)
    ax.set_title("各候選樣本內／樣本外平均每筆淨報酬")
    ax.set_xlabel("%")
    ax.legend()
    _save(fig, path)


def plot_peers(peer_df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    t = peer_df.sort_values("orig_net_avg")
    y = np.arange(len(t))
    ax.barh(y - 0.18, t["orig_net_avg"] * 100, height=0.36, color="#cf222e", label="原版")
    ax.barh(y + 0.18, t["opt_net_avg"] * 100, height=0.36, color="#1a7f37", label="凍結優化規則")
    ax.set_yticks(y)
    ax.set_yticklabels(t["name"])
    ax.axvline(0, color="#8c959f", lw=0.8)
    ax.set_title("泛化樣本：平均每筆淨報酬（規則未重估）")
    ax.set_xlabel("%")
    ax.legend()
    _save(fig, path)


def plot_walkforward(wf: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    if wf is not None and not wf.empty:
        x = np.arange(len(wf))
        ax.bar(x - 0.18, wf["orig_test_net_sum"] * 100, width=0.36, color="#cf222e", label="原版樣本外合計淨報酬")
        ax.bar(x + 0.18, wf["pick_test_net_sum"] * 100, width=0.36, color="#1a7f37", label="窗內重選規則樣本外合計淨報酬")
        ax.set_xticks(x)
        ax.set_xticklabels(wf["test_label"], rotation=20, ha="right", fontsize=8)
    ax.axhline(0, color="#8c959f", lw=0.8)
    ax.set_title("Walk-Forward 各測試窗合計淨報酬")
    ax.set_ylabel("%")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_cost_waterfall(trades: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    if trades is None or trades.empty:
        ax.set_title("成本拆解（無交易）")
        _save(fig, path)
        return
    gross = float(trades["gross_return"].mean()) * 100
    fee = float(trades["fee_pct"].mean()) * 100
    tax = float(trades["tax_pct"].mean()) * 100
    slip = float(trades["slip_pct"].mean()) * 100
    net = float(trades["net_return"].mean()) * 100
    labels = ["毛報酬", "手續費", "證交稅", "滑價", "淨報酬"]
    vals = [gross, -fee, -tax, -slip, net]
    colors = ["#0969da", "#cf222e", "#cf222e", "#cf222e", "#1a7f37" if net > 0 else "#cf222e"]
    ax.bar(labels, vals, color=colors)
    ax.axhline(0, color="#8c959f", lw=0.8)
    ax.set_title("原版平均每筆：毛報酬到淨報酬")
    ax.set_ylabel("%")
    _save(fig, path)
