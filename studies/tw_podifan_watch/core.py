# -*- coding: utf-8 -*-
"""台股破底翻（紅線形態）偵測 + 作圖。純函式，不碰網路、不碰金鑰。

偵測邏輯逐行移植自使用者提供的 Google Drive 壓縮檔：
  - 台股破底翻_日線.zip     → redline.py / reclaim.py   （日線）
  - 台股破底翻_60分K.zip    → hourly_redline.py（把同一個 redline.scan 套在 60 分 K 上）/ redline.py / reclaim.py
原版是「全市場 × 全日期」的 pivot 表，這裡改成「單一檔股票的 Series」，
運算完全相同（rolling / shift 都是逐欄獨立），replay_check.py 用壓縮檔內的資料驗證兩者逐筆一致。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOLD = 10  # 回測用：隔一根開盤買、持有 10 根後開盤賣（僅供參考，不是出場訊號）


def scan_one(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series) -> list[dict]:
    """對單一檔股票做 redline.scan。四個 Series 同一個 index（等距 K 棒格，缺 K 棒為 NaN）。
    回傳每筆訊號：stage('站回月線'/'右底突破') 與各關鍵 K 棒的位置（整數 index）。"""
    n = len(c)
    ma = c.rolling(20).mean()
    prior = l.shift().rolling(60).min()
    low = l.lt(prior)
    level = prior.where(low).ffill(limit=19)
    cross = (c.shift() <= ma.shift()) & (c > ma)
    sig = cross & (c > level) & (c > c.shift(5)) & (c <= ma * 1.05)
    gaps_s = (o / c.ffill().shift() - 1).abs() > .15
    sig = sig & ~gaps_s.astype(float).rolling(60, min_periods=1).max().astype(bool)
    o_, h_, l_, c_, ma_, low_, gaps = [np.asarray(x) for x in (o, h, l, c, ma, low, gaps_s)]
    rows: list[dict] = []
    next_ok = 0
    for i in np.flatnonzero(sig.to_numpy()):
        if i < next_ok:
            continue
        b = max(k for k in range(i - 19, i + 1) if low_[k])
        if not 3 <= i - b <= 15 or np.isnan(c_[b - 35:i + 1]).any():
            continue
        # 左底為中底前 4~15 根內最近的局部低點，須有獨立反彈
        left = None
        for a in range(b - 4, b - 16, -1):
            if l_[a] > min(l_[a - 2:a + 3]):
                continue
            if max(h_[a + 1:b]) < 1.05 * l_[a]:
                continue
            if l_[b] > .97 * l_[a] or l_[b] > .8 * max(h_[a - 20:a]):
                continue
            left = a
            break
        if left is None or c_[i] <= l_[left] or c_[i] < 1.10 * l_[b]:
            continue
        if (c_[b:i] > ma_[b:i]).any():
            continue
        next_ok = i + 30
        rows.append(dict(stage='站回月線', t=i, left=left, b=b, i=i, p=None, r=None))
        # 逐根用截至當下的資訊，前高採收盤價。右底必須在前高之後、突破之前。
        for t in range(i + 2, min(i + 16, n)):
            if gaps[i + 1:t + 1].any() or np.isnan(c_[i:t + 1]).any() or min(l_[i + 1:t + 1]) <= l_[left]:
                break
            p = i + int(np.argmax(c_[i:t]))
            if p == t - 1 or c_[t] <= max(c_[p], ma_[t]):
                continue
            r = p + 1 + int(np.argmin(l_[p + 1:t]))
            if l_[r] <= .97 * c_[p] and abs(l_[r] / ma_[r] - 1) <= .03 and (c_[p + 1:t] >= ma_[p + 1:t]).all():
                rows.append(dict(stage='右底突破', t=t, left=left, b=b, i=i, p=p, r=r))
                break
    return rows


# ---------------------------------------------------------------- 作圖
_FONT_CANDIDATES = ['Microsoft JhengHei', 'Microsoft JhengHei UI', 'Noto Sans CJK TC', 'Noto Sans TC',
                    'PingFang TC', 'Heiti TC', 'Noto Sans CJK JP', 'SimHei']


def _setup_font():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager as fm
    names = {f.name for f in fm.fontManager.ttflist}
    for nm in _FONT_CANDIDATES:
        if nm in names:
            matplotlib.rcParams['font.sans-serif'] = [nm, 'DejaVu Sans']
            matplotlib.rcParams['font.family'] = 'sans-serif'
            break
    matplotlib.rcParams['axes.unicode_minus'] = False


def draw_chart(df: pd.DataFrame, row: dict, *, code: str, name: str, mode: str, path: str,
               stamp_fmt_last: str, extra: str = '') -> str:
    """df：index=K 棒格（字串或時間）、欄位 o h l c v；row 是 scan_one 的一筆；mode='日線' 或 '60分K'。"""
    _setup_font()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    t = row['t']
    start = max(0, row['left'] - 25)
    x = df.iloc[start:t + 1]
    ma = df['c'].rolling(20).mean().iloc[start:t + 1]
    idx = list(range(len(x)))
    off = start
    bg, ink, dim, gold = '#101a26', '#eff4fa', '#a5b8ce', '#ffca64'
    up, dn = '#ff646e', '#27cf9b'  # 台股：紅漲綠跌
    fig = plt.figure(figsize=(13.2, 7.6), dpi=200, facecolor=bg)
    ax = fig.add_axes([0.05, 0.27, 0.90, 0.60], facecolor=bg)
    axv = fig.add_axes([0.05, 0.17, 0.90, 0.10], facecolor=bg, sharex=ax)
    for k, (o, h, l, c, v) in enumerate(zip(x['o'], x['h'], x['l'], x['c'], x['v'])):
        if np.isnan(c):
            continue
        col = up if c > o else dn if c < o else '#bbc6d5'
        ax.plot([k, k], [l, h], color=col, lw=1.2, zorder=3)
        ax.add_patch(Rectangle((k - .32, min(o, c)), .64, max(abs(c - o), 1e-9), color=col, zorder=4))
        axv.bar(k, 0 if np.isnan(v) else v, color=col, width=.64)
    ax.plot(idx, ma.values, color=gold, lw=2.2, label='20MA', zorder=5)
    lows, highs = x['l'].min(), x['h'].max()
    pad = (highs - lows) * .08
    ax.set_ylim(lows - pad * 2.2, highs + pad * 1.6)

    def pos(j):
        return j - off

    def mark(j, text, color, price, below=True):
        k = pos(j)
        ax.annotate(text, (k, price), xytext=(0, -26 if below else 20), textcoords='offset points', ha='center',
                    color=color, fontsize=11, fontweight='bold',
                    arrowprops=dict(arrowstyle='-', color=color, lw=1.0), zorder=8)
        ax.scatter([k], [price], color=color, s=34, zorder=7)

    lo = df['l'].to_numpy()
    cl = df['c'].to_numpy()
    mark(row['left'], '左腳', '#ffffff', lo[row['left']])
    mark(row['b'], '破底', '#ff9bd0', lo[row['b']])
    ax.axhline(lo[row['left']], color='#ffffff', lw=1, ls=':', alpha=.7, zorder=2)
    ax.text(len(x) - 1, lo[row['left']], ' 左腳低點（跌破=形態失效）', color='#ffffff', fontsize=9, va='bottom', ha='right', alpha=.85)
    ax.axvline(pos(row['i']), color='#7dcaff', lw=1, ls='--', alpha=.7, zorder=2)
    ax.text(pos(row['i']), highs + pad * .9, '站回20MA', color='#7dcaff', fontsize=10, ha='center', fontweight='bold')
    if row['p'] is not None:
        mark(row['p'], '前高(收)', '#cfafff', cl[row['p']], below=False)
        mark(row['r'], '右腳', '#7dcaff', lo[row['r']])
    ax.axvline(pos(t), color=gold, lw=1.8, ls='--', zorder=2)
    ax.text(pos(t), highs + pad * 1.25, '訊號', color=gold, fontsize=12, ha='center', fontweight='bold')
    tmode = '右腳突破' if row['stage'] == '右底突破' else '站回 20MA（預備）'
    fig.text(0.05, 0.945, f'{code}  {name}', color=ink, fontsize=22, fontweight='bold', va='center')
    fig.text(0.95, 0.945, f'{mode}  /  {tmode}  /  {stamp_fmt_last}（台北時間 UTC+8）', color=gold, fontsize=15,
             fontweight='bold', va='center', ha='right')
    fig.text(0.05, 0.905, '紅漲綠跌  ·  金線 = 20MA  ·  僅訊號，不下單', color=dim, fontsize=11, va='center')
    # x 軸標籤
    labels = []
    keys = [str(s) for s in x.index]
    for k, s in enumerate(keys):
        if mode == '日線':
            labels.append(s[5:10] if k % 6 == 0 else '')
        else:
            labels.append(s[5:10] + '\n' + s[11:16] if s.endswith('09:00') else '')
    ax.set_xticks(idx)
    plt.setp(ax.get_xticklabels(), visible=False)
    axv.set_xticks(idx)
    axv.set_xticklabels(labels, color=dim, fontsize=8)
    axv.tick_params(axis='x', length=0)
    for a in (ax, axv):
        a.tick_params(colors=dim)
        for s in a.spines.values():
            s.set_color('#304055')
        a.grid(color='#304055', lw=.5, alpha=.5)
    ax.yaxis.tick_right()
    axv.yaxis.tick_right()
    axv.tick_params(axis='y', labelsize=7)
    from matplotlib.ticker import FuncFormatter
    axv.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v/1e4:g}萬'))
    axv.yaxis.get_offset_text().set_visible(False)
    ax.set_xlim(-1, len(x))
    ma_t = ma.iloc[-1]
    foot = (f'訊號收盤 {cl[t]:g}  /  20MA {ma_t:.2f}    左腳低 {lo[row["left"]]:g}    破底低 {lo[row["b"]]:g}'
            + (f'    前高(收) {cl[row["p"]]:g}    右腳低 {lo[row["r"]]:g}' if row['p'] is not None else ''))
    fig.text(0.05, 0.095, foot, color=ink, fontsize=12.5, fontweight='bold')
    fig.text(0.05, 0.055, extra or f'回測參考：訊號後下一根開盤買、持有 {HOLD} 根後開盤賣（僅供參考，非出場訊號）', color=dim, fontsize=10.5)
    fig.text(0.95, 0.055, '僅訊號，不下單', color=gold, fontsize=12, ha='right', fontweight='bold')
    fig.savefig(path, dpi=200, facecolor=bg)
    plt.close(fig)
    return path
