#!/usr/bin/env python3
"""由 results.json / followup.json 產生繁體中文報告。數字全部來自回測輸出。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "docs" / "tw-1h-reclaim-backtest"


def pct(x, digits=2):
    if x is None:
        return "—"
    return f"{x * 100:+.{digits}f}%"


def pct_plain(x, digits=2):
    if x is None:
        return "—"
    return f"{x * 100:.{digits}f}%"


def num(x, digits=2):
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def row_stats(title, s):
    return (
        f"| {title} | {s['count']} | {s['win_rate']:.1f}% | {s.get('payoff', 0):.2f} | "
        f"{num(s.get('pf'), 2)} | {pct(s['avg'])} | {pct(s['median'])} | {pct(s['total'], 1)} | "
        f"{pct_plain(s.get('mdd_sum', s.get('mdd')), 1)} | {pct(s['worst'])} |"
    )


def main() -> int:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    follow = json.loads((OUT / "followup.json").read_text(encoding="utf-8"))
    orig = results["original"]
    uni = results["primary_universe"]
    data = results["data"]
    costs = results["costs"]

    trades = pd.read_csv(OUT / "trades_original.csv")
    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True).dt.tz_convert("Asia/Taipei")
    trades["month"] = trades["entry_time"].dt.strftime("%Y-%m")
    monthly = trades.groupby("month").agg(
        n=("net_pct", "size"),
        gross=("gross_pct", "sum"),
        net=("net_pct", "sum"),
        avg=("net_pct", "mean"),
    )

    cand_lines = []
    for c in results["candidates"]:
        tn, te = c["train"]["net"], c["test"]["net"]
        cand_lines.append(
            f"| {c['label']} | {tn['count']} | {pct(tn['avg'])} | {num(tn['pf'])} | "
            f"{te['count']} | {pct(te['avg'])} | {num(te['pf'])} |"
        )

    wf_lines = []
    for w in results["walk_forward"]:
        wf_lines.append(
            f"| {w['train'][0]}～{w['train'][1]} | {w['test'][0]}～{w['test'][1]} | "
            f"{w['chosen_label']} | {'通過' if w['passed_train_gate'] else '未通過'} | "
            f"{pct(w['train_net']['avg'])} | {w['test_net']['count']} | {pct(w['test_net']['avg'])} | "
            f"{num(w['test_net']['pf'])} | {pct(w['original_test_net']['avg'])} |"
        )

    diag = results["diagnosis_train"]

    def diag_table(rows):
        lines = ["| 分組 | 筆數 | 勝率 | 淨平均 | 淨合計 | PF |", "|---|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(
                f"| {r['bucket']} | {r['count']} | {r['win_rate']:.1f}% | {pct(r['avg'])} | "
                f"{pct(r['total'], 1)} | {num(r['pf'])} |"
            )
        return "\n".join(lines)

    month_lines = ["| 月份 | 筆數 | 毛合計 | 淨合計 | 淨平均 |", "|---|---:|---:|---:|---:|"]
    for idx, r in monthly.iterrows():
        month_lines.append(
            f"| {idx} | {int(r['n'])} | {pct(r['gross'], 1)} | {pct(r['net'], 1)} | {pct(r['avg'])} |"
        )

    fu = follow["variants"]

    def fu_line(name, label):
        v = fu[name]
        return (
            f"| {label} | {v['train_net']['count']} | {pct(v['train_net']['avg'])} | {num(v['train_net']['pf'])} | "
            f"{v['test_net']['count']} | {pct(v['test_net']['avg'])} | {num(v['test_net']['pf'])} | "
            f"{pct(v['exclude_top5_days']['avg'])} | "
            f"{v['walk_forward_test'][-1]['net']['count']} / {pct(v['walk_forward_test'][-1]['net']['avg'])} |"
        )

    wf_fu = []
    for i, win in enumerate(fu["original"]["walk_forward_test"]):
        a, b = win["window"]
        wf_fu.append(
            f"| {a}～{b} | {pct(fu['original']['walk_forward_test'][i]['net']['avg'])} | "
            f"{pct(fu['idx_ma20']['walk_forward_test'][i]['net']['avg'])} | "
            f"{pct(fu['bounce5']['walk_forward_test'][i]['net']['avg'])} | "
            f"{pct(fu['idx_bounce5']['walk_forward_test'][i]['net']['avg'])} | "
            f"{pct(fu['idx_depth_q75']['walk_forward_test'][i]['net']['avg'])} |"
        )

    conc = orig["full"]["concentration_net"]
    roll = results["robustness"]["rolling_universe"]["full"]["net"]
    onepos = results["robustness"]["one_position"]["full"]["net"]
    selected = results["selected"]

    report = f"""# 台股 1 小時 K 破底反彈（tw-1h-reclaim）歷史回測與優化研究

本研究只做歷史訊號統計，**不含自動下單、不含即時推播**。  
原版規則對齊任務附件的寬鬆版 `tw_1h_reclaim.py` / `watch_tw_1h_reclaim.py`，不是 repo 後來改過的「元晶型」。

## 結論先講

1. **原版建議淘汰，不建議開。** 2024-01-02～2026-12-18、事前成交額前 100 股票池共 **{orig['full']['net']['count']}** 筆。毛報酬平均每筆 {pct(orig['full']['gross']['avg'])}、PF {num(orig['full']['gross']['pf'])}，看起來有一點反彈優勢；但法定手續費加證交稅後平均已接近 0，再加滑價後期望值轉負：淨平均 **{pct(orig['full']['net']['avg'])}**、淨 PF **{num(orig['full']['net']['pf'])}**、勝率 **{orig['full']['net']['win_rate']:.1f}%**。樣本內、樣本外都是負的。
2. **主要虧損不是單一型態參數，而是「毛優勢太薄、成本太厚」，再加上大盤下跌段與弱彈訊號。** 加權收盤跌破 1h MA20 時，樣本內淨平均 {pct(diag['idx_regime'][1]['avg'])}；彈幅最低四分位淨平均 {pct(diag['bounce_q'][0]['avg'])}。停損筆平均約 {pct(diag['reason'][0]['avg'])}，把時間出場與 2R 停利吃掉。
3. **事先登記的優化裡，只有「加權收盤 > MA20」在樣本內外淨平均轉正，但沒通過事先門檻（Train PF 要 > 1.05），Walk-Forward 也不穩。** 拿掉最賺的 5 個交易日後，這條濾網全樣本淨平均轉負。
4. **樣本內診斷後再加「彈幅 ≥ 5%」**，樣本內外平均較好看，但 2026-07～12 這一段轉弱，獲利仍集中在少數反彈日。這只能當研究觀察，**還不到可以開的程度**。
5. **最終建議：原版淘汰。優化版先不要開。** 若要繼續研究，只做紙上追蹤，並把同時觸發檔數、滑價與 2026 下半年失效一起盯。

## 1. 資料、股票池、樣本

| 項目 | 內容 |
|---|---|
| 1h K 來源 | Yahoo Finance chart API，`interval=60m`，`includePrePost=false` |
| 大盤 | `^TWII` 同一套 1h |
| 股票池來源 | 證交所 MI_INDEX + 櫃買日行情，依成交額排序 |
| K 線期間 | {data['index_start']} ～ {data['index_end']}（暖機用 2023-12-15 起） |
| 交易統計期間 | 進場日 2024-01-02 ～ 2026-12-18 |
| 主股票池 | **{uni['date']}** 成交額前 200 且股價 &lt; 1000 後取前 **{uni['n']}** 檔；第 100 名 {uni['last']['code']} {uni['last']['name']}，成交額約 {uni['last']['amount']/1e8:.1f} 億 |
| 實際有 K 線 | 主池 100 檔中 99 檔；`6472.TWO` Yahoo 無資料 |
| 下載成功 | {data['symbols_ok']} / {data['symbols_requested']} 檔（季底快照聯集，供月滾股票池穩健性） |
| 原版樣本數 | 全樣本 {orig['full']['net']['count']} 筆、{conc['n_symbols']} 檔、{conc['n_days']} 個進場日 |
| 樣本內 Train | 2024-01-02～2025-06-30，{orig['train']['net']['count']} 筆 |
| 樣本外 Test | 2025-07-01～2026-12-18，{orig['test']['net']['count']} 筆 |

處理原則：

- 只留台北時間 09:00–13:30。Yahoo 在 2026-12-18 多一根 13:30、成交量 0 的收盤快照，已剔除。
- `includePrePost=false`，試搓／盤前不進資料。
- 訊號只用**已收盤** 1h K 的開高低收，進場價是訊號根收盤，沒有用到後面的 K。
- 主樣本股票池固定在回測開始前的 2023-12-14，避免用 2026 年底熱門股回看過去。
- 進場價 ≥ 1000 的訊號依原版剔除。

Yahoo 缺資料的代號：{", ".join(e["symbol"] for e in data["download_errors"])}。這些不編造 K 線。

## 2. 原版規則（忠實還原）

寬鬆版，與附件一致：

1. 1h 收盤由 MA20 上方跌到下方，開始一波。
2. 收盤待在 MA20 之下 4～36 根；中間允許 1～2 根假站上。
3. 之後要有一根收盤重新站上 MA20。
4. 相對這段過程最高 MA20，最低點深度 ≥ 1.8%。
5. 最低點必須是近 16 根新低。
6. 破底後 36 根內，第一根收盤同時大於 MA5、MA10、MA20 就進場。
7. 停損放破底低點；停利 2R；否則最多再看 20 根，用收盤出場。同一根先停損、再停利。

原版掃描預設：成交額前 100、股價 &lt; 1000。本研究沒有改這些進出場定義。

漏斗（主池、含暖機）：跌破 {results['original_meta']['funnel'].get('cross_below')} → 成波 {results['original_meta']['funnel'].get('wave_ok')} → 進場候選 {results['original_meta']['funnel'].get('entry')} → 日期與股價過濾後 {results['original_meta']['n']} 筆。

## 3. 交易成本

| 項目 | 假設 |
|---|---|
| 手續費 | 法定 0.1425%，買賣各一次，不假設折扣 |
| 證交稅 | 賣出 0.3%。策略可抱過夜，不用當沖 0.15% |
| 滑價 | 買賣各 0.10% |
| 來回合計 | 約 {costs['round_trip_approx']*100:.3f}% |

買進用訊號收盤加滑價，賣出用停損／停利／時間出場價減滑價，再扣費稅。下面「毛」是未扣成本，「費稅」是只扣手續費與證交稅，「淨」是費稅加滑價。

報酬主表是**各筆報酬相加**，方便比較期望值；不是帳戶複利。同時列出「每筆用 1% 本金」的權益，避免把相加百分比誤當成帳戶報酬。

## 4. 原版完整績效

### 4.1 全樣本

| 口徑 | 筆數 | 勝率 | 賺賠比 | PF | 平均每筆 | 中位數 | 合計 | 相加曲線 MDD | 最差單筆 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{row_stats("毛報酬", orig['full']['gross'])}
{row_stats("只扣費稅", orig['full']['fee_tax'])}
{row_stats("淨報酬", orig['full']['net'])}

出場：停利 {orig['full']['net']['reasons'].get('target', 0)}、停損 {orig['full']['net']['reasons'].get('stop', 0)}、時間停 {orig['full']['net']['reasons'].get('time', 0)}、資料尾未平 {orig['full']['net']['reasons'].get('open', 0)}。

每筆 1% 本金：原版期末權益約 {fu['original']['equity_1pct']['end']:.3f}，最大回撤 {fu['original']['equity_1pct']['mdd']*100:.1f}%。  
同一時間最多同時持有 **{fu['original']['max_concurrent']}** 筆，單一進場日最多 **{conc['max_trades_one_day']}** 筆。原版訊號太密，固定資金無法全部承接。

### 4.2 樣本內 / 樣本外

| 區間 | 口徑 | 筆數 | 勝率 | PF | 平均每筆 | 合計 | 最差單筆 |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | 毛 | {orig['train']['gross']['count']} | {orig['train']['gross']['win_rate']:.1f}% | {num(orig['train']['gross']['pf'])} | {pct(orig['train']['gross']['avg'])} | {pct(orig['train']['gross']['total'], 1)} | {pct(orig['train']['gross']['worst'])} |
| Train | 淨 | {orig['train']['net']['count']} | {orig['train']['net']['win_rate']:.1f}% | {num(orig['train']['net']['pf'])} | {pct(orig['train']['net']['avg'])} | {pct(orig['train']['net']['total'], 1)} | {pct(orig['train']['net']['worst'])} |
| Test | 毛 | {orig['test']['gross']['count']} | {orig['test']['gross']['win_rate']:.1f}% | {num(orig['test']['gross']['pf'])} | {pct(orig['test']['gross']['avg'])} | {pct(orig['test']['gross']['total'], 1)} | {pct(orig['test']['gross']['worst'])} |
| Test | 淨 | {orig['test']['net']['count']} | {orig['test']['net']['win_rate']:.1f}% | {num(orig['test']['net']['pf'])} | {pct(orig['test']['net']['avg'])} | {pct(orig['test']['net']['total'], 1)} | {pct(orig['test']['net']['worst'])} |

樣本外毛報酬仍正，淨報酬仍負。問題穩定存在，不是單一段行情造成。

### 4.3 是否集中在少數交易日或標的

- 36 個月裡，原版淨合計為正的只有 **{int((monthly['net']>0).sum())}** 個月。
- 淨報酬最好的 5 個進場日合計 {pct(conc['top5_day_sum'], 1)}，最差 5 日合計 {pct(conc['worst5_day_sum'], 1)}。全樣本淨合計為負，代表少數大賺日仍救不回成本與停損。
- 最好單日 {conc['best_day']}，當日 {conc['top_days'][0]['n']} 筆，淨合計 {pct(conc['best_day_pnl'], 1)}。
- 單一標的最多 {conc['max_trades_one_code']} 筆。淨貢獻前五：{", ".join(f"{x['code']} {pct(x['pnl'], 1)}" for x in conc['top_codes'][:5])}。
- 拿掉淨報酬最高的 5 個交易日後，原版淨平均變成 {pct(fu['original']['exclude_top5_days']['avg'])}。

原版不是靠一兩檔股票撐起來，而是**很多檔一起在反彈日賺錢、在回檔日一起停損**。交易日層級的叢集風險很高。

### 4.4 穩健性

| 檢查 | 筆數 | 淨勝率 | 淨平均 | 淨 PF |
|---|---:|---:|---:|---:|
| 主樣本：2023-12-14 固定前 100 | {orig['full']['net']['count']} | {orig['full']['net']['win_rate']:.1f}% | {pct(orig['full']['net']['avg'])} | {num(orig['full']['net']['pf'])} |
| 月滾股票池：每月用前一次季底前 100 | {roll['count']} | {roll['win_rate']:.1f}% | {pct(roll['avg'])} | {num(roll['pf'])} |
| 同一檔不重疊持倉 | {onepos['count']} | {onepos['win_rate']:.1f}% | {pct(onepos['avg'])} | {num(onepos['pf'])} |

月滾股票池把淨平均拉近 0，但仍未穩定為正。原版本來就幾乎一波只進一次，所以「同檔不重疊」幾乎不改變結論。

## 5. 原版主要虧損來源（只看 Train）

診斷只用 2024-01-02～2025-06-30，避免用樣本外調參。

### 5.1 大盤環境

{diag_table(diag['idx_regime'])}

加權站上 MA20 時，原版淨平均勉強翻正；加權在均線下時明顯較差。這是後面唯一在第一輪樣本內轉正的濾網來源。

### 5.2 均線斜率、量能、MA60、假站上

{diag_table(diag['ma20_dir'])}

{diag_table(diag['vol_dir'])}

{diag_table(diag['ma60_dir'])}

{diag_table(diag['fake_dir'])}

破底翻當下 MA20 多半還在下降，硬要均線翻揚會把樣本砍到很小，而且淨平均更差。量能沒有分開好壞。站上 MA60、不准假站上，都只是少賠一點，沒有翻正。

### 5.3 進場時段

{diag_table(diag['hour'])}

五個時段淨平均都是負的。09:00 筆數最多；13:00 更差，但拿掉任一時段都救不回原版。

### 5.4 彈幅、深度、乖離、停損距離

彈幅四分位：

{diag_table(diag['bounce_q'])}

深度四分位：

{diag_table(diag['depth_q'])}

乖離四分位：

{diag_table(diag['bias_q'])}

弱彈、淺破底最傷。Train 裡彈幅最高四分位、深度最高四分位淨平均為正，這是後續觀察版的來源。注意：這是看過 Train 分布之後才加的，不是第一輪事先登記。

### 5.5 停損停利與持有週期

{diag_table(diag['reason'])}

停損大約平均 {pct(diag['reason'][0]['avg'])}，2R 停利平均 {pct([r for r in diag['reason'] if r['bucket']=='target'][0]['avg'])}。時間出場整體小賺，但勝率與幅度不夠覆蓋停損。第一輪把停利改 1R、停損上限 5%、時間停改 12 根，Train 淨平均都更差，代表原版的問題不是「停利太遠」這麼簡單，而是進場品質加上成本。

## 6. 優化、防過擬合、樣本外

### 6.1 第一輪事先登記候選

挑選規則事先寫死：Train 淨筆數 ≥ 80、淨平均 > 0、PF > 1.05；否則只記錄 Train 淨平均最高者，並標示未通過。Test 不用來挑選。

| 版本 | Train 筆數 | Train 淨平均 | Train PF | Test 筆數 | Test 淨平均 | Test PF |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(cand_lines)}

第一輪結果：

- 通過門檻的版本：**{"無" if not selected["eligible_names"] else "、".join(selected["eligible_names"])}**
- Train 淨平均最高：{selected["label"]}，但門檻 **{"通過" if selected["passed_train_gate"] else "未通過"}**
- 該版本 Test 淨平均 {pct(selected["test"]["net"]["avg"])}、PF {num(selected["test"]["net"]["pf"])}、勝率 {selected["test"]["net"]["win_rate"]:.1f}%

「加權 > MA20」在單一 holdout 仍為正，但 Train PF 只有 {num(fu['idx_ma20']['train_net']['pf'])}，而且中位數仍是負的。

### 6.2 Walk-Forward

每段用前 12 個月重選，再看後面 6 個月。

| Train | Test | 該段選出 | 門檻 | Train 淨平均 | Test 筆數 | Test 淨平均 | Test PF | 原版 Test 淨平均 |
|---|---|---|---|---:|---:|---:|---:|---:|
{chr(10).join(wf_lines)}

四段裡有兩段樣本外為負。2026 上半年原版自己也轉正，代表那段偏多頭，不能當成規則突然有效。2026 下半年原版與「加權 > MA20」都轉弱。

### 6.3 樣本內診斷後的後續觀察

Train 深度第 75 百分位 = {follow['train_depth_q75']*100:.2f}%；彈幅第 75 百分位 = {follow['train_bounce_q75']*100:.2f}%。後續把彈幅門檻取整為 5%。

| 版本 | Train 筆數 | Train 淨平均 | Train PF | Test 筆數 | Test 淨平均 | Test PF | 去掉最賺 5 日後淨平均 | 最近一段 WF 2026H2 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
{fu_line("original", "原版")}
{fu_line("idx_ma20", "加權>MA20")}
{fu_line("bounce5", "彈幅≥5%")}
{fu_line("depth_q75", "深度≥Train Q75")}
{fu_line("idx_bounce5", "加權>MA20 且彈幅≥5%")}
{fu_line("idx_depth_q75", "加權>MA20 且深度≥Q75")}

後續版本的 Walk-Forward 淨平均：

| 樣本外窗 | 原版 | 加權>MA20 | 彈幅≥5% | 加權且彈幅≥5% | 加權且深度≥Q75 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(wf_fu)}

解讀：

- 「彈幅 ≥ 5%」有交易邏輯：原版沒有最低反彈幅度，弱彈比較像還沒站穩。Train / 單一 Test 都還正。
- 「加權 > MA20 且彈幅 ≥ 5%」樣本內外平均較高，中位數也轉正；但 2026 下半年轉負，拿掉最賺 5 日後優勢變薄。
- 這些後續規則看過 Train 分布，過擬合風險高於第一輪事先登記候選。
- 同一根仍可能一次出現數十檔，紙上每筆獨立計算會高估可執行報酬。

## 7. 圖表

- 全樣本權益：![全樣本權益](figures/equity_full.png)
- 樣本內權益：![樣本內權益](figures/equity_train.png)
- 樣本外權益：![樣本外權益](figures/equity_test.png)
- 後續觀察全樣本：![後續全樣本](figures/equity_followup.png)
- 後續觀察樣本外：![後續樣本外](figures/equity_followup_test.png)
- 原版每月毛／淨：![每月](figures/monthly_original.png)
- 原版單筆分布：![分布](figures/hist_original.png)
- 樣本內大盤濾網：![大盤](figures/diag_index.png)
- 樣本內時段：![時段](figures/diag_hour.png)
- 樣本內 MA20 方向：![MA20](figures/diag_ma20.png)
- 樣本內出場原因：![出場](figures/diag_reason.png)
- 第一輪候選 Train：![候選Train](figures/candidates_train.png)
- 第一輪候選 Test（只對照，不用來挑選）：![候選Test](figures/candidates_test.png)

## 8. 每月原版報酬

合計是各筆相加，不是帳戶報酬。

{chr(10).join(month_lines)}

## 9. 限制

- Yahoo 1h 不是交易所逐筆資料，偶有缺檔、上市初期較短、成交量異常。缺檔不補假資料。
- 主股票池固定在 2023-12-14，和「每天重抓熱門股」不同；月滾版本已另列。
- 進場用訊號根收盤，實務上要等該根收完，下一筆成交可能更差。
- 停損／停利用 1h 高低價觸價，沒有模擬漲跌停鎖死、流動性不足。
- 各筆相加假設每筆都能用同樣名目成交；原版同時觸發太多，這點不成立。
- 本研究沒有做空、沒有融資券、沒有當沖稅率。

## 10. 重現

```bash
pip install -r requirements.txt
python3 research/tw-1h-reclaim/test_original.py
python3 research/tw-1h-reclaim/download_data.py
python3 research/tw-1h-reclaim/run_research.py
python3 research/tw-1h-reclaim/followup.py
python3 research/tw-1h-reclaim/write_report.py
```

原始碼、逐筆與 JSON 在 `research/tw-1h-reclaim/` 與 `docs/tw-1h-reclaim-backtest/`。

## 11. 最終建議

**原版淘汰，不建議開。** 毛報酬有弱正期望，扣完台股真實成本後，樣本內外都是負期望，而且訊號過度密集、回撤集中在少數交易日。

樣本外仍看得到的改善，主要是：

- 大盤 1h 收盤站上 MA20 才做
- 破底後彈幅至少約 5%，不要做弱彈

但這兩點還不夠構成可上線策略：第一輪最佳濾網沒通過事先門檻，Walk-Forward 不穩，2026 下半年轉弱，獲利仍靠少數反彈日。**優化版同樣不建議開。**
"""
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    print("wrote", OUT / "REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
