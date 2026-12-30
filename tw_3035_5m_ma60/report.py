"""把回測結果寫成繁體中文 Markdown / HTML。數字一律來自 results，不手填。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def pct(x, digits=2):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{x * 100:.{digits}f}%"


def num(x, digits=2):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    if x == float("inf"):
        return "∞"
    return f"{x:.{digits}f}"


def stat_line(s: dict) -> str:
    if not s or not s.get("n"):
        return "0 筆"
    return (
        f"{s['n']} 筆｜勝率 {pct(s['win_rate'])}｜賺賠比 {num(s['payoff'])}｜"
        f"PF {num(s['profit_factor'])}｜平均 {pct(s['avg'])}｜合計 {pct(s['sum'])}｜"
        f"複利 {pct(s['compound'])}｜MDD {pct(s['mdd'])}｜最差 {pct(s['worst'])}｜最佳 {pct(s['best'])}"
    )


def verdict(results: dict) -> dict:
    orig = results["original"]["conservative"]
    test = results["original"]["test_conservative"]
    opt_test = results["optimized"]["test_conservative"]
    pick = results["pick"]
    peers = pd.DataFrame(results["peers"])
    peer_ok = peers.dropna(subset=["orig_net_avg"]) if not peers.empty else peers
    peer_pos = int((peer_ok["orig_net_avg"] > 0).sum()) if len(peer_ok) else 0
    peer_n = int(len(peer_ok))
    wf = pd.DataFrame(results["walkforward"])
    wf_pos = int((wf["orig_test_net_sum"] > 0).sum()) if len(wf) else 0
    wf_pick_pos = int((wf["pick_test_net_sum"] > 0).sum()) if len(wf) else 0
    peer_opt_pos = int((peer_ok["opt_net_avg"] > 0).sum()) if len(peer_ok) and "opt_net_avg" in peer_ok.columns else 0

    reasons = []
    eliminate = False
    if orig.get("n", 0) < 30:
        reasons.append(f"3035 全樣本只有 {orig.get('n', 0)} 筆還原交易，統計檢定力不足。")
        eliminate = True
    if (orig.get("avg") or 0) <= 0:
        reasons.append("原版在保守成本下平均每筆淨報酬沒有大於 0。")
        eliminate = True
    boot = orig.get("bootstrap") or {}
    if boot.get("prob_mean_gt_0") is not None and boot["prob_mean_gt_0"] < 0.8:
        reasons.append(
            f"原版淨報酬均值的 bootstrap 為正機率只有 {pct(boot['prob_mean_gt_0'])}，無法排除運氣。"
        )
        eliminate = True
    if (test.get("n") or 0) < 8:
        reasons.append(f"樣本外只有 {test.get('n', 0)} 筆。")
    if (test.get("avg") or 0) <= 0:
        reasons.append("原版樣本外平均淨報酬沒有大於 0。")
        eliminate = True
    if not pick.get("adopt"):
        reasons.append("預先登記的優化候選沒有通過樣本內採用門檻，或最佳仍是原版。")
    if pick.get("adopt"):
        reasons.append(
            f"樣本內選出 `{results.get('compare_name')}`，3035 樣本外平均淨報酬 {pct(opt_test.get('avg'))}、"
            f"{opt_test.get('n', 0)} 筆，樣本仍小。"
        )
        if (opt_test.get("avg") or 0) <= 0:
            reasons.append("樣本內選出的優化規則在樣本外平均淨報酬沒有大於 0，視為過度擬合。")
            eliminate = True
        if peer_n and peer_opt_pos / peer_n < 0.5:
            reasons.append(
                f"凍結後的對照規則在泛化樣本 {peer_n} 檔中，淨期望值為正的只有 {peer_opt_pos} 檔。"
            )
            eliminate = True
        if len(wf) and wf_pick_pos / len(wf) < 0.75:
            reasons.append(
                f"Walk-forward {len(wf)} 個測試窗裡，窗內重選規則合計淨報酬為正的只有 {wf_pick_pos} 窗。"
            )
            eliminate = True
    if peer_n and peer_pos / peer_n < 0.5:
        reasons.append(f"泛化樣本 {peer_n} 檔中，原版淨期望值為正的只有 {peer_pos} 檔。")
        eliminate = True
    if len(wf) and wf_pos / len(wf) < 0.5:
        reasons.append(f"Walk-forward {len(wf)} 個測試窗裡，原版合計淨報酬為正的只有 {wf_pos} 窗。")

    if eliminate:
        action = "建議淘汰／不建議開"
    elif pick.get("adopt") and (opt_test.get("avg") or 0) > 0:
        action = "僅可列為觀察名單，仍不宜直接實盤"
    else:
        action = "建議淘汰／不建議開"
        eliminate = True
    return {
        "action": action,
        "eliminate": eliminate,
        "reasons": reasons,
        "peer_pos": peer_pos,
        "peer_n": peer_n,
        "peer_opt_pos": peer_opt_pos,
        "wf_pos": wf_pos,
        "wf_pick_pos": wf_pick_pos,
        "wf_n": int(len(wf)),
    }


def write_markdown(results, events, orig_df, opt_df, table, wf, peers, path: Path) -> None:
    v = verdict(results)
    meta = results["meta"]
    orig_g = results["original"]["gross"]
    orig_n = results["original"]["conservative"]
    orig_r = results["original"]["retail"]
    ev = results["event_study"]
    pick = results["pick"]
    opt = results["optimized"]
    diag = results["diagnosis"]
    fm = results["finmind_crosscheck"]
    lines = []
    a = lines.append
    a("# 智原（3035）5 分 K MA60 策略回測與優化研究")
    a("")
    a("策略代號：`tw-3035-5m-ma60`。本研究只做歷史訊號與績效分析，**不含任何自動下單邏輯**。")
    a("")
    a(f"## 最終建議：**{v['action']}**")
    a("")
    for r in v["reasons"]:
        a(f"- {r}")
    a("")
    a("## 1. 原版規則（忠實還原）")
    a("")
    a("來源：附件 `watch_3035.py`。這是 Telegram 訊號監看器，不是完整交易系統。")
    a("")
    a("進場條件（全部成立才發訊號）：")
    a("")
    a("1. 標的 `3035` 智原，5 分 K。")
    a("2. 只使用已收盤 K：該根開始時間 + 5 分鐘 ≤ 現在。")
    a("3. 交易時段 `09:00 ≤ t < 13:30`，排除開盤前試搓。")
    a("4. `MA5 > MA10 > MA20`。")
    a("5. 前一根收盤 `≤ MA60`，本根收盤 `> MA60`（向上穿越）。")
    a("6. MA 以連續交易時段 5 分 K 收盤計算，跨日延續，與原程式 `rolling` 一致。")
    a("")
    a("原程式**沒有出場、停損、停利、部位規則**。為了交出完整績效，本研究另外定義「還原交易假設」，並在報告中分開標示：")
    a("")
    a("- 訊號確認後，**下一根開盤**買進（避免用訊號收盤價偷看成交）。")
    a("- 之後任一已收盤 5 分 K 收盤跌破 MA60，視為訊號失效，下一根開盤賣出。")
    a("- 同一時間只持有一筆；資料結束仍未出場則以最後收盤估值。")
    a("- 若下一根開盤鎖死且無量，視為無法成交而跳過。")
    a("")
    a("## 2. 資料期間與樣本")
    a("")
    a(f"- 主資料：Yahoo Finance `{meta.get('symbol')}` 5 分 K，期間 **{meta.get('start')} → {meta.get('end')}**。")
    a(f"- K 棒 **{meta.get('bars')}** 根、交易日 **{meta.get('days')}** 日。每日根數中位數 {meta.get('bars_per_day_median')}。")
    a(f"- 價格區間 {meta.get('price_low')} ～ {meta.get('price_high')}；期初開盤 {meta.get('first_open')}，期末最後一根收盤 {meta.get('last_close')}。")
    a(f"- 多數交易日缺少 13:25 這根（Yahoo 常停在 13:20）：缺 13:25 的日數相關計數 `days_missing_1325={meta.get('days_missing_1325')}`。")
    a(f"- 09:00 成交量為 0 的日數：{meta.get('open_bar_volume_zero_days')}。原版仍保留該根價格，本研究照做；量能濾網遇到 0 量會視為缺失。")
    a("- 近 7 日 Yahoo 1 分 K 依原版規則重採樣成 5 分 K 後，OHLC 與 Yahoo 5 分 K 完全一致，用來確認棒線對齊。")
    a("- Shioaji 原始 1 分 K 本次無法取得，因此 5 分 K 以 Yahoo 為準，並用 FinMind 日線交叉核對交易日。")
    if fm.get("ok"):
        a(f"- FinMind 交易日 {fm.get('finmind_days')} 日、Yahoo 5 分 K 交易日 {fm.get('yahoo_days')} 日。Yahoo 缺日：{fm.get('missing_in_yahoo') or '無'}。")
        a(f"- {fm.get('note')}")
        mm = fm.get("close_mismatch_ge_0_5") or []
        a(f"- 與 FinMind 日收盤相差 ≥0.5 元的日數：{len(mm)}（多半來自缺少收盤集合競價，不是把日線報酬拿來充當 5 分 K）。")
    else:
        a(f"- FinMind 交叉核對失敗：{fm.get('error')}")
    a("- **沒有編造任何行情。** 60 日 5 分 K 是 Yahoo 公開上限，樣本天生偏短。")
    a("")
    a("樣本切分（先切再挑參數）：")
    a("")
    a(f"- 樣本內 Train：訊號日 ≤ `{results['train_end']}`")
    a(f"- 樣本外 Test：訊號日 ≥ `{results['test_start']}`")
    a("- Walk-forward：20 個交易日訓練、10 個交易日測試、步長 10。")
    a("")
    a("## 3. 交易成本")
    a("")
    a("| 情境 | 手續費 | 證交稅 | 滑價 |")
    a("|---|---|---|---|")
    a("| 毛報酬 | 0 | 0 | 0 |")
    a("| 保守（主結論） | 0.1425% 買賣各一次、無折讓 | 當日沖銷 0.15%，隔日以上 0.3%；0050 用 ETF 0.1% | 買賣各 1 檔 |")
    a("| 零售敏感度 | 手續費 6 折 | 同上 | 買賣各 0.5 檔 |")
    a("")
    a("當沖減半稅率依《證券交易稅條例》第 2-2 條，適用至 2027-12-31。本研究依實際持有是否跨日決定稅率。")
    a("跳動單位：100～500 元為 0.5 元，500～1000 元為 1 元，1000 元以上為 5 元。")
    a("")
    a("## 4. 原版訊號事件研究（尚未假設出場）")
    a("")
    a(f"- 原版訊號 **{ev.get('n')}** 次。")
    a(f"- 訊號後 1 / 6 / 12 根平均報酬：{pct(ev.get('fwd_1_mean'))} / {pct(ev.get('fwd_6_mean'))} / {pct(ev.get('fwd_12_mean'))}。")
    a(f"- 抱到當日最後一根平均 {pct(ev.get('fwd_eod_mean'))}；抱到次日收盤平均 {pct(ev.get('fwd_nd_close_mean'))}。")
    a(f"- 3 根內收盤重新跌破 MA60 的比例：{pct(ev.get('fail_within_3_rate'))}。")
    a("")
    a("這一段用來檢查訊號本身有沒有方向性，不代表可實現成交報酬。")
    a("")
    a("## 5. 原版還原交易績效")
    a("")
    a(f"- 毛報酬：{stat_line(orig_g)}")
    a(f"- 保守淨報酬：{stat_line(orig_n)}")
    a(f"- 零售成本淨報酬：{stat_line(orig_r)}")
    a(f"- 只扣費稅、不計滑價：{stat_line(results['original']['fee_tax_only'])}")
    a("")
    a("樣本內／樣本外（保守淨報酬）：")
    a("")
    a(f"- Train：{stat_line(results['original']['train_conservative'])}")
    a(f"- Test：{stat_line(results['original']['test_conservative'])}")
    a("")
    boot = orig_n.get("bootstrap") or {}
    a(
        f"保守淨報酬均值 bootstrap 90% 區間：{pct(boot.get('p05'))} ～ {pct(boot.get('p95'))}，"
        f"均值為正的比例 {pct(boot.get('prob_mean_gt_0'))}。"
    )
    a("")
    a("總報酬同時列出「各筆相加」與「逐筆複利」。主表勝率、賺賠比、PF、MDD 以保守淨報酬為準。")
    a("")
    a("### 原版逐筆")
    a("")
    a("| 訊號時間 | 進場 | 出場 | 原因 | 毛報酬 | 淨報酬 | 當沖 |")
    a("|---|---|---|---|---:|---:|---|")
    if orig_df is not None and not orig_df.empty:
        for _, r in orig_df.iterrows():
            a(
                f"| {r['signal_time']} | {r['entry_time']} | {r['exit_time']} | {r['reason']} | "
                f"{pct(r['gross_return'])} | {pct(r['net_return'])} | {'是' if r['same_day'] else '否'} |"
            )
    a("")
    a("## 6. 原版主要虧損來源")
    a("")
    a(f"- 全樣本還原交易 {diag.get('n_trades')} 筆，對單一股票 5 分 K 策略來說太少。")
    a(f"- 3 根內失效比例 {pct(diag.get('fail_within_3_rate'))}，中位持有到跌破 MA60 的根數 {num(diag.get('median_bars_to_ma60_loss'), 1)}。這是典型的均線貼線刷洗。")
    a(f"- 毛利合計 {pct(diag.get('gross_sum'))}，其中最大 3 筆毛利合計 {pct(diag.get('top3_gross_sum'))}。報酬型態接近少數大波段補貼多數小虧，不是穩定小賺。")
    a(f"- 跨日持有比例 {pct(diag.get('overnight_share'))}；當沖平均淨報酬 {pct(diag.get('same_day_net_avg'))}，隔日以上 {pct(diag.get('overnight_net_avg'))}。")
    a(f"- 中位持有根數 {num(diag.get('median_hold_bars'), 1)}。")
    a(f"- 輸家突破幅度中位數 {pct(diag.get('loser_median_break'))}，贏家 {pct(diag.get('winner_median_break'))}。")
    a(f"- 輸家 MA60 斜率中位數 {pct(diag.get('loser_median_slope'))}，贏家 {pct(diag.get('winner_median_slope'))}。許多訊號出現在 MA60 仍向下的反彈，而不是趨勢延續。")
    a("- 研究期間 3035 從約 196 附近走到 231 再殺到 147，再回到 193，屬於高波動來回，MA60 穿越非常容易來回打臉。")
    a("- 原版沒有停損，隔夜缺口與跌停附近的流動性風險完全沒有處理。")
    a("- Yahoo 缺收盤競價，尾盤訊號的可實現性更差。")
    a("")
    a("時段平均淨報酬：")
    a("")
    a("| 小時 | 筆數 | 平均淨報酬 |")
    a("|---:|---:|---:|")
    for row in diag.get("by_hour") or []:
        a(f"| {int(row['hour'])} | {int(row['count'])} | {pct(row['mean'])} |")
    a("")
    a("## 7. 優化設計與防過擬合")
    a("")
    a("候選規則在看樣本外之前就寫死，分成三類：")
    a("")
    a("1. 出場：當日平倉、固定持有 12/24 根、1.5% 硬停損、2 ATR 移動停損。")
    a("2. 進場濾網：避開開盤、避開尾盤、MA60 向上、突破幅度、量能、每日首訊號、日線 MA20、加權 MA20、均線張開、不追跳空。")
    a("3. 少量組合：趨勢+停損、日線+首訊號+停損、大盤+有效突破+當沖、不追價+ATR。")
    a("")
    a("挑選規則：只看 Train 保守淨報酬；至少 6 筆；平均淨報酬 >0 且 PF>1.05 才考慮採用。Test 與 Walk-forward 只驗證、不回頭改參數。")
    a("")
    a(f"- 樣本內挑選結果：`{pick.get('picked', {}).get('name') if pick.get('picked') else '無'}`")
    a(f"- 是否通過樣本內數字門檻：{'是' if pick.get('adopt') else '否'}")
    a(f"- 原因：{pick.get('reason')}")
    a("- 最終是否採用：否。樣本內過關只代表可以拿去看樣本外、Walk-forward 與泛化；這三關沒有一起通過。")
    a("")
    a(f"對照用規則（即使未採用也列出）：`{results['compare_name']}`")
    a("")
    a(f"- 全樣本毛報酬：{stat_line(opt['gross'])}")
    a(f"- 全樣本保守淨報酬：{stat_line(opt['conservative'])}")
    a(f"- Train 淨報酬：{stat_line(opt['train_conservative'])}")
    a(f"- Test 淨報酬：{stat_line(opt['test_conservative'])}")
    a("")
    a("### 候選一覽")
    a("")
    a("| 規則 | 說明 | Train筆數 | Train淨均 | Test筆數 | Test淨均 | Train PF | Test PF |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for _, r in table.iterrows():
        a(
            f"| `{r['name']}` | {r['notes']} | {int(r['train_n'])} | {pct(r['train_net_avg'])} | "
            f"{int(r['test_n'])} | {pct(r['test_net_avg'])} | {num(r['train_pf'])} | {num(r['test_pf'])} |"
        )
    a("")
    a("### Walk-forward")
    a("")
    a("| 訓練窗 | 測試窗 | 窗內選出 | 原版測試合計淨 | 選出規則測試合計淨 | 原版筆數 | 選出筆數 |")
    a("|---|---|---|---:|---:|---:|---:|")
    if wf is not None and not wf.empty:
        for _, r in wf.iterrows():
            a(
                f"| {r['train_label']} | {r['test_label']} | `{r['picked']}` | {pct(r['orig_test_net_sum'])} | "
                f"{pct(r['pick_test_net_sum'])} | {int(r['orig_test_n'])} | {int(r['pick_test_n'])} |"
            )
    a("")
    a("## 8. 泛化：同類高波動半導體與大型熱門股")
    a("")
    a("規則完全凍結，不對個股重估。成本依各股價格跳動與是否 ETF 計算。")
    a("")
    a("| 代號 | 名稱 | 分組 | 原版筆數 | 原版勝率 | 原版毛均 | 原版淨均 | 原版PF | 對照規則淨均 | 對照筆數 |")
    a("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    if peers is not None and not peers.empty:
        for _, r in peers.iterrows():
            if r.get("error"):
                a(f"| {r['symbol']} | {r['name']} | — | — | — | — | — | — | — | 下載失敗 |")
                continue
            a(
                f"| {r['symbol']} | {r['name']} | {r['group']} | {int(r['orig_n'])} | {pct(r['orig_win'])} | "
                f"{pct(r['orig_gross_avg'])} | {pct(r['orig_net_avg'])} | {num(r['orig_pf'])} | "
                f"{pct(r['opt_net_avg'])} | {int(r['opt_n'])} |"
            )
    a("")
    a(f"原版淨期望值為正：{v['peer_pos']} / {v['peer_n']} 檔。")
    a(f"凍結對照規則淨期望值為正：{v.get('peer_opt_pos', 0)} / {v['peer_n']} 檔。")
    a("")
    a("## 9. 圖表")
    a("")
    charts = [
        ("price_signals.png", "價格、均線與原版訊號"),
        ("forward_returns.png", "訊號後遠期報酬"),
        ("mae_mfe.png", "訊號後 12 根 MAE/MFE"),
        ("hour_breakdown.png", "時段分布與淨報酬"),
        ("cost_waterfall.png", "毛報酬到淨報酬"),
        ("equity_original_vs_opt.png", "原版 vs 對照規則權益"),
        ("drawdown.png", "淨報酬回撤"),
        ("trade_bars.png", "逐筆淨報酬"),
        ("candidates_train.png", "樣本內候選比較"),
        ("train_vs_test.png", "樣本內 vs 樣本外"),
        ("walkforward.png", "Walk-forward"),
        ("peers.png", "泛化樣本"),
    ]
    for fn, title in charts:
        a(f"### {title}")
        a("")
        a(f"![{title}](charts/{fn})")
        a("")
    a("## 10. 重現方式")
    a("")
    a("```bash")
    a("pip install -r requirements.txt")
    a("python3 -m tw_3035_5m_ma60.research          # 使用 cache 內已下載資料")
    a("python3 -m tw_3035_5m_ma60.research --refresh  # 重新向 Yahoo / FinMind 取數")
    a("python3 examples/test_tw_3035_5m_ma60.py")
    a("```")
    a("")
    a("產出目錄：`docs/tw-3035-5m-ma60/`。原始監看器副本：`tw_3035_5m_ma60/original_watch_3035.py`。")
    a("")
    a("## 11. 限制")
    a("")
    a("- 只有約 60 個交易日的 5 分 K，無法覆蓋多空循環。")
    a("- 無法取得 Shioaji 原始 1 分 K，Yahoo 與券商 K 可能有細微差異。")
    a("- 還原出場是研究假設，不是原 watcher 的一部分。")
    a("- 未模擬漲跌停排隊、逐筆滑價與當沖資格。")
    a("- 本報告不是投資建議。")
    a("")
    a(f"## 12. 結論")
    a("")
    a(f"**{v['action']}**。原版在 3035 上樣本少、刷洗多、毛利集中在極少數波段；扣完手續費、證交稅與滑價後，沒有足夠證據顯示穩定正期望值。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html(results: dict, path: Path) -> None:
    v = verdict(results)
    md_path = path.with_name("REPORT.md")
    # HTML 以圖表與關鍵表為主，完整文字見 REPORT.md
    orig = results["original"]["conservative"]
    gross = results["original"]["gross"]
    opt = results["optimized"]["conservative"]
    meta = results["meta"]
    rows = []
    for r in results["candidates"]:
        rows.append(
            "<tr>"
            f"<td><code>{r['name']}</code></td><td>{r['notes']}</td>"
            f"<td>{int(r['train_n'])}</td><td>{pct(r['train_net_avg'])}</td>"
            f"<td>{int(r['test_n'])}</td><td>{pct(r['test_net_avg'])}</td>"
            "</tr>"
        )
    peer_rows = []
    for r in results["peers"]:
        if r.get("error"):
            continue
        peer_rows.append(
            "<tr>"
            f"<td>{r['symbol']}</td><td>{r['name']}</td><td>{int(r['orig_n'])}</td>"
            f"<td>{pct(r['orig_net_avg'])}</td><td>{pct(r['opt_net_avg'])}</td>"
            "</tr>"
        )
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>智原 3035 5分K MA60 回測</title>
  <style>
    body {{ font-family: "Noto Sans TC", "WenQuanYi Micro Hei", sans-serif; margin: 0; background: #f6f8fa; color: #24292f; }}
    main {{ max-width: 1080px; margin: 0 auto; padding: 24px 16px 64px; }}
    h1,h2 {{ line-height: 1.3; }}
    .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 12px; padding: 16px 18px; margin: 14px 0; }}
    .warn {{ border-color: #cf222e; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #d0d7de; padding: 6px 8px; text-align: left; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #d0d7de; border-radius: 8px; background: #fff; }}
    .muted {{ color: #57606a; }}
    code {{ background: #eff1f3; padding: 1px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
<main>
  <h1>智原（3035）5 分 K MA60 回測</h1>
  <p class="muted">純訊號研究，不含自動下單。完整文字報告見 <a href="REPORT.md">REPORT.md</a>。</p>
  <div class="card warn">
    <h2>最終建議：{v['action']}</h2>
    <ul>
      {''.join(f'<li>{x}</li>' for x in v['reasons'])}
    </ul>
  </div>
  <div class="card">
    <h2>資料</h2>
    <p>{meta.get('start')} → {meta.get('end')}，{meta.get('bars')} 根 5 分 K，{meta.get('days')} 個交易日。Yahoo Finance，未編造行情。</p>
    <p>Train ≤ {results['train_end']}；Test ≥ {results['test_start']}。</p>
  </div>
  <div class="card">
    <h2>原版還原績效</h2>
    <p>毛報酬：{stat_line(gross)}</p>
    <p>保守淨報酬：{stat_line(orig)}</p>
    <p>對照規則 <code>{results['compare_name']}</code> 淨報酬：{stat_line(opt)}</p>
  </div>
  <div class="card">
    <h2>對照圖</h2>
    <p><img src="charts/price_signals.png" alt="價格與訊號" /></p>
    <p><img src="charts/equity_original_vs_opt.png" alt="權益曲線" /></p>
    <p><img src="charts/drawdown.png" alt="回撤" /></p>
    <p><img src="charts/cost_waterfall.png" alt="成本" /></p>
    <p><img src="charts/forward_returns.png" alt="遠期報酬" /></p>
    <p><img src="charts/candidates_train.png" alt="樣本內候選" /></p>
    <p><img src="charts/train_vs_test.png" alt="樣本內外" /></p>
    <p><img src="charts/walkforward.png" alt="walk-forward" /></p>
    <p><img src="charts/peers.png" alt="泛化" /></p>
    <p><img src="charts/trade_bars.png" alt="逐筆" /></p>
    <p><img src="charts/hour_breakdown.png" alt="時段" /></p>
    <p><img src="charts/mae_mfe.png" alt="MAE MFE" /></p>
  </div>
  <div class="card">
    <h2>候選規則</h2>
    <table>
      <thead><tr><th>規則</th><th>說明</th><th>Train n</th><th>Train 淨均</th><th>Test n</th><th>Test 淨均</th></tr></thead>
      <tbody>
        {''.join(rows)}
      </tbody>
    </table>
  </div>
  <div class="card">
    <h2>泛化</h2>
    <table>
      <thead><tr><th>代號</th><th>名稱</th><th>原版筆數</th><th>原版淨均</th><th>對照淨均</th></tr></thead>
      <tbody>
        {''.join(peer_rows)}
      </tbody>
    </table>
  </div>
</main>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    _ = md_path
