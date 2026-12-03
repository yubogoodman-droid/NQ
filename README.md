# NQ 五分 K W 底進場策略

那斯達克期貨（NQ）五分鐘 K 線的 **W 底（雙底）** 做多進場策略。

## 型態定義

```
        頸線 ─────────●─────────
                   /   \
                  /     \
    第一低點 ●───         ───● 第二低點
                              ↑
                         突破進場
```

| 條件 | 說明 |
|------|------|
| 第一低點 | 波段低點（左右各 3 根 K 確認） |
| 頸線 | 兩低點之間的最高波段高點 |
| 第二低點 | 與第一低點價差 ≤ 0.1%，間隔 5~60 根 K |
| 進場 | 收盤突破頸線，做多 NQ |
| 停損 | 第二低點 |
| 停利 | 量度漲幅：目標 = 頸線 + (頸線 − 最低點) |

## NQ 一分 K 高檔 M 頭跌破 MA60 做空

1 分鐘圖：高檔做出**左高右平/略低**的雙頂（右峰不得再創高），頸線當時仍在 MA60 上方。第二頭確認後，**收盤同時跌破頸線與 MA60**（至少 8 點，避免均線追上吻線）才做空。  
**均線糾結不進**：MA5/10/20/30/60 帶寬（max−min）未滿 28 點就繼續等打開，不在 11:00 那種黏帶裡進場。  
1m 停損在左峰頭頂 +8；5m **+36**（避開 08-24 07:35 那種軋空掃損），且 **5m 停損距離須 ≥ 5 倍 5m ATR14**（濾掉高波動大 K 棒裡的震盪假雙頂）。5m **收盤夾在 MA120 與 MA200 中間、或正貼在 MA200 上方 25 點內不直接撞地板做空**（等跌破慢均 −8 才進）。5m 收盤還在 **MA200 上方超過 150 點且 1h 已破才不空**（#5；#6 那種 1h 沒破加回來）；已破 MA200 但 **1h MA60 還在下面超過 200 點且 MA60 仍往上也不空**（#8 砸到 200、大週期還沒測到）。目標 2R。鎖利下一根才生效：1m 見過 **1.6R 鎖 1.2R**；5m **0.75R 鎖 0.5R、1.2R 鎖 0.9R、1.6R 鎖 1.2R**。持倉最多 120 根，不重疊。風險需 50–220 點。

同一套規則另跑 **五分 K** 與 **一小時 K** 對照（1h 0 筆：M 頭 18 → 高檔 6 → 未破 MA60 6）。1m 圖上粉紅虛線是已收盤的 5m MA60；5m 圖上紫虛線是已收盤的 1h MA60。

```bash
python3 examples/nq_m_head.py --period 60d --pages
python3 examples/nq_m_head.py --period 8d --html output/nq_m_head.html
python3 examples/test_nq_m_head.py
```

報告：`docs/nq-m-head/`（GitHub Pages）／`view.html`（內嵌圖，給 htmlpreview）。

日曆窗回測（不下單）：`python3 examples/backtest_nq_mhead_window.py --start 2026-11-03 --end 2026-12-02`  
報告：`docs/nq-m-head-20261103/`。

Yahoo 日曆窗 2026-11-03 → 12-02（台北，只計進場落在窗內；NQ 期貨沒有套台股 09:00–13:30）：5m 資料涵蓋整窗，**4 筆、3/1、勝率 75%、+446.0 點、+2.70R**，最大單筆 −147.5、已平倉權益最大回撤 −147.5。1m Yahoo 實際只從 **2026-11-09 07:10（台北）** 才有 K 線，窗內 **3 筆、1/2、勝率 33.3%、+2.25 點、+0.02R**，最大單筆 −73.8、最大回撤 −92.5。1h 0 筆。未扣手續費。

三個月窗 2026-09-03 → 12-02（同一套規則）：`python3 examples/backtest_nq_mhead_window.py --start 2026-09-03 --end 2026-12-02`，報告在 `docs/nq-m-head-20260903/`。Yahoo 5m 實際從 **2026-10-10 00:00（台北）** 才有 K 線，9/3–10/9 沒有 5 分 K；這段 **8 筆、5/3、勝率 62.5%、+375.25 點、+2.42R**，最大單筆 −147.5、最大回撤 −371.5。1m 仍從 11/09 07:10 起，和一個月是同一批 3 筆。1h 有涵蓋整段三個月，0 筆。

BingX TQQQ 永續（`NCSKTQQQ2USD-USDT`）補上 Yahoo 1 分 K 沒有的三個月：`python3 examples/backtest_tqqq_mhead_window.py --start 2026-09-03 --end 2026-12-02`，報告在 `docs/tqqq-mhead-20260903/`。點數門檻除以 27000 變成百分比後直接套在 TQQQ 報價上，**不乘 3**。1 分 K 涵蓋整窗，**15 筆、6/9、勝率 40%、−0.89%、−0.97R**，最大單筆 −0.80%、回撤 −1.97%。5 分 K（由 1 分重採樣）**3 筆、全勝、+0.86%、+1.57R**。1 小時 0 筆。未扣手續費。

Yahoo 近一個月（2026-10-15 → 11-13）：1m **7 筆、勝率 57.1%、−122.8**（1m 規則未改）；5m 優化後 **7 筆、4/3、勝率 57.1%、+354.8**（未加過濾前 13 筆、38.5%、−388.0；近兩個月 60d 亦由 21 筆 −354.8 轉為 **12 筆、8/4、勝率 66.7%、+668.2**）。一小時 K 0 筆。

## NQ 一分 K 破底翻 MA Reclaim

1 分鐘圖：跌破近 2 小時低點後，15 根內收復 MA20/MA30，且 MA5>MA10>MA20，做多 NQ。  
停損在破底低點下方；目標 2R（MA20 上彎時 3R）。品質看 1m MA5 / 1m MA60 / 5m MA60 斜率。

```bash
# 近 8 天 / 近一個月回測 + 手機版 HTML（每筆一張圖）
python3 examples/nq_ma_reclaim.py backtest --period 8d --html output/nq_ma_reclaim.html
python3 examples/nq_ma_reclaim.py backtest --period 30d --pages

# Telegram 輪詢（憑證放 tg_config.env，勿提交）
python3 examples/nq_ma_reclaim.py alert --test
python3 examples/nq_ma_reclaim.py alert --dry-run --once
python3 examples/nq_ma_reclaim.py alert
```

近一個月 Yahoo 1m（2026-07-24 → 08-21）：**嚴格 8 筆、勝率 62.5%、約 +614 點**。  
漏斗：破底 1197 → 深度≥10點 293 → 收復+排列後還被 hug/MA60/9–10點/風險擋掉，只剩 8。  
關掉 hug／MA60 特例後（核心）變成 **25 筆、+815 點**，但會多出幾筆 −50 停損（含原本要擋的 08-11 12:39）。

外網（合併後）：https://yubogoodman-droid.github.io/NQ/nq-ma-reclaim/  
現在先看圖：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/nq-1m-ma-reclaim-2484/docs/nq-ma-reclaim/view.html

## 台股成交額前 100 · 同一套破底翻（一週）

```bash
python3 examples/scan_tw_ma_reclaim.py --limit 100 --range 7d --pages
```

2026-08-21 成交額前 100（第 100 名約 17 億）：一週 **7 筆**。  
近一個月、**股價 ≤ 600**：100 檔（台積電／聯發科／大立光等已濾掉）**32 筆、勝率 21.9%、−6.55**。

```bash
python3 examples/scan_tw_ma_reclaim.py --days 30 --max-price 600 --limit 100 --pages
```

月報預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/nq-1m-ma-reclaim-2484/docs/tw-ma-reclaim-30d/view.html

## 幣安黏帶三幕 Telegram

1 分鐘圖：圓 U 吻上 MA99/120/200 黏帶後放量離開，會推 Telegram。  
約 15–25 分鐘後若走出「長均更黏、短均被帶走」（NBIS 那種），會再推一則**強訊號**（帶圖）。

在 `examples/watch_binance_ribbon.py` 最上面填：

```
TELEGRAM_BOT_TOKEN = "..."
TELEGRAM_CHAT_ID = "..."
```

```bash
python3 examples/watch_binance_ribbon.py --test   # 先測通不通
python3 examples/watch_binance_ribbon.py          # 每根 1m 收盤掃一次
```

## 快速開始

```bash
pip install -r requirements.txt
python examples/run_backtest.py --demo
```

### 使用自己的五分 K 資料

CSV 需含欄位：`datetime, open, high, low, close`

```bash
python examples/run_backtest.py --csv your_nq_5m.csv
```

### 產生今日 HTML 圖表

```bash
# 交易卡片報告（每筆分開，手機版，推薦）
python3 examples/chart_today.py --report --pages

# 30 天回測報告
python3 examples/chart_today.py --report --days 30 -o output/nq_report_30d.html

# 單一大圖
python3 examples/chart_today.py
```

### 股市進出簿

手機也能用的買賣帳本，資料存在瀏覽器本機，可匯出 JSON / CSV。

- 本機：開 `docs/journal/index.html`
- GitHub Pages：`https://yubogoodman-droid.github.io/NQ/journal/`

可記台股／美股買進賣出、自動帶入台股手續費與證交稅、用先進先出算持倉與已實現損益，並在持倉裡手動設現價看未實現。

## 外網開啟

1. **GitHub Pages（永久）**  
   到 [Repo Settings → Pages](https://github.com/yubogoodman-droid/NQ/settings/pages)，Source 選 **GitHub Actions**，儲存後重新執行 workflow。  
   網址：`https://yubogoodman-droid.github.io/NQ/`

2. **HTML Preview（免部署）**  
   https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/index.html

## TradingView

`pinescript/nq_w_bottom_5m.pine` 可直接貼入 TradingView Pine Editor，套用至 NQ1! 或 MNQ1! 五分圖。

## 參數調整

在 `nq/strategy.py` 的 `NQWBottomStrategy` 中：

| 參數 | 預設 | 說明 |
|------|------|------|
| `swing_lookback` | 3 | 轉折確認 K 數 |
| `low_tolerance_pct` | 0.001 | 兩低點價差容忍（0.1%） |
| `min_bars_between_lows` | 5 | 兩低點最少間隔 |
| `max_bars_between_lows` | 60 | 兩低點最多間隔（約 5 小時） |

## 風險提示

本策略僅供學習與回測，不構成投資建議。實盤請搭配流動性時段、滑價、保證金與個人風控。
