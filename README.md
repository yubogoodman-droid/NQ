# NQ 五分 K W 底進場策略

那斯達克期貨（NQ）五分鐘 K 線的 **W 底（雙底）** 做多進場策略。

## NQ 一分 K 破底翻 · 右肩在 MA20 上

對齊手機 1 分圖：先 **破底翻**（跌破近 2 小時低點後快速收復），反彈離開粉紅 **MA20** 後，**右肩踩回 MA20** 才做多，不在收復當根追。

```
破底（近 2 小時低點，只算日盤） → 收復 MA20 → 離開均線 → 右肩回踩 MA20 進場
右肩：相對這波反彈高點至少拉回 25 點再踩 MA20
進場收盤須貼 1m MA20（高於不超過 20 點）；影線掃到但收在均線上方 30 點那種要再等回踩
大陰線砸上 MA20：不進，等下一根小 K；實體超過 30 點且 5m MA20 下彎則這波作廢
停損：右肩低點下方 10 點（不是破底）
停利：1.5R；5m MA20 上彎時 2R。滿 60 根若收盤跌破 MA20 出場
0.8R 後停損拉到進場；同一根 K 的高點不能用來掃這根的低點
13:00 ET 後不進（午餐後／尾盤假右肩）
過濾：貼著下彎 5m MA60，或夾在下彎空頭排列的 5m MA20/MA30 蓋頭底下，或遠低於下彎 5m MA20（瀑布後假破底），則略過
五分 MA20 明確下彎（斜率 < −5）時：追在它上方超過 35 點、或壓在斜率比 −15 更負的蓋子下 → 整波不進
即使五分 MA20 上彎，進場噴離 5m MA20 超過 120 點（主升段中繼，不再是破底翻右肩）→ 整波不進
五分粉紅剛上彎、綠線還下彎、兩條差不到 25 點且價已在綠線上（均線糾結）→ 整波不進
```

只做日盤 09:30–15:45 ET。1m MA20 約 20 分鐘，比 5m MA20（約 100 分鐘）更貼價格。

近一個月 Yahoo 1m（2026-07-30 → 08-28，日盤 09:30–13:00）：**7 筆、勝率 71.4%、+372.6 點**（5 勝）。  
08-03 **#1** 進在圈裡：**09:50 右肩踩 1m MA20 28470**，5m MA20 上彎走 2R **+126.5**。  
你給的 08-28 圖是 **#7**：10:13 破底 29505 → 10:27 大陰線不進 → **10:28 綠 K 確認 29627**，1.5R **+50.2**。  
08-24 同一波：11:18 進場，1.5R **+43**（10:50 那腳只拉回 20 點，之後還破，不是右肩）。  
追在下跌五分 MA20 上太高（08-19 11:05）整波作廢，不再拖到 11:44。

近一週 Yahoo 1m（2026-08-28 → 09-04，日盤）：**2 筆、勝率 50%、+50.2 點**。  
08-28 10:28 圈裡那筆 +50.2（與 30 天最後一天重疊）；**09-01 10:05 保本 0**（這週新的一筆）。08-31 / 09-02 / 09-03 沒進場。09-04 日盤尚未走完。

樣本外近一個月 Yahoo 1m（2026-10-15 → 11-13，日盤）：**2 筆、勝率 100%、+112.1 點**（10-21 09:55 **+66.0**、10-27 10:44 **+46.1**；10-20 已噴離五分 MA20 達 204 點的過高回踩已濾掉）。

台北 2026-11-03 → 12-02（同一套規則，只回測不下單）。Yahoo 1m 實際從 **11-05 08:00 台北** 起（缺 11/3、11/4 美股日盤）。區間內 **1 筆、勝率 100%、+31.1 點／+1.5R**（11-27 10:28 ET＝23:28 台北，26390.50 → 26421.62）。12-02 11:18 ET＝12-03 00:18 台北的停損 −22.5 超出窗口，不計入。

台北 2026-09-03 → 12-02（同一套規則）。Yahoo 一分 K 抓不到 9 月。能算的是 10-15 14:15 美東之後：11-13 那次下載的 **10-21 +66.0、10-27 +46.1**，加上 12-03 重下的 **11-27 +31.1**。合計 **3 筆、勝率 100%、+143.2 點／+4.50R**，最大回撤 0。9 月 3 日到 10 月 15 日下午沒有一分 K。

同一套規則改跑 BingX TQQQ 永續 `NCSKTQQQ2USD-USDT`（2026-09-03 → 12-02 台北，只回測）。NQ 點數 ÷ 27000 換成百分比後 **再 ×3**（3 倍槓桿；不乘 3 的話停損會縮成一兩分錢）。**10 筆、勝率 40%、+1.293%／+2.54R**，最大單筆虧損 −0.491%，最大回撤 1.166%。缺 9/4 08:00–9/5 08:00 台北。`python3 examples/tqqq_bingx_ma20_retest.py`

```bash
python3 examples/nq_5m_ma20_retest.py --interval 1m --period 30d --pages
python3 examples/nq_5m_ma20_retest.py --interval 1m --period 7d --html docs/nq-1m-ma20-retest-7d/index.html
python3 examples/test_nq_5m_ma20_retest.py
```

報告每筆附 **進場當下的五分 K**（粉紅線是 5m MA20）。TradingView：`pinescript/nq_1m_ma20_retest.pine`（已同步內建 0.8R 保本／1.2R 鎖 0.4R 移動停利）。

現在先看圖（8 月）：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/1m-right-shoulder-ma20-d3c2/docs/nq-1m-ma20-retest/view.html  
近一週（8/28–9/04）：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/1m-right-shoulder-ma20-d3c2/docs/nq-1m-ma20-retest-7d/view.html  
樣本外（10/15–11/13）：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/1m-right-shoulder-ma20-d3c2/docs/nq-1m-ma20-retest-octnov/view.html  
台北 11/5–12/2：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/1m-right-shoulder-ma20-d3c2/docs/nq-1m-ma20-retest-202611/view.html  
台北 9/3–12/2（實際只到 10/15 之後）：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/1m-right-shoulder-ma20-d3c2/docs/nq-1m-ma20-retest-202609/view.html  
TQQQ 永續 9/3–12/2：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/1m-right-shoulder-ma20-d3c2/docs/tqqq-bingx-ma20-retest-202609/view.html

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
`pinescript/nq_1m_ma20_retest.pine` 是一分 K 破底翻右肩踩 MA20。  
`pinescript/nq_5m_ma20_retest.pine` 是同一套五分 K 版。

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
