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

## NQ 一分 K 破四小時低 → 站上 MA200

對齊 2026-09-29 01:35 那波（低 30372.25）：跌破近 **4 小時低點**後，**60 根內** 1 分收盤站上 MA200 且 **MA5>10>20>30**，再等 **五分 K 也 5>10>20>30** 才進場／推 Telegram。  
01:31 破 4h 低 → 02:03 一分條件到 → **02:20 五分排列**後才通知。停損在波段低 −12，目標 2R，**回測 30 分鐘出場**。

抱滿 90 分鐘會把先走出來的利潤吐回去。改 30 分鐘後，五分 K 能拉到的最長樣本（Yahoo 約 60 天，2026-09-03 → 10-30）是 **15 筆、勝率 86.7%、+473 點**（抱 90 分鐘是 60%、+356）。09/29 仍在，30 分鐘先鎖 **+5.5**。一分 K Yahoo 只留約 30 天（這次 10/05–10/30）：**7 筆、勝率 42.9%、+107 點**；同一批若抱 90 分鐘是 **−250 點**。再早的分鐘資料沒有，做不到完整三個月。

2026-11-03 → 12-02（台北）只回測、不下單。Yahoo 一分 K 實際從 **11/04 00:00 台北** 才有，**11/03 整天沒有資料**。這段 **2 筆、勝率 0%、−89.2 點（−0.36R）**，最大單筆虧損 −49.2、最大回撤 89.2 點。兩筆都是多單、30 分鐘時間出場：11/06 22:45 台北 −49.2、11/20 16:15 台北 −40.0。漏斗：破 4h 低 97 次，一分條件到 30 次，五分也多頭只有 2 次。

2026-09-03 → 12-02（台北）沿用同一套，只回測、不下單。Yahoo 五分 K 從 **09/24 12:05 台北** 才有，**09/03–09/24 中午沒有資料**；一分 K 這次從 **11/04 22:28 台北** 才有。五分先補 12 筆，有一分之後的 2 筆跟上面一個月同一筆，不重複。合計 **14 筆、勝率 57.1%、−15.0 點（+0.62R）**，最大單筆虧損 −161、最大回撤 250.2 點。比最近一個月的 −89.2 點、−0.36R 接近打平，是因為 09/24–11/02 的五分單合計約 +74 點；回撤主要在最後三筆（11/02 −161、11/06 −49.2、11/20 −40）。09/29 仍在，14:30 台北進場 +5.5。

同一套規則改到 BingX TQQQ 永續 `NCSKTQQQ2USD-USDT` 的一分 K（2026-09-03 → 12-02 台北，資料從 09/01 就有）。NQ 的點數門檻用 27000 換算成百分比後直接套上，**沒有再乘 3**：停損緩衝 0.0444%、品質深度 0.0741%、站上 MA200 0.0296%，停利仍是 2R，30 分鐘出場。結果 **17 筆、勝率 70.6%、+3.30%（+2.47R）**，最大單筆虧損與最大回撤都是 1.26%（11/02 23:30 台北那筆）。09/29 在 14:23 台北進場、+0.43%。跟 NQ 最近一個月的 2 筆、−0.36R 比，這段 TQQQ 一分 K 是正的；主要虧損就是 11/02 那一筆 −1.26%。

同一套 TQQQ 規則再回測最近一個完整月：2026-11-19 → 12-18 台北（12/19 當天還沒走完，進場不算進去）。一分 K 從 11/17 00:00 就有，到 12/19 05:59。結果 **4 筆、勝率 75.0%、−1.80%（+0.19R）**，平均每筆 −0.45%，最大單筆虧損與最大回撤都是 3.73%（12/10 22:45 台北，49.66 → 47.81）。四筆都是 30 分鐘時間出場。11/30 08:00 那筆跟三個月回測的最後一筆相同，+0.12%。三個月是 +3.30%、+2.47R；這個月勝率較高，但一筆 −3.73% 把另外三筆的獲利吃掉，報酬轉成負的。

```bash
python3 examples/nq_4h_ma200.py backtest --period 8d --pages
python3 examples/nq_4h_ma200.py backtest --period 30d --pages
python3 examples/nq_4h_ma200.py backtest --period 90d --pages
python3 examples/nq_4h_ma200.py backtest --from 2026-11-03 --to 2026-12-02 --pages
python3 examples/nq_4h_ma200.py backtest --from 2026-09-03 --to 2026-12-02 --pages
python3 examples/nq_4h_ma200.py backtest --tqqq --from 2026-09-03 --to 2026-12-02 --pages
python3 examples/nq_4h_ma200.py backtest --tqqq --from 2026-11-19 --to 2026-12-18 --pages
python3 examples/nq_4h_ma200.py alert --dry-run --once
python3 examples/nq_4h_ma200.py alert
python3 examples/test_nq_4h_ma200.py
```

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/nq-1m-break-bounce-365c/docs/nq-4h-ma200/view.html  
11/03–12/02：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/nq-1m-break-bounce-365c/docs/nq-4h-ma200/2026-11-03_2026-12-02/view.html  
09/03–12/02：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/nq-1m-break-bounce-365c/docs/nq-4h-ma200/2026-09-03_2026-12-02/view.html  
TQQQ 三個月：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/nq-1m-break-bounce-365c/docs/nq-4h-ma200/tqqq-2026-09-03_2026-12-02/view.html  
TQQQ 一個月：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/nq-1m-break-bounce-365c/docs/nq-4h-ma200/tqqq-2026-11-19_2026-12-18/view.html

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

## 台股 1 小時 K 破底翻（元晶型）

1 小時圖，對齊 6443 元晶 2026-09-16 那波：收盤從 MA20 上方跌到下方後，在下面待 6～36 根（不准假站上），相對過程中最高 MA20 深度 ≥ 3.5%，且最低點是近 16 根新低；破底與翻上不能同一根，從低點至少彈回 3%，再站回 MA20 這波才算。破底後 36 根內，第一根收盤同時大於 MA5 / MA10 / MA20 進場。下面天數放寬是為了 6456 GIS-KY 那種先磨再翻。

回測出場（方便看兩個禮拜成績）：停在破底低、目標 2R、或 20 根時間停。

```bash
# 成交額前 200、近一個月；預設元晶型、股價 1000 以上刪掉
python3 examples/tw_1h_reclaim.py --days 30 --range 2mo --pages --html docs/tw-1h-reclaim-30d/index.html

# 近兩個禮拜
python3 examples/tw_1h_reclaim.py --days 14 --range 2mo --pages

# 不限成交額（仍刪股價 1000 以上）
python3 examples/tw_1h_reclaim.py --limit 0 --days 7 --range 1mo

# 單元測試（不打網路）
python3 examples/test_tw_1h_reclaim.py
```

2026-08-26 → 09-24、成交額前 200 且**股價 < 1000**：元晶型 **149 筆、104 檔**。已平 142 筆勝率 **50.7%**，平均 **+1.30%**；2R 16 筆平均 +12.7%，停損 39 筆平均 −4.8%。6443 元晶 9/16 進場，次日 2R +5.98%。

月報預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-30d/view.html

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
