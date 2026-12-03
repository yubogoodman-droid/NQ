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

## 台股 1 小時 K 破底翻（寬鬆版）

1 小時圖：收盤從 MA20 上方跌到下方後，在下面待 4～36 根（中間 1～2 根假站上不算結束），相對過程中最高 MA20 深度 ≥ 1.8%，且最低點是近 16 根新低；再站回 MA20 這波才算。破底後 36 根內，第一根收盤同時大於 MA5 / MA10 / MA20 進場。不要求急殺、ATR、也不要求先做一腳再吻回的 W。

回測出場（方便看兩個禮拜成績）：停在破底低、目標 2R、或 20 根時間停。

```bash
# 成交額前 100、近兩個禮拜；預設寬鬆、股價 1000 以上刪掉
python3 examples/tw_1h_reclaim.py --limit 100 --days 14 --range 2mo --pages

# 單元測試（不打網路）
python3 examples/test_tw_1h_reclaim.py
```

2026-08-21 → 09-04、成交額前 100 且**股價 < 1000**（聯發科／台積電／大立光等已濾；末名約 11.9 億）：**109 筆、73 檔**。已平 89 筆勝率 **68.5%**，平均 **+3.84%**。進場價 ≥ 1000 的 2 筆（欣興 1135、環球晶 1000）也拿掉。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim/view.html

## 幣安 5m 空頭排列 Telegram

五分 K：`MA7 < MA14 < MA25`，且**前一根收在 MA200 上、這一根收盤才跌破**才推通知。  
跌破時 **MA14 離 MA200 不能太遠**（通知／圖卡預設 ≤3%，能抓到 COLLECT 那種離 14 約 2.5% 的；回測對照 1／2／3／4%）。已在 MA200 下只是短均排好的不算。通知與圖會附**當下這根 15 分 K**（用已收的 5m 合成，不看這根 15m 後面）。

```bash
# Telegram 憑證放 tg_config.env（勿提交）
python3 examples/watch_binance_5m_short.py --test
python3 examples/watch_binance_5m_short.py --once --dry-run
python3 examples/watch_binance_5m_short.py

# 近兩天回測（對照 MA14 離 MA200 1/2/3/4%；圖卡預設 ≤3%）
python3 examples/watch_binance_5m_short.py --backtest --days 2 --pages
python3 examples/watch_binance_5m_short.py --backtest --days 2 --pages --gap 2

# 指定台北日期（只回測，不下單）。預設 ≤3%，成交額前 100
python3 examples/watch_binance_5m_short.py --backtest --from-date 2026-11-03 --to-date 2026-12-02 --limit 100
python3 examples/watch_binance_5m_short.py --backtest --from-date 2026-09-03 --to-date 2026-12-02 --limit 100 --html docs/binance-5m-short-3m/index.html

# 單元測試（不打幣安）
python3 examples/test_watch_binance_5m_short.py
```

只掃 24h 成交額前 100 檔。近兩天（2026-09-04 16:31 → 09-06 16:31）：未限制 324 筆 → **≤2% 為 300 筆 / 92 檔**。  
MA14 離 MA200：≤1% 265 筆、≤2% 300、≤3% 311、≤4% 314。持有 30 分鐘勝率 **34.9%、平均 −0.15%**；60 分鐘 **35.1%、平均 −0.28%**。圖卡另外固定放 COLLECT（含 09-05 20:30、離 14 約 2.50% 那筆）。

2026-11-03 → 12-02（台北，含兩端）、同一套規則、60 分鐘收盤出場：**5224 筆、勝率 50.2%、加總 +224.95 個百分點、平均 +0.04%**。沒有停損，所以沒有 R。最大單筆虧 **−21.06%**（EULUSDT 11-30 07:05），相加曲線最大回撤 **190.27** 個百分點。K 線有抓到暖機（11-02 05:40 起）和出場（到 12-03 02:25）；ANTUSDT 在 11-03 開盤時 MA200 未滿，第一筆是 11-18。

2026-09-03 → 12-02、同一套、今天的成交額前 100：**15896 筆、勝率 48.9%、加總 +126.49 個百分點、平均 +0.01%**。最大單筆虧 **−26.25%**（AGTUSDT 09-30 17:10），最大回撤 **337.04** 個百分點。九月 −239.7，十月 +52.8，十一月 +270.4，十二月前兩天 +43.1。暖機從 09-02 05:40 抓到，出場到 12-03 02:25。ANTUSDT 第一筆 11-18，MSTUUSDT 第一筆 10-13。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/binance-5m-short-align-5ca1/docs/binance-5m-short/view.html  
一個月逐筆與圖：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/binance-5m-short-align-5ca1/docs/binance-5m-short-month/index.html  
三個月逐筆與圖：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/binance-5m-short-align-5ca1/docs/binance-5m-short-3m/index.html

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
