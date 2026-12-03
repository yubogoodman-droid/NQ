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

## 幣安 15 分 K 同時跌破 99/120/200 做空

一根 15 分 K **從 MA99/120/200 之上一次打穿到三條之下**，且 **MA7 < MA14 < MA25 空頭排列**，進場做空。破位 K 需為**放量實心大陰線**（量比 ≥ 3.2x、實體 ≥ 70%、下影線 ≤ 20%、單根風險 ≤ 6.6%），濾掉無量輕觸、探底留長下影線與一步到位的追空。進場前 8 根裡至少 4 根收在長均之上。再加 **1h／4h 確認**：上根已收盤 1h 還在 1h MA99 之上且本 15m 首次打穿 1h MA99；上根已收盤 4h 還在 4h MA25（100h，對齊 1h MA99）之上且本 15m 首次把 4h 短均（7/14/25）全打穿；上根若仍明顯 7>14>25，當成漲勢回檔濾掉。報告每筆上圖 15m、中圖 1h、下圖 4h。

停損在破位 K 高點上方 0.1%；停利 2R；收復 MA25/MA99 或持倉 32 根（8 小時）平倉。預設掃流動 USDT 永續一週。

```bash
python3 examples/binance_15m_ma_break_short.py --pages
python3 examples/binance_15m_ma_break_short.py --pages --days 3
python3 examples/binance_15m_ma_break_short.py --pages --days 30
python3 examples/binance_15m_ma_break_short.py --pages --days 60
python3 examples/binance_15m_ma_break_short.py --pages --days 90
python3 examples/binance_15m_ma_break_short.py --symbol MUBARAKUSDT
```

近三日（2026-09-18 → 09-21，251 檔 USDT 永續，含 1h／4h 確認）：**0 筆**。漏斗 15m 打穿 30 → 空頭排列 4 → 1h 首次打穿 0。100 USDT × 3 倍仍為 **100 USDT**。MUBARAK 這三天沒訊號。  
近一週（2026-08-28 → 09-04，265 檔，含 1h／4h）：**0 筆**。漏斗 15m 打穿 150 → 空頭排列 30 → 1h 首次打穿 6 → 4h 首次打穿 0。  
近一個月（2026-08-31 → 09-30，287 檔，含 1h／4h）：**2 筆、勝率 0%、單筆加總 −2.17%**（TRUMP −0.49、LITE −1.68）。100 USDT × 3 倍、同時只能一單，約 **94 USDT**。  
近兩個月（2026-06-30 → 08-29，241 檔，含 1h／4h）：**6 筆、勝率 50%、單筆加總 −3.0%**。100 USDT × 3 倍、同時只能一單，約 **89 USDT**。  
近三個月（2026-08-06 → 11-04，253 檔，優化後含 1h／4h）：**34 筆、勝率 64.7%（22 勝 12 負）、單筆加總 +43.98%、平均 +1.29%**。100 USDT × 3 倍、同時只能一單（做 26 筆、略過 8 筆），滾到 **210.55 USDT（+110.55）**。截圖標的 **MUBARAK 08-25 16:00（+12.14%）** 保留。  
固定月份（2026-11-03 → 12-02 台北，258 檔，同一套優化規則，只回測不下單）：**18 筆、勝率 38.9%（7 勝 11 負）、單筆加總 −6.23%（−0.56R）、平均 −0.35%**。最大單筆虧損 CBRS −3.91%。單筆加總曲線最大回撤 9.49 個百分點。100 USDT × 3 倍、同時只能一單（做 8 筆、略過 10 筆），滾到 **117.85 USDT（+17.85%）**，帳戶最大回撤 6.61%。虧損集中在 11-10 23:30 四檔一起被收回（DOGS／ICP／JTO／SPK，加總 −8.91%）。MUBARAK 這個月 0 筆。  
固定三個月（2026-09-03 → 12-02 台北，335 檔，同一套規則，只回測不下單）：**54 筆、勝率 44.4%（24 勝 30 負）、單筆加總 +2.52%（+3.95R）、平均 +0.05%**。最大單筆虧損仍是 CBRS −3.91%。單筆加總曲線最大回撤 16.04 個百分點（高點 +18.55% 落到結束 +2.52%）。100 USDT × 3 倍、同時只能一單（做 35 筆、略過 19 筆），滾到 **140.41 USDT（+40.41%）**，帳戶最大回撤 14.41%。前兩個月 32 筆、+13.30%；最後一個月在這次流動性名單裡是 22 筆、−10.78%（比早上那份 18 筆多了 STX／IBM／AR／KAS）。MUBARAK 這三個月 0 筆。

三日：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/15m-ma-break-short-9d44/docs/binance-15m-ma-short-3d/view.html  
週報：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/15m-ma-break-short-9d44/docs/binance-15m-ma-short/view.html  
月報：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/15m-ma-break-short-9d44/docs/binance-15m-ma-short-30d/view.html  
兩個月：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/15m-ma-break-short-9d44/docs/binance-15m-ma-short-60d/view.html  
三個月：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/15m-ma-break-short-9d44/docs/binance-15m-ma-short-90d/view.html  
2026-11-03 → 12-02：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/15m-ma-break-short-9d44/docs/binance-15m-ma-short-20261103-1202/view.html  
2026-09-03 → 12-02：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/15m-ma-break-short-9d44/docs/binance-15m-ma-short-20260903-1202/view.html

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
