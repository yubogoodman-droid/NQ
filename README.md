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

## 台股 1 小時 K：5/10/20 多頭排列站上 MA240（智原型）

對齊 3035 智原小時 K：**當下這根**收盤才站上 MA240（至少高出一個跳動點；上一根還沒站上），且 **MA5 > MA10 > MA20**。已經站在 MA240 上面、只是短均才排好的不算。貼線不到 1 檔（例如 2317 鴻海 10/02 收 251.50、MA240 251.49）不算站上。

預設只掃**成交額前 200**，股價達 1000 的剔除、不從第 201 名遞補（固定含智原）。**同一根小時 K 若有 7 檔以上同時站上，這批全部不通知。** GitHub Actions 在台北 10:03 / 11:03 / 12:03 / 13:03 / 13:33 代跑。`--symbols 3035` 只盯智原。

2026-09-03 → 12-23、排名日 12/24 留下 172 檔、+1 日收盤出場：不過濾 266 筆、加總 **-65.5** 個百分點、最大回撤 235.2；拿掉同一根 7 檔以上的群聚後剩 209 筆、加總 **+100.0** 個百分點、最大回撤 84.0。11 月仍是小虧，少掉的是 11/12、11/13、12/04 那幾根一起站上的單。

成交額前 200、股價未達 1000（10/02 留下 **155 檔**，1000 元以上 45 檔剔除、不遞補）。2026-09-03 → 10-02，**當下這根才站上 MA240，且至少 1 檔**：

- **近 7 日 21 筆 / 15 檔**，+1d 勝率 **69%**、平均 **+2.35%**；+3d 平均 **+2.48%**
- **近 30 日 78 筆 / 55 檔**，+1d 勝率 **37%**、平均 **+0.29%**；+3d 平均 **+2.78%**
- 10/02 最後一根：2337 旺宏（鴻海貼線、第 201 名以後的票都已排除）
- 智原本身近 90 日只有 **9/17 09:00、11:00** 兩筆真的從下方站上（+1d +6.11% / +5.23%）

7 日圖：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-stack-ma240-76fc/docs/tw-1h-stack-ma240-7d/view.html  
30 日圖：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-stack-ma240-76fc/docs/tw-1h-stack-ma240-30d/view.html

2026-11-03 → 12-02（排名日 12/02，前 200 剔除股價 ≥1000 後 **171 檔**）。已出場 **77 筆**，+1 日勝率 **42%**、平均 **-0.58%**，各筆報酬加總 **-44.94** 個百分點。最大單筆 3167 大量 11/13 **-20.47%**。12/02 六筆沒有下一交易日，未計。報告：`docs/tw-1h-stack-ma240-1m/index.html`

2026-09-03 → 12-02，同一 171 檔、同一套 +1 日收盤出場。Yahoo 60 分 K 從 2025-12-04 到 2026-12-03，12/02 的 6 筆用 12/03 收盤平倉。已出場 **200 筆**，勝率 **44%**、平均 **-0.11%**，加總 **-21.03** 個百分點。9 月 +27.31 個百分點，10 月 -11.82，11 月 -42.80。最大回撤 170.26 個百分點（10/21 高點到 11/27）。報告：`docs/tw-1h-stack-ma240-3m/index.html`

```bash
# 單元測試（不打網路）
python3 examples/test_tw_1h_stack_ma240.py

# 測 Telegram（憑證放 tg_config.env，勿提交）
python3 examples/tw_1h_stack_ma240.py --test

# 成交額前 200：剛收的那根才站上 MA240
python3 examples/tw_1h_stack_ma240.py --now --dry-run

# 只掃剛收盤的 1～2 根並推播（盤後 / Actions）
python3 examples/tw_1h_stack_ma240.py --dry-run --once
python3 examples/tw_1h_stack_ma240.py --once

# 等到下一根小時 K 收盤再掃
python3 examples/tw_1h_stack_ma240.py

# 近一週 / 近一個月回測
python3 examples/tw_1h_stack_ma240.py scan --days 7 --pages
python3 examples/tw_1h_stack_ma240.py scan --days 30 --pages

# 只盯智原
python3 examples/tw_1h_stack_ma240.py --symbols 3035 --now --dry-run
```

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
