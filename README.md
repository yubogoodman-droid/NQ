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

回測出場：停損放在破底低，但離進場超過 4% 就改停在進場下方 4%；停利 1R；否則 20 根時間停。進場條件沒改。2R、停損掛在很遠的破底，在 2026-10 這種回檔週會把單筆虧損放大到 10% 以上，而且 2R 幾乎打不到。

```bash
# 成交額前 200、近一週
python3 examples/tw_1h_reclaim.py --days 7 --range 2mo --html docs/tw-1h-reclaim-7d/index.html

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

近一週（2026-10-21 → 10-27、成交額前 200、股價 < 1000）：**66 筆**，已平 26 筆（2R 3、停損 23），未平 40。週報：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-7d/view.html

2026-10-17 → 10-30 同一 137 筆，只改出場（停利 1R、停損最多離進場 4%）：勝率 **37.2%**、平均 **−0.97%**（原本 2R、停在破底是 17.5%、−3.83%）。用 10/30 成交額前 200 回看 8/26–9/24，平均從 +1.62% 降到 +0.99%，仍是正的。這兩週還是小虧，大贏的單（例如濱川 +16%）會被停利截成 +4%，GIS-KY 那種先洗再走會在 −4% 出場。預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20261017-1030-opt/view.html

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

## SOXS 起跌放空（5 分結構，1 分進場）

5 分圖定極點、較低高點和頸線：極點本身需創過去 4 小時（48 根 5 分）新高且比 4 小時最低點至少高 2.5%（濾掉窄幅橫盤與半山腰假頂）；舊極點超過 6 小時（72 根 5 分）沒走出次高就自動放掉重抓，極點回檔頸線至少 0.6%，且從極點到跌破進場必須在 20 根 5 分 K（100 分鐘）內完成（高檔橫盤太久不做）。進場是之後第一根同時跌破頸線、收在 1 分 MA25 下（且離 1 分 MA25 乖離不超過 0.75%，急殺過深不追）、量能回到前 10 根均量、收盤還在四小時高點 2% 以內的 1 分收盤；量能不夠時允許一次拉回 MA7–MA25 並收黑（`close < open`）掉回均線與頸線下方。停損一律放在 5 分較低高點（停損距離至少 0.65%，避免過窄停損放大張數與手續費）；順向浮盈達 0.85R 時，停損自動下移鎖住 +0.15R；最長持有 180 根 1 分 K（3 小時）。

規則在 `rollover/RULES.md`。抓幣安永續、或離線看 54.85 那段會不會進：

```bash
python3 examples/soxs_rollover.py --demo
python3 examples/soxs_rollover.py --symbol SOXSUSDT --risk 100
python3 examples/soxs_rollover.py --watch
python3 examples/soxs_rollover.py --backtest --days 30 --risk 100
python3 examples/soxs_rollover.py --backtest --days 90 --risk 100
python3 examples/soxs_rollover.py --backtest --start 2026-11-03 --end 2026-12-02 --risk 100
python3 examples/soxs_rollover.py --backtest --start 2026-09-03 --end 2026-12-02 --risk 100
python3 examples/soxs_rollover.py --backtest --start 2026-11-26 --end 2026-12-26 --risk 100
```

近 30 天（2026-10-28 → 11-27，台北時間）：**9 筆、勝率 88.9%、合計 +5.60R**。每筆風險 100 USDT、單邊費率 0.05% 之後，毛損益 **+558 USDT**、手續費 **82 USDT**、淨損益 **+476 USDT**（最大回撤 -105 USDT）。每筆 5 分 K 在 `docs/soxs-rollover-30d/index.html`，手機直接開：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/soxs-rollover-short-e039/docs/soxs-rollover-30d/view.html 。

近 90 天（2026-08-29 → 11-27，台北時間）：**32 筆、勝率 75.0%、合計 +14.76R**。同樣預算與費率，毛損益 **+1,473 USDT**、手續費 **325 USDT**、淨損益 **+1,148 USDT**（最大回撤 -222 USDT）。圖在 `docs/soxs-rollover-90d/index.html`，手機直接開：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/soxs-rollover-short-e039/docs/soxs-rollover-90d/view.html 。

2026-11-03 至 2026-12-02（台北時間，幣安已收盤 K 涵蓋整段）：**5 筆、勝率 80.0%、合計 +3.65R**。同樣預算與費率，毛損益 **+363 USDT**、手續費 **42 USDT**、淨損益 **+321 USDT**，平均每筆 **+64 USDT**，最大單筆虧損 **-105 USDT**，最大回撤 **-105 USDT**。5 筆都在美股現貨休市。圖在 `docs/soxs-rollover-20261103-20261202/index.html`，手機直接開：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/soxs-rollover-short-e039/docs/soxs-rollover-20261103-20261202/view.html 。

2026-09-03 至 2026-12-02（同一套規則，台北時間，幣安已收盤 K 涵蓋整段）：**33 筆、勝率 75.8%、合計 +17.61R**。毛損益 **+1,757 USDT**、手續費 **330 USDT**、淨損益 **+1,427 USDT**，平均每筆 **+43 USDT**，最大單筆虧損 **-113 USDT**，最大回撤 **-222 USDT**。其中 11-03 至 12-02 的 5 筆與上面一個月完全相同。圖在 `docs/soxs-rollover-20260903-20261202/index.html`，手機直接開：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/soxs-rollover-short-e039/docs/soxs-rollover-20260903-20261202/view.html 。

2026-11-26 至 2026-12-26（台北時間，資料到 12-26 22:25）：**6 筆、勝率 83.3%、合計 +3.80R**。毛損益 **+379 USDT**、手續費 **53 USDT**、淨損益 **+326 USDT**，最大單筆虧損 **-109 USDT**，最大回撤 **-109 USDT**。圖在 `docs/soxs-rollover-20261126-20261226/index.html`，手機直接開：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/soxs-rollover-short-e039/docs/soxs-rollover-20261126-20261226/view.html 。

`--demo` 不打網路。正式掃描抓 5 分和 1 分已收盤 K，最後一根同時跌破頸線、收在 1 分 MA25 下、量能夠，就印進場、停損、目標和張數。已經離開頸線 0.8% 的中段會寫不追。腳本不下單。

合成 5 分和 1 分 K 測試：

```bash
python3 examples/test_rollover_short.py
```

TradingView 用 `pinescript/soxs_rollover_1m.pine`，掛在 1 分圖。

## TradingView

`pinescript/nq_w_bottom_5m.pine` 可直接貼入 TradingView Pine Editor，套用至 NQ1! 或 MNQ1! 五分圖。  
`pinescript/soxs_rollover_1m.pine` 掛在 1 分圖，5 分結構由腳本自己取。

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
