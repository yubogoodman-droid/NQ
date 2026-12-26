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
python3 examples/test_watch_tw_1h_reclaim.py
```

### Telegram 監看（只通知、不下單）

把 `examples/tw_1h_reclaim.py` 的同一套 1h 破底翻做成盤中監看：只推 Telegram，**不下單、沒有 Shioaji**。  
規則與回測預設相同（成交額前 200、股價 1000 以上刪掉、6～36 根元晶型）。  
只在台北時間**平日 09:00–13:30** 評估與發送；08:30–09:00 盤前試撮／測試撮合忽略。只用**已收完的 1h K**（09:00 那根要 10:00 才算、13:00 那根 13:30 收完），進行中的蠟燭不會觸發。每個訊號寫入 `output/tw_1h_reclaim_alert_state.json`（gitignored），重啟不會重發。

這個 repo **沒有常駐主機**。GitHub Pages workflow 只部署 `docs/`，不會跑監看、也不會發 Telegram。要收訊請在一台維持台北時區的機器自己跑（本機或 VPS）。

```bash
cp tg_config.env.example tg_config.env   # 勿提交
# TELEGRAM_BOT_TOKEN=（BotFather 給 @Tw6688bot 的 token）
# TELEGRAM_CHAT_ID=1297264584

python3 examples/watch_tw_1h_reclaim.py --dry-run --once   # 不呼叫 Telegram
python3 examples/watch_tw_1h_reclaim.py --test --dry-run   # 只印測試文案
python3 examples/watch_tw_1h_reclaim.py                    # 實盤監看（需要憑證）
# Yahoo 被擋時改單執行緒：
python3 examples/watch_tw_1h_reclaim.py --workers 1 --sleep 0.18
```

第一次在盤中啟動時，**當天已收完、且狀態檔還沒記過的訊號會補推**；更早的歷史只記進狀態、不發。`--dry-run` 成功視同已送，也會寫狀態。

可選大盤濾網（預設關閉）：`--market-filter daily-ma20` 每天抓一次 `^TWII`，只看**前一個完整交易日**的加權日線收盤是否 > 日 MA20（不看當天盤中，無偷看）。不成立時訊號照樣寫進狀態、只印 `market-filter blocked …`，不推播；成立時推播並附上大盤那一行。抓不到或資料不足時不擋（fail-open），訊息會註明「資料不足，未套用」。這條規則是從 [優化報告](docs/tw-1h-reclaim-opt-20261031/index.html) 事後挑出來的，**沒有經過樣本外驗證**，不會改動偵測參數。三個月對照（2026-08-03～10-30）：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-telegram-watcher-935b/docs/tw-1h-reclaim-3m-20260803-1030/view.html

勝率優化（下面待滿 21 根）：訓練 53.8%→61.4%、驗證 41.9%→57.9%，但 10/17～10/30 是 17.1%→16.2%，沒有採用，監看預設不變。https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-telegram-watcher-935b/docs/tw-1h-reclaim-winrate-20261031/view.html

半年（2026-05～10）：前半年挑出「1R + 加權 1h 站上 MA20 + 深度 ≥ 10%」。這半年勝率 51.7%→64.5%、平均 +1.58%→+2.70%，但 9 月、10 月沒有比較好，監看預設不變。https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-telegram-watcher-935b/docs/tw-1h-reclaim-halfyear-202605-1030/view.html

15 分 K 對照 1 小時 K（Yahoo 15m 最多 60 天，2026-08-04～10-30，拿不到半年）：15m 無濾網 1540 筆平均 +0.20%，8–9 月挑出「深度 ≥ 8%」後 317 筆平均 +0.46%（10 月 −0.46%），扣滿額費稅 0.585% 都轉負，不如 1h。https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-telegram-watcher-935b/docs/tw-15m-vs-1h-20260804-1030/view.html

最近一個月（2026-11-03～12-02，原規則、無濾網）：347 筆、勝率 51.0%、各筆相加 +337.9%、合計 +10.02R、平均 +0.97%、最大單筆虧損 −15.0%、依出場累加的最大回撤 −388.5 個百分點。https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-telegram-watcher-935b/docs/tw-1h-reclaim-20261103-1202/view.html

最近三個月（2026-09-03～12-02，同一套原規則，宇宙改用 09-02 成交額）：809 筆、勝率 42.0%、各筆相加 −464.4%、合計 −98.63R、平均 −0.57%、最大單筆虧損 −15.0%、最大回撤 −1043.6 個百分點。虧在 10 月（−108R）。https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-telegram-watcher-935b/docs/tw-1h-reclaim-20260903-1202/view.html

12/03～12/24（原規則、12/02 成交額名單，資料到 12/24，12/25 休市）：287 筆、勝率 41.5%、各筆相加 −98.8%、合計 −32.69R。每一筆 K 線：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-1h-telegram-watcher-935b/docs/tw-1h-reclaim-20261203-1224/view.html

```bash
python3 examples/watch_tw_1h_reclaim.py --dry-run --once --market-filter daily-ma20
```

systemd 範例（把路徑換成你的 clone；憑證用 `EnvironmentFile`，不要寫進 unit 檔）：

```
[Service]
WorkingDirectory=/opt/NQ
EnvironmentFile=/opt/NQ/tg_config.env
ExecStart=/usr/bin/python3 examples/watch_tw_1h_reclaim.py
Restart=always
RestartSec=30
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
