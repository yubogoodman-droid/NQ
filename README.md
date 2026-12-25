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

1 小時圖，對齊 6443 元晶 2026-09-16 那波：收盤從 MA20 上方跌到下方後，在下面待 6～36 根（不准假站上），相對過程中最高 MA20 深度 ≥ 3.5%，且最低點是近 16 根新低；破底與翻上不能同一根，從低點至少彈回 3%，再站回 MA20 這波才算。破底後 36 根內，第一根收盤同時大於 MA5 / MA10 / MA20 / **MA60**、且該根 K 棒收在當根振幅上緣 ≥ **65%** 進場（預設取成交額前 **100**、留超過 35% 長上影的衝高倒貨棒整波放棄）。下面天數放寬是為了 6456 GIS-KY 那種先磨再翻。

回測出場：停損放在破底低，但離進場超過 5% 就改停在進場下方 5%；停利 0.8R；否則 20 根時間停。另外，進場那根加權 `^TWII` 過去 5 根 1h 報酬要 ≥ 0，大盤這一段在跌就不進。

可選 `--relative-strength`：加權近 5 根漲幅達 5% 不追，個股同一段報酬低於加權也不進。以加權第 5 根前和當根的時間對齊個股收盤價，缺基期價就跳過，不追下一根。只改進場篩選，預設仍為原版。`--end` 同時截斷出場、估值與圖表；`--date` 決定固定選股名單，做事前驗證請用區間開始前的交易日。

可選 `--tight-pattern`（型態精選）：自動套用相對強度，再要求盤底有 10～36 根收盤不高於 MA20、訊號當根 MA20 高於前一根、收盤位置 ≥ 90%、陽線實體 ≥ 振幅的 1/3。無振幅或不符就放棄該波，不換下一根，出場不變。跟要求均線多頭排列的 `--strict` 是不同選項。

```bash
# 型態精選版；改用 --date 20260902 可用事前已知名單比較
python3 examples/tw_1h_reclaim.py --date 20261202 --start 2026-09-03 --end 2026-12-02 --range 1y --tight-pattern --embed --html /tmp/reclaim-tight/index.html

# 相對強度版；拿掉 --relative-strength 即可重跑同名單原版
python3 examples/tw_1h_reclaim.py --date 20261202 --start 2026-09-03 --end 2026-12-02 --range 1y --relative-strength --embed --html /tmp/reclaim-rs/index.html

# 成交額前 100、近一週
python3 examples/tw_1h_reclaim.py --days 7 --range 2mo --html docs/tw-1h-reclaim-7d/index.html

# 成交額前 100、近一個月；預設元晶型、股價 1000 以上刪掉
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

2026-10-17 → 10-30 逐步優化：
1. 原始（2R、停在破底）：137 筆、勝率 17.5%、平均 −3.83%。
2. 出場改 1R、停損最多 4%：137 筆、勝率 37.2%、平均 −0.97%。
3. 再加加權過去 5 根 1h 報酬 ≥ 0：111 筆、勝率 38.7%、平均 −0.84%。
4. 再要求進場收盤 > MA60（紫線，排除壓在季線級均線下的死貓跳）：**52 筆、勝率 55.8%、平均 +0.39%、中位數 +2.67%**（停利 26、停損 21、時間 5），同時 5–8 月（649 筆 +0.93%）、8/26–9/24（207 筆 +1.06%）、9/29–10/16（64 筆 +0.14%）四段全部正期望。預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20261017-1030-ma60/view.html
5. 勝率強化版（2026-11-12 全 6 個月驗證：成交額前 100 + 突破 K 收在當根振幅 ≥ 65% 不留長上影 + 停損最多 5% / 停利 0.8R）：全 6 個月 **388 筆、已平勝率 67.3%（全體 66.8%）、平均 +1.00%**；2026-10-30 → 11-12 **31 筆、已平勝率 80.0%（全體 71.0%）、平均 +1.44%**（停利 20、停損 5、未平 6）。預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20261030-1112/view.html
6. 同一套規則回測 2026-11-18 → 12-02（11 個交易日、成交額前 100、股價 < 1000）：**61 筆、已平勝率 78.6%（全體 77.0%）、平均 +2.01%、中位數 +4.00%**（停利 44、停損 11、時間 1、未平 5）。未扣手續費與交易稅。預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20261118-1202/view.html
7. 2026-11-03 → 12-02（22 個交易日、同一套規則）：**89 筆、已平勝率 72.6%（全體 71.9%）、總報酬 +133.73%（各筆相加）、總 R +27.08、平均 +1.50%／+0.30R**。依出場時間累加的最大回撤 16.69R，主要出在 11/12 與 11/24 兩叢停損。預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20261103-1202/view.html
8. 同一套規則延長到 2026-09-03 → 12-02（K 線截到 12/02 收盤）：**172 筆、已平勝率 69.5%、總報酬 +208.56%（各筆相加）、總 R +42.03、平均 +1.21%／+0.24R**，最大回撤仍是 11/25 的 16.69R。9 月 +16.19R，10 月 −1.01R，11 月以後和一個月報告同一批交易。預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20260903-1202/view.html

9. [相對強度版比較與 K 線](https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20260903-1202-rs/view.html) · [逐筆篩選清單](docs/tw-1h-reclaim-20260903-1202-rs/trades.csv) · [各區間名單、缺 K 與統計](docs/tw-1h-reclaim-20260903-1202-rs/comparison.json)。原三個月固定 12/02 名單，172 → 151 筆，已平勝率 69.5% → 75.2%，總 R +42.03 → +51.82，最大回撤 16.69R → 7.20R。這是事後選股；改用 9/02 名單，總 R +28.51 → +34.91。較早區間 6/01～9/02 用 5/29 名單，總 R +40.51 → +40.13。保留驗證 12/03～12/11 用 12/02 名單，兩版皆 10 停損、1 未平，−10.47R，故不取代預設。各段獨立；未扣成本，每筆初始風險 1R，依同根出場或期末估值合計後計回撤，不是帳戶淨值。另列同根進場均分 1R 的試算，不影響勝率。

10. [型態精選版比較與逐筆 K 線](https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20260903-1202-tight/view.html) · [逐筆與剔除原因](docs/tw-1h-reclaim-20260903-1202-tight/trades.csv) · [五組回測與缺 K](docs/tw-1h-reclaim-20260903-1202-tight/comparison.json)。原三個月相對強度版 → 精選版：151 → 47 筆，已平勝率 75.2% → 83.0%，每筆 +0.34R → +0.49R，最大回撤 7.20R → 1.00R，但總 R +51.82 → +23.20。這是事後選股、調參結果；改用 9/02 名單，精選版 44 筆、已平勝率 79.1%、+18.54R。固定規則後另驗證 2/02～5/29，精選版 64 筆、73.4%、+21.49R。原名單有 30 筆精選訊號較前一有資料交易日末根漲至少 9.5%，可能無法成交；排除後剩 17 筆、76.5%、+6.40R。未扣費稅及滑價。

月報預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-30d/view.html

## SOXL 1214 一分 K 起跌監看

`examples/watch_soxl_1214.py` 只需 Python 3.10 以上，使用幣安 SOXLUSDT 永續公開行情，不需 API Key。全天監看（不限美股盤前），只在終端機提示，不下單。

```bash
python3 examples/watch_soxl_1214.py --replay 2026-11-04  # 重播台北日期，需幣安已發布的歷史日檔
python3 examples/watch_soxl_1214.py --once               # 只看最新已收盤的一根及等待狀態
python3 examples/watch_soxl_1214.py                      # 預設 15m，每分鐘收盤後檢查，Ctrl+C 結束
python3 examples/watch_soxl_1214.py --filter both        # 同時要求 15 分及 60 分條件
python3 examples/watch_soxl_1214.py --filter raw         # 保留原本的純 1 分 K 訊號
python3 examples/test_watch_soxl_1214.py                 # 離線測試
```

- **預警**：MA7/14/25 最寬差距 ≤ 0.35%，當根最高價觸及或高於三線最高值，收盤低於三線及前 10 根最低價，振幅（高低差／收盤）≥ 0.35%，收在振幅下緣 35%。
- **1 分觸發**：預警後第 1～15 根內，MA7 < MA14 < MA25，收盤跌破前 30 根最低價、收在下緣 35%，量 ≥ 前 20 根均量的 1.8 倍。
- **大週期確認**：`--filter 15m`（預設）要求最近已收盤的 15 分 K 收盤價高於 15 分 MA14，找大週期尚在相對高位、1 分先破底的反轉。`60m` 要求最近已收盤的整點小時 K 振幅（高低差／最低價）> 2%；`both` 兩項都要，`raw` 不過濾。整刻、整點以已收盤分鐘合成，不把未完成的大 K 算進去。預警不變，1 分觸發時顯示「起跌確認」或「過濾」，兩者都解除本次預警。
- **取消／逾期**：先收回三線上方就取消；再次預警重新計時，15 根都沒確認就逾期。只看已收盤的 K，價格與均線用當根收盤，前低、均量不含當根。

例如 2026-11-04（台北時間）19:03 K 預警、19:08 K 取消；19:21 K 收 77.63 再預警，19:31 K 收 77.12、量 2.32 倍，跌破 77.30。K 棒以開盤時間標記，因此到 19:32 才能確認：使用 19:15～19:30 的 15 分收盤 77.43 > MA14 76.99，以及 18:00～19:00 的 60 分振幅 3.74%，兩項均通過。

### SOXL 1214 多週期回測

將兩個腳本放在同一目錄。日期均為台北訊號 K 日期（含起訖），預設 2026-07-12～12-11。各模式獨立模擬，確認後下一根開盤做空，持有 30 分鐘，不重疊、不設停損停利，扣來回 0.08%，不含滑價與資金費率；加總非複利或帳戶報酬。

```bash
python3 examples/backtest_soxl_1214.py --split 2026-10-12
python3 examples/backtest_soxl_1214.py --exclude 2026-11-04
python3 examples/backtest_soxl_1214.py --start 2026-05-17 --end 2026-07-11
```

| 濾網 | 五個月勝／筆 | 勝率 | 平均淨報酬 | 逐筆加總 | 獲利因子 | 10/12～12/11 勝／筆 |
|---|---:|---:|---:|---:|---:|---:|
| raw | 62/128 | 48.44% | +0.177% | +22.68% | 1.36 | 36/68 |
| 15m | 31/49 | 63.27% | +0.559% | +27.38% | 2.98 | 19/29 |
| 60m | 35/66 | 53.03% | +0.327% | +21.55% | 1.52 | 25/47 |
| both | 19/28 | 67.86% | +0.738% | +20.66% | 3.15 | 14/19 |

先以 7/12～10/11 比較多個候選條件，並參照已知的 11/4 案例；後兩個月不是完全盲測。排除 11/4，五個月 `15m` 為 30/48、`both` 為 18/27。四種模式五個月最差單筆均為 -4.41%。另用未參與選條件的 5/17～7/11 檢查，`raw` 17/44、平均 -0.179%，`15m` 12/29、平均 -0.229%，`both` 5/17、平均 -0.493%。不同期間結果差異大，嚴格模式交易更少，不代表風險更低。

## 幣安黏帶三幕 Telegram（活盤優化版）

1 分鐘圖：圓 U 吻上 MA99/120/200 黏帶後放量離開。預設啟用**零未來函數優化濾網**，推播時附上 K 線圖、過高觸價進場價與圓底停損價：
- 離開 K 收在當根振幅上緣 ≥ 70%（不留長上影倒貨）且收過吻後高點
- 前 2 小時高低跌幅 ≥ 1.2%（排除死魚橫盤）、MA200 斜率開始拐頭向上、量能 `1.8x–6.0x`（排除極端爆量針）
- 大盤 `BTCUSDT` 1m 收盤在 `MA25` 之上
- 執行：離開後 4 分鐘內突破離開 K 高點觸價進場（先跌破黏帶則取消），停損守圓底 40 根低點（上限 1.6%），不設緊停利、抱滿 60 分鐘收盤出場。

跨兩段共 51 天驗證（已扣 0.08% 來回手續費、同根 K 先判停損）：
- 原始離開（30m 無停損）：8/15–9/05 樣本外 182 筆平均 `-0.006%`（PF `0.98`）、10/15–11/14 近一個月 199 筆平均 `+0.067%`。
- 優化過高進 + 圓底停損 + 60m：8/15–9/05 樣本外 **42 筆、平均 `+0.304%`、PF `2.03`**；10/15–11/14 近一個月 **53 筆、平均 `+0.317%`、PF `2.08`**（51 天合計 **95 筆、平均 `+0.311%`、PF `2.06`、累計 `+29.55%`**）。

在 `examples/watch_binance_ribbon.py` 最上面填：

```
TELEGRAM_BOT_TOKEN = "..."
TELEGRAM_CHAT_ID = "..."
```

```bash
python3 examples/watch_binance_ribbon.py --test         # 先測通不通
python3 examples/watch_binance_ribbon.py                # 每根 1m 收盤掃一次（預設優化版）
python3 examples/watch_binance_ribbon.py --raw          # 舊版未過濾離開全推
python3 examples/watch_binance_ribbon.py --backtest 7   # 回測近 7 天（原始 vs 優化版）
python3 examples/test_watch_binance_ribbon.py           # 離線單元測試
```

## 幣安 15 分 K：7/14/25 空頭排列，同時跌破 MA99/120 做空

15 分收盤時 **MA7 < MA14 < MA25**，且前一根收盤仍在 **MA99 與 MA120** 之上、這一根收盤同時落到兩條之下，做空。進場價＝訊號收盤。均線用 SMA。

回測出場（原規則沒寫出場）：停損＝訊號 K 高點上方 0.1%，停利 2R，最多 32 根（8 小時）。同一檔持倉中不重複進。

```bash
python3 examples/test_binance_15m_ma99120_short.py
python3 examples/binance_15m_ma99120_short.py --days 7 --pages
python3 examples/binance_15m_ma99120_short.py --symbol CLOUSDT --days 7
```

近一週（2026-12-18 23:00 → 12-25 23:00 台北，219 檔 USDT 永續，成交額 ≥ 500 萬並納入 CLO）：**343 筆、勝率 25.9%、平均 −0.47%、中位數 −0.67%、加總 −162.71%**（停損 228、2R 50、時間 42、未平估值 23）。扣來回 0.08% 後平均 −0.55%。進場後 8 小時平均仍是 −0.66%。截圖標的 CLO 這週 1 筆：12-20 12:00 空，8 小時時間停 **+0.40%**。報告：`docs/binance-15m-ma99120-short-7d/index.html`。未計資金費與滑價。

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
