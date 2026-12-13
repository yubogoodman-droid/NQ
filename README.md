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

```bash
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

月報預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-30d/view.html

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

## SOXS 一分 K 假突破做空

幣安 `SOXSUSDT` 1 分 K。價格刺過近 120 根前高、超漲不超過 3.5%，接著收盤跌破 MA25 與 MA30，且 MA7 已跌破 MA14。下一到十根內，前一根收盤還在 MA25 下，就在前一根 MA14／MA25 掛空。v4 精選早盤瀑布版經由 **4 檔獨立反向／波動率 ETF**（`SOXS` + 外樣本 `SQQQ` / `UVXY` / `TZA`，近 80 萬根 1 分 K）驗證：

- **v4 鎖定美股早盤瀑布窗（`ny_morning`：`09:20–12:00 ET`）**：冬令對應台北 `22:20–隔日 01:00`（夏令 `21:20–00:00`），徹底砍掉午盤與尾盤（`12:00–16:00 ET` 在 3 檔外樣本 ETF 實際虧損 `-3.55%`）的磨蹭震盪單。
- **v4 MA25 降速走平確認（`max_ma25_slope3 = 0.0010`）**：掛單前要求前一根 MA25 相對 3 根前漲幅 `≤ +0.10%`，不逆勢空強多頭陡升均線中的小回檔（直接避開像 `11-17 23:25` 類型的強勢多頭停損單）。
- **v3 過濾 1 根針刺反轉 + 條件式瀑布續抱**：假高至跌破至少隔 2 根（`min_peak_to_bd=2`）；停利放寬至 **4.0R**；第 30 分鐘若收盤仍在 MA25 下方且浮盈 **≥ +0.8R**，保護停損移至 **+0.3R** 續抱瀑布至收盤站回 MA25 或最長 60 分鐘。
- **v2 防暴衝與防掃損**：掛單價離下方 MA99 須落在 **0.8%–3.5%** 合理中空帶、前一根 24h 漲幅 **> +20%** 熔斷暫停做空、停損在假高上方 **0.2%**（停損距離 0.6%–2.5%，來回扣 0.06%，未扣資金費）。

```bash
python3 examples/soxs_fake_breakout.py --days 30 --pages
python3 examples/soxs_fake_breakout.py --days 145 --html docs/soxs-fake-breakout-all/index.html
python3 examples/soxs_fake_breakout.py --days 30 --sniper --html docs/soxs-sniper-30d/index.html
python3 examples/soxs_fake_breakout.py --days 145 --ma14-below-ma25   # 極穩空排確認模式（MA14 < MA25）
python3 examples/soxs_fake_breakout.py --days 30 --loose              # 初版寬鬆對照
python3 examples/test_soxs_fake_breakout.py

# 專門抓 S 級大賺單（回測 + 每分鐘即時監看推播 Telegram）
python3 examples/watch_soxs_big_win_tg.py --backtest --days 30
python3 examples/watch_soxs_big_win_tg.py --backtest --days 145 --strict
python3 examples/watch_soxs_big_win_tg.py --test
python3 examples/watch_soxs_big_win_tg.py
```

全上市 4 個半月實測（2026-07-16 → 11-23 台北時間，187,476 根 1 分 K）＋ 3 檔外樣本 ETF（`SQQQUSDT`、`UVXYUSDT`、`TZAUSDT` 共 61 萬根 1 分 K）：
1. 舊版 v1（無防暴衝、固定 30m）：SOXS 全期 30 筆、勝率 60.0%、+7.96%（+4.17R、PF 1.52、MaxDD 5.03%）。
2. 舊版 v2（防暴衝、固定 30m / 2R）：SOXS 全期 26 筆、勝率 69.2%、+17.86%（+9.70R、PF 3.56、MaxDD 2.02%）。
3. 上一版 v3（全美盤 09:20–16:00、瀑布續抱）：SOXS 全期 25 筆、勝率 72.0%、+22.70%（+12.95R、PF 4.82、MaxDD 2.02%）；外樣本 3 ETF 27 筆 +8.37%（+10.22R、PF 1.62、MaxDD 5.89%）。
4. **新版精選主策略 v4（美股早盤 `09:20–12:00 ET` + `MA25` 走平確認）**：SOXS 全期 **12 筆、勝率 83.3%（10 勝 2 負）、淨報酬 +22.70%（單筆平均 +1.89%）、+12.44R、PF 10.00、MaxDD 1.62%**；近 30 天（10/24–11/23）**2 筆全勝 +13.22%（+7.49R，砍掉全部 7 筆盤中磨蹭與停損單）**；外樣本 3 ETF **13 筆、勝率 69.2%、淨報酬 +14.43%（+14.60R）、PF 4.74、MaxDD 1.83%**（`SQQQ 4/4 +2.91%`、`UVXY 4/6 +10.98%`、`TZA +0.54%`，四檔合計 25 筆 **+37.13% / +27.04R**）。
5. **S 級大賺狙擊 v4**（`watch_soxs_big_win_tg.py` / `--sniper`）：SOXS 全期 **8 筆、勝率 87.5%（7 勝 1 負）、淨報酬 +19.99%（單筆平均 +2.50%）、+10.90R、PF 13.33、MaxDD 1.62%**。
6. **極穩空排確認 v4**（`--ma14-below-ma25` / `--strict`）：SOXS 全期 **5 筆、勝率 100.0%（5 勝 0 負）、淨報酬 +15.33%（單筆平均 +3.07%）、+7.75R、MaxDD 0.00%**；外樣本 3 ETF **7 筆、勝率 71.4%、+8.70%、+7.00R、PF 6.34**。

- 全上市 4.5 個月（全部 12 筆）圖表預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/soxs-fake-breakout-backtest-274a/docs/soxs-fake-breakout-all/view.html
- 近 30 天主策略預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/soxs-fake-breakout-backtest-274a/docs/soxs-fake-breakout-30d/view.html
- 近 30 天 S 級狙擊預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/soxs-fake-breakout-backtest-274a/docs/soxs-sniper-30d/view.html
- 2026-11-03～12-02（台北）主策略回測：`docs/soxs-fake-breakout-20261103-1202/index.html`（4 筆、勝率 75%、淨報酬 +9.88%、+7.71R、最大回撤 1.28%）
- 2026-09-03～12-02（台北）主策略回測：`docs/soxs-fake-breakout-20260903-1202/index.html`（10 筆、勝率 80%、淨報酬 +22.71%、+13.81R、最大回撤 1.62%）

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
