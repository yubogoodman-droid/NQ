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

## 台股 5 分 K 破底反彈 → 5/10/20 多頭排列通知

對齊力成（6239）那種五分圖：急殺破近期低點後 V 彈，**5MA > 10MA > 20MA 明顯分開、往上張開**才推 Telegram。均線黏在一起、橫盤糾結的不算。

| 條件 | 預設 |
|------|------|
| 週期 | 5 分 K |
| 破底 | 跌破近 48 根（約 4 小時）低點，且自該段高點跌幅 ≥ 2%；**破底那根下方不能有任何均線**（5/10/20/60/120/200/240） |
| 反彈視窗 | 破底後 18 根內要突破，且進場前至少墊 10 根（墊底 10～17 根＝50～85 分鐘）。太短 20MA 還在陡跌，太久算鈍化作廢。`--rebound-bars 24 --min-base-bars 0` 可還原 |
| 通知 | 5/10/20 三條都要看得見、往上張開（MA5−MA10 ≥ 0.15%、MA10−MA20 ≥ 0.12%、MA5−MA20 ≥ 0.30%），MA20 也要上彎；黏帶／糾結不算。09:30 前與 12:55 後（尾盤剩 ≤ 5 根 K）不報。`--skip-after 0` 關掉尾盤限制 |
| 晶技標準 | 對齊晶技 3042 09-23 11:10：破底要在**當天**、**200MA 要畫得出來**，先縮量墊在 20MA 底下（破底後到進場前至少 40% 的 K 收在 20MA 下），**進場根相對墊底段爆量**（≥ 破底後均量 3 倍，且 ≥ 前 20 根均量 2 倍）。立刻拉回站上均線的 V 彈、一路帶量、隔夜洗盤都不算。`--min-entry-vol 0 --min-breakout-vol 0 --min-base-under 0 --no-ma200` 關掉 |
| 量 / 60MA | 破底段爆量 ≥ 2x、反彈段帶量 ≥ 1x、進場價站回 60MA。`--min-climax-vol 0 --min-bounce-vol 0 --no-ma60` 可關 |
| 當日跌幅 | 卡片上寫的「當日高點→破底」也要 ≥ 2%。48 根視窗跨到昨天的慢跌、今早只小跳空的不算急殺 |
| 蓋子 | 進場價上方 0.5% 內有 60/120/200/240 就算蓋子。弱彈不追；當日急殺 ≥ 5% 允許穿蓋（國巨／鼎元那種）。`--min-lid-pct 0` 關掉 |
| 不追 | 進場時離破底低點已彈超過 7% 就不進（台虹 17%、光鼎 9% 那種停損太遠）。`--max-bounce 0` 關掉 |

```bash
# 先看力成近 5 日有沒有這種圖
python3 examples/watch_tw_5m_bounce.py scan --symbols 6239 --range 5d --pages

# 成交額前 80 回看 + 手機版 HTML
python3 examples/watch_tw_5m_bounce.py scan --limit 80 --range 5d --pages

# 只看今天（台北）的訊號，並把力成併進去
python3 examples/watch_tw_5m_bounce.py scan --limit 80 --today --also 6239 --pages

# 近一週 / 近一個月 / 近兩個月（Yahoo 5分K 最長 60d）、700 以上拿掉；套晶技標準
# 近一週要用較長 K 讓 200MA 熱完，再只留這週的進場
python3 examples/watch_tw_5m_bounce.py scan --limit 80 --pool 80 --max-price 700 --range 60d --since 2026-10-16 --also 1815.TWO,3042 --pages
python3 examples/watch_tw_5m_bounce.py scan --limit 80 --pool 80 --max-price 700 --range 60d --since 2026-09-28 --also 1815.TWO,3042 --pages
python3 examples/watch_tw_5m_bounce.py scan --limit 80 --pool 80 --max-price 700 --range 1mo --also 1815.TWO,3042 --pages
python3 examples/watch_tw_5m_bounce.py scan --limit 80 --pool 80 --max-price 700 --range 60d --also 1815.TWO,3042 --pages

# 不要量的門檻，只看均線排列
python3 examples/watch_tw_5m_bounce.py scan --limit 80 --range 5d --min-climax-vol 0 --min-bounce-vol 0 --no-ma60 --pages

# Telegram（憑證放 tg_config.env）
python3 examples/watch_tw_5m_bounce.py alert --test
python3 examples/watch_tw_5m_bounce.py alert --dry-run --once
python3 examples/watch_tw_5m_bounce.py alert
```

盤中每根 5 分 K 收盤掃一次；第一次啟動只記歷史、不洗版。TradingView 單檔可套 `pinescript/tw_5m_bounce_ma_stack.pine`。

近一個月（2026-09-28→10-27）成交額前 80、**700 以上拿掉**、60 日 K 把 200MA 熱完再只留這月進場： **2 筆**、勝率 0%、合計 **−3.3%**。10-01 富喬收盤 −2.9%、10-06 京元電子收盤 −0.3%。09-23 晶技在這個窗口之前。圖庫目前是這一個月。  
近一週（2026-10-16→10-27，交易日 10/16、10/19、10/20、10/21、10/22、10/27）同一套規則是 **0 筆**。10/23、10/26 的 5 分 K Yahoo 沒有。  
近一週 7 日 K 會多出 09-22 南茂（−2.3%）：7 日還沒畫出 120/200/240，破底那根底下看起來是空的；一個月資料這三條長均墊在 99.5 底下，所以不算。  

https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-5m-bounce-alert-c176/docs/tw-5m-bounce/view.html

近兩週（2026-10-17→10-30，只算 09:00–13:30）前 80 檔是 **0 筆**：`docs/tw-5m-bounce-20261017-1030/`。

2026-11-03→12-02（只算 09:00–13:30，Yahoo 60 日 K 實際涵蓋 09-04→12-02）同一套現行程式、成交額前 80、股價 ≤ 700： **0 筆**。22 個交易日都有 K。

https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-5m-bounce-alert-c176/docs/tw-5m-bounce-20261103-1202/view.html

2026-09-03→12-02 同一套規則：Yahoo 60 日 K 從 **09-07** 才有，09-03、09-04 沒有。有 K 的日子裡 **2 筆、勝率 50%、合計 +7.77%（+1.92R）**。09-23 晶技 2R **+8.10%**、10-06 京元電子收盤 **−0.33%**。11-03 之後仍是 0 筆。最大回撤 0.33 個百分點。未扣手續費與稅。

https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-5m-bounce-alert-c176/docs/tw-5m-bounce-20260903-1202/view.html

優化（2026-08-06→11-03，成交額前 200 池、股價 ≤ 700）：除了「反彈 ≤ 7% 不追」，再加「墊底時間 10～17 根（`min_base_bars=10`、`rebound_bars=18`）」與「12:55 後尾盤不進（`skip_after=12:55`）」，並修正 `simulate()` 當日最後一根進場跨到隔天的 bug。樣本內（08-06→10-16）由 24 筆（勝率 42%、平均 +0.82%）提升到 **12 筆、勝率 58%、平均 +2.49%、中位數 +0.88%、合計 +29.8%**（前段 +1.19% → **+2.81%**、後段 +0.45% → **+1.83%**），近兩週 4 筆小虧（合計 −2.38%）全部濾掉；晶技、信昌電、嘉晶、一詮、友達全部保留。未扣手續費與稅。

https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/tw-5m-bounce-alert-c176/docs/tw-5m-bounce-opt-20261031/view.html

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

10. [型態精選版比較與逐筆 K 線](https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20260903-1202-tight/view.html) · [符合條件的 47 根進場 K](https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-20260903-1202-tight/bars-view.html) · [逐筆與剔除原因](docs/tw-1h-reclaim-20260903-1202-tight/trades.csv) · [五組回測與缺 K](docs/tw-1h-reclaim-20260903-1202-tight/comparison.json)。原三個月相對強度版 → 精選版：151 → 47 筆，已平勝率 75.2% → 83.0%，每筆 +0.34R → +0.49R，最大回撤 7.20R → 1.00R，但總 R +51.82 → +23.20。這是事後選股、調參結果；改用 9/02 名單，精選版 44 筆、已平勝率 79.1%、+18.54R。固定規則後另驗證 2/02～5/29，精選版 64 筆、73.4%、+21.49R。原名單有 30 筆精選訊號較前一有資料交易日末根漲至少 9.5%，可能無法成交；排除後剩 17 筆、76.5%、+6.40R。未扣費稅及滑價。

月報預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-1h-reclaim-30d/view.html

## 台股日線「爆量後量縮回踩五日線 / 空中加油」雙軌策略（乾淨書本長相版）

對齊《社畜的財務自由計畫》p.142–143 Kuk Young G&M 幾何長相（零未來函數、事前選股名單、同日先判停損保守成交），強制加入 **4 項乾淨長相濾網**：爆量日收強勢實體紅 K（漲幅 `≥ 5%`、收振幅 `≥ 65%` 且站上 `MA20`）、整理期間禁止爆出 `≥ 85%` 爆量日出貨巨量、禁止收黑實體 `> 2.5%` 吞噬長黑、且收盤須守在爆量紅 K 實體中值以上（橫盤等粉色五日線追上）。實證顯示決定勝率的核心分水嶺為**爆量日成交額（排除 5,000 萬級冷門一日遊）**：

- **主軌預設 `--preset liquid`（5 億主力回踩五日線）**：爆量 `≥ 4x`、`≥ 2x` 20日均量、**成交額 `≥ 5 億`**；5 日內量縮至 `≤ 35%`、碰上彎 `MA5` 守穩；停損守爆量紅 K 低點（3%～7%），`1.5R / 5d`。
  - 全年事前（2026-01-26～12-24，`20260123` 1,794 檔，全天候）：**20 筆、勝率 55.0%、+7.17R（單筆平均 +1.66% / +0.36R）、最大回撤 4.21R、+5d 平均 +1.96%**（其中量縮 `< 25%` 碰線達 **66.7% 勝率、+0.51R**）。
- **精選焦點 `--preset liquid10`（10 億主流焦點回踩五日線）**：同上但爆量成交額拉高至 **`≥ 10 億`**。
  - 全年事前（全天候）：**10 筆、勝率 60.0%、+5.85R（單筆平均 +2.74% / +0.58R）、最大回撤僅 1.51R、+5d 平均 +2.33%**（其中量縮 `< 25%` 碰線達 **75.0% 勝率、隔日 +1.75%、+0.63R**；對照量縮不足 `≥ 40%` 僅 25% 勝率、−0.41R）。
- **副軌狙擊 `--preset air_refuel`（5 億高姿態空中加油）**：乾淨書本長相 + 爆量 `≥ 6x`、`≥ 5 億` + 5 日內極致量縮 `≤ 25%` 且**完全不碰五日線**（`Low > MA5×1.015`、`Close ≥ MA5×1.055`）。
  - 全年事前（全天候）：**6 筆、勝率 100.0%（6 勝 0 敗）、+7.54R（單筆平均 +8.80% / +1.26R）、最大回撤 0.00R、隔日 +6.48%**。

```bash
# 主軌預設：5 億主力乾淨長相回踩五日線（輸出至 docs/tw-vol-shrink-liquid/）
python3 examples/tw_vol_shrink_ma5.py --preset liquid --date 20260123 --start 2026-01-26 --end 2026-12-24 --grid --pages

# 精選焦點：10 億主流焦點回踩五日線（輸出至 docs/tw-vol-shrink-ma5/）
python3 examples/tw_vol_shrink_ma5.py --preset liquid10 --date 20260123 --start 2026-01-26 --end 2026-12-24 --grid --pages

# 副軌狙擊：5 億高姿態量縮空中加油（輸出至 docs/tw-vol-shrink-air/）
python3 examples/tw_vol_shrink_ma5.py --preset air_refuel --date 20260123 --start 2026-01-26 --end 2026-12-24 --pages

# 離線單元測試（不打網路）
python3 examples/test_tw_vol_shrink_ma5.py
```

- [主軌 `liquid`（5 億主力）全年 20 筆乾淨 K 線預覽](https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-vol-shrink-liquid/view.html) · [hits.json](docs/tw-vol-shrink-liquid/hits.json)
- [精選 `liquid10`（10 億焦點）全年 10 筆 K 線＋二維矩陣預覽](https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-vol-shrink-ma5/view.html) · [hits.json](docs/tw-vol-shrink-ma5/hits.json)
- [副軌 `air_refuel`（5 億空中加油）全年 6 筆全勝 K 線預覽](https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/main/docs/tw-vol-shrink-air/view.html) · [hits.json](docs/tw-vol-shrink-air/hits.json)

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

## 幣安多週期共振：5m 反彈測 MA99/120 遇阻破 MA60 ＋ 15m/1H/4H 順空（SOXS 型）

對齊 **SOXSUSDT 2026-12-17 22:10** 5 分 K 起跌點（零未來函數、大週期僅讀已收盤 K 棒、同根先判停損、已扣來回 0.08% 手續費）：

- **5m 進場結構**：`MA200 > MA120 > MA99 > MA60` 空頭排列，`MA120` 20 根斜率 `≤ -0.30%`、`ATR14 ≥ 0.30%`；近 20 根反彈觸及 `MA99`（`mtf_strict` 須摸 `MA120`）但全程收盤低於 `MA200`，高點距破位 `≥ 2` 根；前一根收盤 `≥ MA60`，本根收陰線同時收破 `MA60 / MA25 / MA30`（風險上限 `6%`）。
- **多週期共振（零未來函數）**：
  - `--preset mtf`（**主力預設**）：5m 起跌 ＋ **已收盤 `1H < 1H MA60`** ＋ 美東 `02:00–13:00 ET`（夏冬令自動對齊，冬令台北 `15:00–02:00` / 夏令 `14:00–01:00`）。
  - `--preset mtf_strict`（**四週期精選**）：上述再加 **5m 摸 `MA120` ＋ `15m MA25 < MA60 < MA120` ＋ `4H < 4H MA25`**。
  - `--preset mtf_all`（**全時段共振**）：`5m + 1H < 1H MA60`，不限美東時段。
  - `--preset mtf_us`（**美股核心盤**）：`5m + 1H < 1H MA60`，美東 `07:00–13:00 ET`（冬令 `20:00–02:00` / 夏令 `19:00–01:00`）。
- **分批出場**：停損設反彈高點上方 `0.1%`（12/17 為 `40.59`），`2R`（`37.44`）先平 50% 並移停損至保本，餘 50% 沿 `5m MA25` 追蹤（最長 72 根 / 6 小時）。12/17 該筆於 `34.21` 追蹤全平，淨賺 **+9.32%（+3.51R）**。

```bash
# 離線單元測試（含零未來函數大週期對齊與夏冬令切換測試）
python3 examples/test_binance_5m_ma120_reject_short.py

# SOXSUSDT 單檔回測 + 五版本比較 + 產出圖文報告
python3 examples/binance_5m_ma120_reject_short.py --symbol SOXSUSDT --days 164 --preset mtf --compare --pages

# 美股/ETF 永續前 25 檔（60 天）多週期共振回測對照
python3 examples/binance_5m_ma120_reject_short.py --universe tradfi --top 25 --days 60 --preset mtf --compare --html docs/binance-5m-tradfi25-short/index.html

# 即時 5 分 K 收盤監看（同時抓 5m/15m/1h/4h 驗證共振，支援 Telegram 推播）
python3 examples/binance_5m_ma120_reject_short.py watch --symbol SOXSUSDT --preset mtf --once
python3 examples/binance_5m_ma120_reject_short.py watch --universe tradfi --top 25 --preset mtf
```

回測對照（均扣 0.08% 來回費，未計資金費與滑價）：
- **SOXSUSDT 近 5.3 個月（2026-07-16 → 12-27）**：`baseline` 61 筆 / 52.5% / +15.7R / PF 2.03 → `mtf_all` 29 筆 / 65.5% / **+22.3R** / 回撤 2.1R / PF 3.56 → **`mtf` 16 筆 / 75.0% / 平均 +3.56% / +17.5R / 回撤 1.4R / PF 6.70**（樣本外 10/30 後 6 筆 83.3%、+12.1R）→ `mtf_us` 10 筆 / 90.0% / +14.4R / 回撤 1.0R / PF 21.47。報告：`docs/binance-5m-soxs-short/index.html`。
- **美股/ETF 永續前 25 檔近 60 天（2026-10-28 → 12-27）**：`baseline` 547 筆 / 45.7% / PF 1.24（回撤 25.1R、樣本外 −1.1R）→ **`mtf` 50 筆 / 60.0% / 平均 +2.29% / +58.1R / 回撤 3.9R / PF 4.42**（樣本外 12/06 後 14 筆 78.6%、+21.7R、PF 10.25）→ **`mtf_strict` 27 筆 / 74.1% / 平均 +3.58% / +46.6R / 回撤 2.2R / PF 8.74**（樣本外 7 筆 100%、+17.0R）。報告：`docs/binance-5m-tradfi25-short/index.html`（`mtf`）、`docs/binance-5m-tradfi25-strict/index.html`（`mtf_strict` 四週期精選，12/29 最新前 25 檔 37 筆 / 62.2% / +39.9R / 回撤 1.5R / PF 4.34）。

## 幣安 5m 均線糾結假突破 → 破帶轉空加速（SOXL 型）

對齊 **SOXLUSDT 2026-12-28 09:05** 5 分 K 起跌點，與上述空頭中繼反彈（SOXS 型）互補，專抓「長均線極度糾結 → 向上假突破誘多 → 貫穿壓盤短均下穿 → 二段破底瀑布」（零未來函數、大週期僅讀已收盤 K 棒、同根先判停損、已扣來回 0.08% 手續費）：

- **5m 進場結構**：`MA60 / MA99 / MA120 / MA200` 長均線帶高度收斂（前段最小帶寬 `≤ 1.0%`、起跌時仍 `≤ 0.85%`）；破帶前 60 根內曾有收盤站上帶上緣且高點衝出 `≥ 0.7%`（假突破誘多，如 12/28 急拉至 `39.30`）；隨後跌破帶下緣並連續壓盤 `4–36` 根不反攻，短均線完整下穿成空排（`MA7 < MA14 < MA25 < MA30 < ribbon_lo`）；本根收強陰線（收盤位於當根振幅下緣 `≤ 35%`）收破整理區最低收盤價、`ATR14 ≥ 0.25%`，並排除美股週末休市時段（週五 17:00 ET ～ 週日 18:00 ET，自動對齊夏冬令）。
- **多週期共振（零未來函數）**：
  - `--preset mtf_1h4h`（**主力預設**）：5m 結構 ＋ 已收盤 `1H < 1H MA60` ＋ `4H < 4H MA25`（對齊 12/28 `SOXLUSDT 09:05 @ 37.64`）。
  - `--preset mtf_15m`（**15m 順勢版**）：5m 結構 ＋ 已收盤 `15m MA25 < 15m MA60`。
  - `--preset mtf_4h`（**4H 順空版**）：5m 結構 ＋ 已收盤 `4H < 4H MA25`。
  - `--preset ribbon_5m`（**純 5m 破帶版**）：不加大週期濾網，僅做 5m 全短均空排 + 排除週末 + 帶上緣停損。
- **停損與分批出場**：停損設在長均線帶上緣上方 `0.1%`（風險 `0.35%–4.5%`，重返長均線帶即失效），`2R` 先平 50% 並移停損至保本，餘 50% 沿 `5m MA25` 追蹤（最長 72 根 / 6 小時）。12/28 該筆進場 `37.64`、停損 `38.52`（`2.33%`），淨賺 **+4.06%（+1.74R）**。

```bash
# 離線單元測試（含零未來函數大週期對齊、週末休市濾網與階段一預警測試）
python3 examples/test_binance_5m_ribbon_fakeout_short.py

# SOXLUSDT 單檔回測 + 五版本比較 + 產出圖文報告
python3 examples/binance_5m_ribbon_fakeout_short.py --symbol SOXLUSDT --days 175 --preset mtf_1h4h --compare --pages

# 即時 5 分 K 收盤監看（含階段一「長黑貫穿全均線帶」預警與正式進場 Telegram 推播）
python3 examples/binance_5m_ribbon_fakeout_short.py watch --symbol SOXLUSDT --preset mtf_1h4h --once
python3 examples/binance_5m_ribbon_fakeout_short.py watch --symbol SOXLUSDT --preset mtf_1h4h
```

回測對照（均扣 0.08% 來回費，未計資金費與滑價）：
- **SOXLUSDT 近 175 天（2026-07-07 → 12-29）**：`baseline` 41 筆 / 41.5% / +6.9R / 回撤 8.4R / PF 1.37 → `mtf_4h` 15 筆 / 46.7% / +4.8R / 回撤 2.2R / PF 1.82 → **`mtf_1h4h` 13 筆 / 53.8% / 平均 +1.32% / +7.1R / 回撤 2.2R / PF 2.55**（樣本外 10/28 後 2 筆 100.0%、+4.2R）。報告：`docs/binance-5m-soxl-fakeout-short/index.html`。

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
