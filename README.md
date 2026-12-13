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

## SOXSUSDT 永續：1 分與 5 分全均線下方做空

```bash
python3 examples/soxs_ma_breakdown.py --csv output/soxs_trades.csv
python3 examples/soxs_ma_breakdown.py --start 2026-07-18 --end 2026-08-01 --hold 30 --cost-bps 10
python3 examples/test_soxs_ma_breakdown.py  # 離線測試
```

從 [幣安 USDⓈ-M 公開月檔](https://data.binance.vision/?prefix=data/futures/um/monthly/klines/SOXSUSDT/1m/) 下載 1 分 K，月檔尚未發布時改用日檔，快取於 `~/.cache/nq/binance`。起日含、迄日不含，皆為台北時間；須有至少 1,005 分鐘連續暖機資料。

- `1m`、`5m`：各自的收盤價嚴格低於該週期 SMA 7、14、25、30、60、99、120、200。`both` 每分鐘檢查兩者，5 分只用最近已收完的一根。
- 每組只在條件由否轉是時觸發。`+low20` 另要求觸發的 1 分收盤跌破之前 20 根 1 分 K 最低價（不含觸發棒）。
- 次分鐘開盤做空，同組持倉不重疊，固定持有後開盤回補，不設停損停利。進場分鐘零成交則放棄；出場零成交則順延，期末無法平倉不計。按進場名目金額扣來回手續費與滑價合計 0.10%，未計資金費率。`mfe_pct` 為持倉期間最大有利跌幅，不是實現報酬。

2026 年 8～11 月全時段，持有 30 分鐘：

| 觸發 | 筆數 | 扣成本勝率 | 每筆平均淨報酬 | 獲利因子 |
|---|---:|---:|---:|---:|
| 1m | 2,644 | 39.8% | −0.075% | 0.809 |
| 5m | 1,277 | 41.0% | −0.063% | 0.842 |
| both | 1,609 | 40.5% | −0.061% | 0.842 |
| 1m+low20 | 1,078 | 41.2% | −0.049% | 0.885 |
| both+low20 | 498 | 45.0% | +0.033% | 1.089 |

`both` 在 5、15、30、60 分鐘都為負。`both+low20` 只有 30 分鐘為正，拿掉最賺兩筆後每筆平均 −0.007%；另用 7/18～7/31 複驗，56 筆平均 −0.207%。這是比較多組規則後的探索結果，不能當作穩定獲利證據。

### SOXSUSDT 反彈失敗後的長黑破位

```bash
python3 examples/soxs_failed_bounce.py --csv output/soxs_results.csv
python3 examples/soxs_failed_bounce.py --start 2026-11-01 --end 2026-12-11 --cost-bps 10
python3 -m unittest discover -s examples -p 'test_soxs*.py'
```

1. 5 分反彈失敗：最新已收 5 分 K 的前 6 根中曾收上當時的 MA60，最新收回 MA60 下且 MA7 低於上一根。
2. 1 分長黑：收盤跌破前 20 根最低價，黑 K 實體至少是前 20 根平均高低差的 1.5 倍，且收在當根振幅底部 25%。
3. 「長黑破位」收完直接看次分鐘開盤；「續跌確認」多等一根，必須收低於長黑最低價，才看下一分鐘開盤。
4. 停損取破位棒及前 4 根最高價，確認棒不重設停損。以開盤價模擬成交，只接受停損距離 0.4%～1.5%，目標 3 倍停損距離，最多持有 60 分鐘。對照組用原 `both` 觸發，同樣以觸發棒及前 4 根設停損。

各組不疊倉，略過最後 60 分鐘的新倉與零成交進場，時間到無成交順延。開盤跳過停損按較差開盤價，跳過停利只計目標價；無從判斷同棒觸價順序時先停損。`exit_bar` 是成交所在分鐘，不是精確成交秒數。來回成本 0.10%，不計資金費。合計與回撤按固定名目金額累加已平倉損益，非帳戶複利報酬。`drop_60m_pct` 只用於事後評估預警效果：入場起 60 根最低價相對進場價的跌幅，包含提前出場後的行情。

2026/7/18～12/10（台北時間），三組同一出場規則：

| 進場條件 | 筆數 | 一小時內曾跌 ≥2% | 勝率 | 平均淨報酬 | 獲利因子 |
|---|---:|---:|---:|---:|---:|
| 雙週期全破 | 991 | 25.9% | 31.1% | −0.121% | 0.784 |
| 長黑破位 | 177 | 16.9% | 37.3% | −0.084% | 0.822 |
| 續跌確認 | 75 | 9.3% | 38.7% | −0.083% | 0.830 |

10/26 台北時間 19:24 的長黑跌破 52.46，下一根續跌，19:26 以 52.14 模擬做空，停損 52.67，19:53 觸及 50.55，淨 +2.95%。此例參與設計；7～10 月比較過多種濾網，續跌確認組 57 筆平均 +0.004%，固定規則後 11/1～12/10 的 18 筆平均 −0.359%，未支持穩定獲利。

### SOXSUSDT 均線收斂、回抽與移動停利

```bash
python3 examples/soxs_squeeze.py --csv output/soxs_squeeze.csv
python3 examples/soxs_squeeze.py --width-pct 0.25 --cost-bps 15
```

- **收斂**：前 10 根 1 分 K 內，MA7、14、25、60 的帶寬（最高均線／最低均線 − 1）曾不超過 0.30%。觸發時帶寬擴大、MA7 下彎且低於 MA25，並符合 `both+low20`（首次雙週期全破且收破前 20 分鐘低點）。「活躍」另要求觸發棒前 120 分鐘的最高／最低 − 1 至少 2%。
- **進場**：直接版在下一分鐘開盤做空。回抽版忽略前 10 分鐘已出現過的破位，之後 15 分鐘內等高點碰到 MA7、收黑且收在 MA7 下方，次分鐘開盤做空；前 15 分鐘已有回抽訊號就不重複進場。各自以進場前 5 根最高價為停損，沿用上節距離、成本和 60 分鐘限制。
- **出場**：固定 3R 或移動停利。1R 為初始停損距離。移動版不設固定目標，跌滿 2R 後，以進場以來最低價加 1.5R 作為回補線，向上取整到 0.01，只下移。當根先判原停損，收完後的新線從下一根才生效。
- **逐月選擇**：各月獨立結算，最後 60 分鐘不開倉，指標連續。前三個日曆月（含首月）累積資料，第 4 月開始，從上述 8 組候選中只用之前月份、排除進出場落在 2026/10/26 的交易，要求至少 25 筆、平均淨報酬為正，按「平均淨報酬 − 標準誤」選最高分，無候選則空手。`selected=True` 是這個流程實際挑到的交易，不能把不同策略的 CSV 列當成同一帳戶加總。

2026/7/18～12/10（台北時間），來回 0.10%，未計資金費。部分固定策略比較：

| 固定策略 | 筆數 | 一小時內曾跌 ≥2% | 勝率 | 平均淨報酬 | 10/1 起平均 | 10/1 起排除 10/26 |
|---|---:|---:|---:|---:|---:|---:|
| 原續跌確認 3R | 75 | 9.3% | 38.7% | −0.083% | −0.185% | −0.258% |
| 收斂移動 | 119 | 24.4% | 42.0% | +0.036% | +0.014% | −0.036% |
| 活躍收斂 3R | 70 | 31.4% | 37.1% | +0.054% | −0.075% | −0.119% |
| 活躍收斂移動 | 70 | 31.4% | 40.0% | +0.084% | +0.027% | −0.051% |
| 活躍收斂回抽移動 | 52 | 38.5% | 36.5% | −0.055% | −0.324% | −0.324% |

10/26 台北時間，固定「活躍收斂移動」19:30 以 51.90 進場、初始停損 52.21，20:12 以 50.22 回補，扣成本 +3.14%。固定版全期獲利因子 1.17，最大回撤 11.63%，移除最大兩筆獲利後平均 −0.008%。成本提高至 0.20% 時平均 −0.016%。帶寬改 0.20% 雖然全期平均 +0.305%，卻會漏掉這個案例。

**逐月選擇沒有複製固定版成績**：10 月選收斂回抽移動，未進場該案例；11 月選活躍收斂 3R；12 月空手。共 28 筆，平均 −0.513%。固定版是比較過多個條件後的歷史結果，前幾輪也已看過同期間資料，不能視為獨立樣本外績效。

### SOXSUSDT：5 分 K 控方向及回補、1 分 K 抓破位

```bash
python3 examples/soxs_multiframe.py --csv output/soxs_multiframe.csv
python3 examples/soxs_multiframe.py --start 2026-10-01 --end 2026-12-11 --cost-bps 15
```

沿用上節「活躍收斂」直接進場、0.4%～1.5% 風險距離、最長 60 分鐘與按月結算。只用已收線的 5 分 K；每分鐘可沿用最近確定的方向，但均線回補只在新 5 分 K 收完時判斷。

- 「五分下彎」要求 5 分 MA60 低於上一根。另分別測試：前 6 根 5 分 MA7/14/25/60 帶寬曾 ≤1%；MA7 在 MA14 下且差距擴大；反彈失敗（前 6 根曾收上 MA7，最新 MA7 下彎且收在 MA7 和 MA14 下）。三個加條件版本彼此獨立。
- 「轉弱提前」保留 MA60 下彎、反彈失敗、1 分波動與收斂條件，但改成 1 分首次全破並收破前低即觸發，不等 5 分全破。
- 每組對照原移動停利、5 分收回 MA7、5 分收回 MA14。後兩者不掛 3R 或移動停利，保留盤中硬停損，收盤 ≥ 指定均線則在下一分鐘開盤回補，零成交順延。CSV 附進場時最近的 5 分收盤、前後 MA60 及均線出場時的收盤和均線值。每組獨立，不可合併計算資金績效。

2026/7/18～12/10（台北時間），扣來回 0.10%，未計資金費。先以 7～9 月比較，固定主版為「五分下彎 + MA7」，再檢查 10/1 起結果。先前已看過這些行情，後段不是全新盲測。

| 進場 / 回補 | 筆數 | 勝率 | 平均淨報酬 | PF | 最大回撤 | 10/1 起每筆平均 |
|---|---:|---:|---:|---:|---:|---:|
| 上版 / 移動 | 70 | 40.0% | +0.084% | 1.17 | 11.63% | +0.027% |
| 上版 / MA7 | 70 | 40.0% | +0.153% | 1.40 | 8.56% | +0.089% |
| 五分下彎 / MA7 | 64 | 42.2% | +0.211% | 1.56 | 8.51% | +0.107% |
| 五分下彎 / MA14 | 64 | 35.9% | +0.108% | 1.24 | 12.69% | −0.075% |
| 再加反彈失敗 / MA7 | 54 | 42.6% | +0.233% | 1.66 | 6.85% | +0.182% |
| 轉弱提前 / MA7 | 47 | 34.0% | +0.032% | 1.08 | 4.91% | +0.150% |

10/26 台北時間，主版 19:30 以 51.90 做空，5 分 MA60 從 52.674 降至 52.650。未站回 MA7，20:30 時間到以 49.83 回補，淨 +3.89%。全期去掉最佳兩筆仍平均 +0.091%，但 10/1 起 39 筆若排除 10/26 僅平均 +0.007%，成本提高到 0.15% 後變 −0.043%。11/1～12/10 的 25 筆平均 −0.174%，未證實可跨行情穩定獲利。

### SOXSUSDT 四週期：15 分確認位置、1 小時判斷方向

```bash
python3 examples/soxs_multiframe.py --csv output/soxs_four_frames.csv
python3 examples/soxs_multiframe.py --start 2026-10-01 --cost-bps 15
```

在原 18 組上新增 6 種進場條件，各自對照同樣的 3 種回補。主版篩選 CSV 的 `setup=四週期共振`、`cover=MA7`。保留「五分下彎」的 1 分收斂、破前低、1/5 分全破與 5 分 MA60 下彎。觸發時另要求：

- 最近已收 15 分 K 收盤低於該週期 MA7。
- 最近已收 1 小時 MA7 低於前一根小時 MA7，**不要求小時收盤跌破 MA7**。不符合就略過，不等整點補進場。

新增對照：「加15分」「加1小時」各單用上述一個條件；「雙收低」「雙破MA25」分別要求兩個高週期都收在各自 MA7 或 MA25 下方；「過濾強多」要求 15 分收低於 MA25，且排除小時收在 MA7 之上、MA7 同時上升。均線皆從連續 1 分 K 聚合，另取 26 個完整小時暖機。`entry_m15_*`、`entry_h1_*` 可核對進場時可用的數值。

2026/7/18～12/10（台北時間），5 分 MA7 回補、來回成本 0.10%、不計資金費：

| 進場 | 筆數 | 勝率 | 平均淨報酬 | 合計淨報酬 | PF | 最大回撤 | 10/1 起平均 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 五分下彎 | 64 | 42.2% | +0.211% | +13.48% | 1.56 | 8.51% | +0.107% |
| 加15分 | 49 | 44.9% | +0.242% | +11.88% | 1.70 | 7.04% | +0.044% |
| 加1小時 | 56 | 39.3% | +0.216% | +12.11% | 1.55 | 8.55% | +0.092% |
| 四週期共振 | 43 | 44.2% | +0.284% | +12.22% | 1.81 | 7.04% | +0.071% |

10/26 台北時間 19:30，15 分收盤 51.89 < MA7 52.33，當時最新小時 K 於 19:00 收線，MA7 從 52.624 降至 52.590。主版仍以 51.90 進場，20:30 時間到回補 49.83，淨 +3.89%。前段選規則期間 15 筆平均 +0.683%，10/1 起 28 筆排除本例後剩 27 筆平均 −0.071%。過去已看過同一段行情，不能當作獨立驗證。高週期提高歷史每筆平均、減少回撤，但總獲利下降，未能解決 11 月虧損。

手機版：`docs/soxs/index.html`。可選全部或單一週期、切換 36 組規則並查閱每筆進場前的已收線資料。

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
