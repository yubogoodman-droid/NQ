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

## HBAR 1h 假突破跌破 MA25 Telegram

對齊 2026-09-29 14:00 那波（箱體後直拉、高點離 MA25 ~23%、隔 12 根陰線剛跌破）：

- 伸 15%～40%，回落 8%～18%，隔 6～18 根
- 相對拉升前箱體再高出 ≥ 22%（HBAR 約 32%）
- 右肩壓制：連 4 根收在 MA14 下、近 2 根連上影都不過 MA14 +0.5%、MA14 已下彎、且 MA7 比 MA14 低 ≥ 1%
- 尖峰到跌破中間沒提前跌破過 MA25，且下方離 MA99 還有 ≥ 7% 空間
- 陰線第一根跌破 MA25（離均線 ≤ 2.5%），MA25 仍上、尖峰放量 ≥ 1.8×、且跌破當根量 ≥ 0.35× 均量（不能無量死魚滑落）
- **雙層停損／出場**：① **盤中硬停損** `min(假突破高點, 進場價 + 12%)`（截斷二次主升浪妖幣爆拉，不等 +17%～+21% 天頂）；② **結構軟停損／動態移動出場**：進場後**連 3 根 1h K 收盤站回 MA14 上方**即出場（與進場「連 4 根收在 MA14 下」對稱；虧損時提早認賠、下跌後順著下壓的 MA14 鎖住獲利），否則 2R 停利或 24h 時間停

同一根 K 不重發。沒填 token 時只印在終端。

```bash
python3 examples/test_watch_hbar_1h_ma25.py
python3 examples/watch_hbar_1h_ma25.py --test
python3 examples/watch_hbar_1h_ma25.py --once --dry-run
python3 examples/watch_hbar_1h_ma25.py                 # 每根 1h 收盤掃 HBAR
python3 examples/watch_hbar_1h_ma25.py --lookback 48 --once   # 把 09-29 那筆也掃出來
python3 examples/watch_hbar_1h_ma25.py --backtest --days 60 --pages
python3 examples/watch_hbar_1h_ma25.py --backtest --universe --days 7 --pages
python3 examples/watch_hbar_1h_ma25.py --backtest --universe --days 30 --pages
python3 examples/watch_hbar_1h_ma25.py --backtest --universe --days 180 --pages
python3 examples/watch_hbar_1h_ma25.py --backtest --universe --days 365 --pages
python3 examples/watch_hbar_1h_ma25.py --backtest --universe --days 730 --pages
```

憑證放 `tg_config.env`，或在 `examples/watch_hbar_1h_ma25.py` 最上面填 `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`。

近 60 天 HBAR（08-01 → 09-30）：只剩 **09-29 14:00** 一筆，時間停 **+11.10%**（08-22 那種 11% 輕觸、2 根就破的已濾掉）。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/hbar-1h-fake-ma25-8c5a/docs/hbar-1h-ma25/view.html

全幣種近 1 週（流動 USDT 永續 282 檔，09-23 → 09-30）：一年版收斂後只留最純的 **HBAR 1 筆**，時間停 **+11.10%**（勝率 100%、停損 0 筆）。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/hbar-1h-fake-ma25-8c5a/docs/binance-1h-fake-ma25-7d/view.html

全幣種近 1 個月（同一套、08-31 23:00 → 09-30 23:00）：**5 筆 / 5 檔**，平均 **+4.52%**，加總 +22.62%，PF **2.59**（IOST 在 −2.19% 就被 MA14 軟停損救出，不必扛到 −13.37%）。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/hbar-1h-fake-ma25-8c5a/docs/binance-1h-fake-ma25-30d/view.html

全幣種近半年（同一套、04-03 23:00 → 09-30 23:00）：**15 筆 / 14 檔**，半年只有 **1 筆硬停損**，勝率 **73.3%**，平均 **+6.06%**，加總 **+90.96%**，PF **5.05**。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/hbar-1h-fake-ma25-8c5a/docs/binance-1h-fake-ma25-180d/view.html

全幣種近 1 年（同一套、2025-09-30 23:00 → 2026-09-30 23:00，掃 282 檔 × 9000 根 1h）：**27 筆 / 25 檔**，整年只有 **2 筆硬停損**（MA14 結構出場 15、時間停 9、2R 1、硬停損 2），勝率 **70.4%**，平均 **+4.40%**，加總 **+118.81%**，PF **4.17**。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/hbar-1h-fake-ma25-8c5a/docs/binance-1h-fake-ma25-365d/view.html

全幣種近 2 年（2024-09-30 23:00 → 2026-09-30 23:00，掃 282 檔 × 17740 根 1h）：換上「12% 硬上限 + 連 3 根收上 MA14」雙層停損後，**44 筆 / 39 檔**，兩年只有 **3 筆硬停損**，勝率 **65.9%**，單筆平均從 +3.79% 升到 **+4.08%**，加總從 +166.96% 升到 **+179.40%**，PF 從 2.72 跳升到 **3.68**，最大單筆虧損壓在 **−12.00%**；純樣本外前一年（2024-10 → 2025-09）平均從 +2.23% 升到 **+3.56%**（PF 從 1.69 升到 **3.05**）；最新兩年（2024-11-14 → 2026-11-14，248 檔 42 筆）平均 **+3.93%**、加總 **+165.07%**、PF **3.33**（3x 滾倉從 $3,620 升至 **$13,528**、最大回撤從 −69.5% 壓低至 **−44.8%**）。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/hbar-1h-fake-ma25-8c5a/docs/binance-1h-fake-ma25-730d/view.html

2026-11-03 00:00 → 12-02 23:59（台北，只回測不下單）：767 檔裡成交額夠的 **256 檔**，**4 筆全空**，勝率 **50%**，加總 **+16.70%**、合計 **+1.39R**，平均 **+4.17%**，最大單筆虧 **−3.51%**（SOXS），損益累加最大回撤 **−5.29%**。HBAR 這段沒有訊號。四筆都在 11 月內平完。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/hbar-1h-fake-ma25-8c5a/docs/binance-1h-fake-ma25-20261103-1202/view.html

2026-09-03 00:00 → 12-02 23:59（台北，同一套規則、只回測不下單）：770 檔裡成交額夠的 **328 檔**，**10 筆全空**，勝率 **60%**，加總 **+44.47%**、合計 **+3.76R**，平均 **+4.45%**，最大單筆虧 **−12.00%**（CFG 硬停損），1 倍複利最大回撤 **−12.00%**。其中 11/03–12/02 那 4 筆與一個月回測相同。

預覽：https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/hbar-1h-fake-ma25-8c5a/docs/binance-1h-fake-ma25-20260903-1202/view.html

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
