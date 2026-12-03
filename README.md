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

## 幣安 15m 從 MA200 爆量擴張

基準是你那張 ETH 15m：**09-03 22:45 那根長陽要進**（收 2488，離 200 約 +3.45%），下一根 23:00 開盤做多。不是 21:30 那根較早的緩推。

1. **記號**：近 4 小時（16 根）裡**至少 6 根**收在 MA200 的 1% 內盤過，長均線 MA99/120/200 帶寬 ≤1.8%，前一根 ATR20 介於 0.35%–1.2%（擋掉幾乎不動的黃金／白銀）且**前一根收陽緩推**（擋掉大黑洗盤後的反抽吞噬）；然後一根放量長陽——實體 ≥0.7%、振幅 ≥2.5×ATR、量比 ≥2.5× 且 **≥ 近 24 根（6 小時）最大量 1.2×**（真正創天量而非餘波）、收在棒子上方 78%、創 20 根新高、MA7>MA14>MA25。起跑開盤離 MA200 ≤2.5%，收盤離 200 最多 5%（蓋得住 ETH +3.45%、GTC +4.84%、IRYS +4.13%、PIPPIN +1.64%）。
2. **進場與大盤濾網**：擴張棒收完，下一根開盤做多。同一檔 8 小時只算一次。同一根 15m 若有 20 檔以上一起出現，當成大盤一起爆，整批不進，之後 3 小時的跟風也不進（ETH 09-03 22:45 那晚低於門檻，仍會進）。另加 **BTC 大盤濾網**：記號當下 BTCUSDT 15m MA200 近 4 小時（16 根）斜率 ≥ −0.10%，且 BTC 收盤離自家 MA200 ≥ −1.0%，擋掉 BTC 空頭加速段的逆勢假突破。
3. **出場**：收盤跌破 MA200，或 4 小時到期。

```bash
python3 examples/scan_binance_15m_expansion.py --verify   # ETH 22:45 / GTC 11:00 必須 PASS
python3 examples/scan_binance_15m_expansion.py --once
python3 examples/scan_binance_15m_expansion.py
```

Telegram 填法與下面黏帶腳本相同。合成測試：`python3 examples/test_scan_binance_15m_expansion.py`

| 標的 | 記號 | 進場 |
|---|---|---|
| ETH | 09-03 22:45（+3.45%，實體 +1.32%） | 09-03 23:00 |
| GTC | 10-17 11:00（+4.84%，實體 +3.71%） | 10-17 11:15（+19.60%） |

近一週回測：

```bash
python3 examples/scan_binance_15m_expansion.py --backtest --days 7 --pages
```

近一週（2026-11-16 21:48 → 11-23 21:48，243 檔，BTC 濾網＋緩推起爆精選）：**7 筆、勝率 42.9%、等權合計 +82.3%、均筆 +11.76%**（扣掉 PIPPIN 仍為 +4.6%；1h／2h 前瞻勝率皆為 71.4%；未扣手續費／資金費）。跨五段歷史區間（8 月底～11 月底共 5 窗）合計為 **145 筆 / 勝率 56.6% / 均筆 +1.66% / 中位數 +0.64% / +240.5%**（5 個區間全正）。

近 7 天看圖：
https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/binance-15m-expansion-c066/docs/binance/expansion-15m-7d/view.html

一個月（2026-11-03 00:00 → 12-02 23:59 台北時間，訊號在這段內；12/02 晚進的三筆抱滿 4 小時、出場落到 12/03 凌晨。259 檔為回測當下 24h 成交額 ≥ 500 萬的永續）：**31 筆、勝率 35.5%、等權合計 +65.7%、總 R +42.58、均筆 +2.12%、最大單筆虧損 −4.90%（ORCL）、等權累計最大回撤 13.69 個百分點**。扣掉 PIPPIN +77.72% 後其餘 30 筆合計約 −12%。未扣手續費／資金費。

一個月看圖（每筆 15m，黃菱形＝記號、綠三角＝進場、×＝出場）：
https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/binance-15m-expansion-c066/docs/binance/expansion-15m-20261103-1202/index.html

三個月（2026-09-03 00:00 → 12-02 23:59 台北時間，同一套規則。335 檔為這次回測當下 24h 成交額 ≥ 500 萬的永續，和早上一個月那次的 259 檔不是同一張名單）：**310 筆、勝率 42.3%、等權合計 +177.7%、總 R +128.48、均筆 +0.57%、最大單筆虧損 −4.90%（ORCL）、等權累計最大回撤 42.91 個百分點**（10/29 高點 +133.2 回到 11/18 的 +90.2）。9 月 +44.4%、10 月 +81.2%、11 月 +54.5%（扣掉 PIPPIN 為 −23.2%）、12/01–12/02 −2.4%。扣掉 PIPPIN 後三個月仍約 +97.7%。未扣手續費／資金費。

三個月看圖：
https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/binance-15m-expansion-c066/docs/binance/expansion-15m-20260903-1202/index.html

先前兩週（2026-10-17 → 10-30，272 檔，舊版未加 BTC 濾網）：138 筆、勝率 52.2%、等權合計 +115.2%、均筆 +0.84%、中位數 +0.13%。

先看圖（10-17 → 10-30）：
https://htmlpreview.github.io/?https://raw.githubusercontent.com/yubogoodman-droid/NQ/cursor/binance-15m-expansion-c066/docs/binance/expansion-15m-20261017-1030/index.html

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
