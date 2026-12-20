# 台股 1h 破底翻（原版寬鬆）回測研究

本目錄只做歷史訊號回測與統計，**不含自動下單、不含 Telegram 推播**。

原版規則對齊任務附件 `tw_1h_reclaim.py` / `watch_tw_1h_reclaim.py` 的寬鬆版，不是 repo 後來改過的「元晶型」。

## 重跑

```bash
pip install -r requirements.txt
python3 research/tw-1h-reclaim/test_original.py
python3 research/tw-1h-reclaim/download_data.py
python3 research/tw-1h-reclaim/run_research.py
python3 research/tw-1h-reclaim/followup.py
python3 research/tw-1h-reclaim/write_report.py
```

資料快取在 `research/tw-1h-reclaim/cache/`（不進 git）。報告與圖在 `docs/tw-1h-reclaim-backtest/REPORT.md`。

## 資料

- 1h K：Yahoo Finance `interval=60m`、`includePrePost=false`，再套 09:00–13:30。
- 股票池：證交所 MI_INDEX + 櫃買日行情，成交額排序；股價 ≥ 1000 剔除後取前 100。
- 主樣本用 **2023-12-14**（資料起點前）的事前名單，避免用期末熱門股回看。

## 成本

- 手續費 0.1425%（買賣各一次，法定費率）
- 證交稅 0.3%（賣出；策略可跨日，不用當沖稅率）
- 滑價 0.10%（買賣各一次）
