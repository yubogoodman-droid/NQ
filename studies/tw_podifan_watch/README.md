# 台股破底翻（tw-podifan-watch）回測研究

對齊附件 `core.py` 的 60 分 K 與日線紅線形態，做歷史回測、成本後績效、樣本內外優化。

**純訊號分析，不含自動下單。**

## 重現

```bash
pip install -r requirements.txt
python3 studies/tw_podifan_watch/fetch_data.py
python3 studies/tw_podifan_watch/run_study.py
python3 studies/tw_podifan_watch/test_engine.py
```

報告與圖表輸出到 `docs/tw-podifan-watch-backtest/`。

## 資料

- 日線：FinMind `TaiwanStockPrice`
- 60 分 K：Yahoo Finance
- 股票池：證交所 + 櫃買中心，前一個月月底成交金額前 200
- 大盤：Yahoo `^TWII`

下載快取在 `data/tw_podifan_watch/`，不提交 git。
