# 台股 1h 均線多排站上 MA60 · 回測研究

純訊號研究，不含自動下單。

## 重跑

```bash
cd research/tw-1h-stack-ma60
python3 test_strategy.py
python3 fetch_all.py --start 2025-01-01 --end 2026-12-18
python3 run_research.py
python3 extra_stats.py
python3 refresh_charts.py
```

`fetch_all.py` 會把每月股票池與 Yahoo 1h K 線快取到 `cache/`（不進 git）。
`run_research.py` 產出 `results/summary.json`、逐筆 CSV 與 `charts/`。
`extra_stats.py` 補上 t 值、bootstrap 與 Walk-Forward 合計。

完整結論見 `docs/tw-1h-stack-ma60-research/REPORT.md`。
