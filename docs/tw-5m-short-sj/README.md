# tw-5m-short-sj 回測

台股 5 分 K 放空策略的歷史回測與樣本內外檢查。只做訊號研究，不下單。

- 報告：[`REPORT.md`](REPORT.md)
- 圖表頁：[`index.html`](index.html)
- 原版規則來源：[`watch_tw_5m_fade.py`](watch_tw_5m_fade.py)

```bash
pip install -r requirements.txt pyarrow
python3 examples/test_tw_5m_short_sj.py
python3 examples/backtest_tw_5m_short_sj.py --run
```

若本機沒有 `docs/tw-5m-short-sj/cache/`，先跑 `--download`。Yahoo 5 分 K 只保留近 60 日，重抓會換成新窗口。
