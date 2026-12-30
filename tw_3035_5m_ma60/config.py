"""研究參數。原版訊號規則對齊 original_watch_3035.py，此檔只放回測假設。"""

from __future__ import annotations

from datetime import time as dtime

CODE = "3035"
NAME = "智原"
SYMBOL = "3035.TW"

SESSION_START = dtime(9, 0)
SESSION_END = dtime(13, 30)  # 不含 13:30；原版 t < 13:30

# Yahoo 5m 最長約 60 日。實際下載後以資料本身起迄為準。
YF_PERIOD = "60d"
YF_INTERVAL = "5m"

# 樣本內／樣本外：以 2026-11-16 為切點（約前 2/3、後 1/3 交易日）
TRAIN_END = "2026-11-13"
TEST_START = "2026-11-16"

# Walk-forward：20 個交易日訓練、10 個交易日測試、步長 10
WF_TRAIN_DAYS = 20
WF_TEST_DAYS = 10
WF_STEP_DAYS = 10

# 成本：預設保守（手續費無折讓 + 1 檔滑價）
FEE_RATE = 0.001425
FEE_DISCOUNT = 1.0
TAX_STOCK = 0.003
TAX_DAYTRADE = 0.0015
TAX_ETF = 0.001
SLIPPAGE_TICKS = 1.0
LOT_SIZE = 1000

# 敏感度
FEE_DISCOUNT_RETAIL = 0.6
SLIPPAGE_TICKS_RETAIL = 0.5

# 還原交易：原版只有進場訊號，出場採「收盤跌破 MA60」作為訊號失效
ORIGINAL_EXIT = "ma60_break"
FILL_MODE = "next_open"  # 訊號收盤後才能成交，下一根開盤

# 同類／對照樣本（泛化，不重新調參）
PEER_IC = [
    ("3035.TW", "智原"),
    ("3443.TW", "創意"),
    ("3661.TW", "世芯-KY"),
    ("2454.TW", "聯發科"),
    ("2379.TW", "瑞昱"),
    ("3034.TW", "聯詠"),
    ("5269.TW", "祥碩"),
    ("3529.TWO", "力旺"),
    ("6531.TW", "愛普*"),
    ("6415.TW", "矽力*-KY"),
]
PEER_HOT = [
    ("2330.TW", "台積電"),
    ("2317.TW", "鴻海"),
    ("2382.TW", "廣達"),
    ("2308.TW", "台達電"),
    ("2303.TW", "聯電"),
    ("3711.TW", "日月光投控"),
    ("3231.TW", "緯創"),
    ("3665.TW", "貿聯-KY"),
    ("0050.TW", "元大台灣50"),
]
INDEX_SYMBOL = "^TWII"

ETF_SYMBOLS = {"0050.TW", "0056.TW", "00878.TW"}
