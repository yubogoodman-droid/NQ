"""台股現股來回成本。純計算，不含下單。"""

from __future__ import annotations

# 法定手續費 0.1425%（買賣各一次）。本研究不假設券商折扣。
COMMISSION = 0.001425
# 證交稅：賣出 0.3%。本策略可跨日，不用當沖 0.15%。
TAX = 0.003
# 成交額前段流動性尚可，單邊滑價 0.10%。
SLIPPAGE = 0.001


def apply_costs(
    entry_raw: float,
    exit_raw: float,
    *,
    commission: float = COMMISSION,
    tax: float = TAX,
    slippage: float = SLIPPAGE,
) -> dict:
    """以收盤／停損／停利價為基準，買進加滑價、賣出減滑價，再扣費稅。"""
    if entry_raw <= 0:
        return {
            "entry_fill": entry_raw,
            "exit_fill": exit_raw,
            "gross_pct": 0.0,
            "net_pct": 0.0,
            "cost_pct": 0.0,
        }
    entry_fill = entry_raw * (1.0 + slippage)
    exit_fill = exit_raw * (1.0 - slippage)
    buy_cash = entry_fill * (1.0 + commission)
    sell_cash = exit_fill * (1.0 - commission - tax)
    gross = exit_raw / entry_raw - 1.0
    net = sell_cash / buy_cash - 1.0
    return {
        "entry_fill": entry_fill,
        "exit_fill": exit_fill,
        "gross_pct": gross,
        "net_pct": net,
        "cost_pct": gross - net,
        "fee_tax_only_pct": (
            (exit_raw * (1.0 - commission - tax)) / (entry_raw * (1.0 + commission)) - 1.0
        ),
    }
