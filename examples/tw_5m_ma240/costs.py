"""台股現股交易成本：手續費、證交稅、升降單位滑價。純計算，不含下單。"""
from __future__ import annotations

# 牌告手續費 0.1425%（買賣各收一次）。實務常見折扣，報告另列 6 折敏感度。
COMMISSION_RATE = 0.001425
COMMISSION_DISCOUNT = 0.60

# 一般股票賣出證交稅 0.3%；現股當沖減半 0.15%（適用至 2027-12-31）。
TAX_OVERNIGHT = 0.003
TAX_DAYTRADE = 0.0015

# 進出各 1 檔滑價。
SLIPPAGE_TICKS = 1


def tick_size(price: float) -> float:
    """上市櫃普通股升降單位。"""
    p = float(price)
    if p < 10:
        return 0.01
    if p < 50:
        return 0.05
    if p < 100:
        return 0.10
    if p < 500:
        return 0.50
    if p < 1000:
        return 1.00
    return 5.00


def apply_slippage(price: float, side: str, ticks: int = SLIPPAGE_TICKS) -> float:
    """side='buy' 往上加檔，side='sell' 往下減檔。"""
    px = float(price)
    step = tick_size(px) * int(ticks)
    if side == "buy":
        return px + step
    if side == "sell":
        return max(px - step, step)
    raise ValueError(side)


def round_trip_net_return(
    entry_raw: float,
    exit_raw: float,
    *,
    daytrade: bool,
    commission_rate: float = COMMISSION_RATE,
    commission_mult: float = 1.0,
    slippage_ticks: int = SLIPPAGE_TICKS,
) -> dict:
    """以 1 股名目本金計算毛／淨報酬。"""
    buy_raw = float(entry_raw)
    sell_raw = float(exit_raw)
    buy_px = apply_slippage(buy_raw, "buy", slippage_ticks) if slippage_ticks else buy_raw
    sell_px = apply_slippage(sell_raw, "sell", slippage_ticks) if slippage_ticks else sell_raw
    fee = commission_rate * commission_mult
    tax = TAX_DAYTRADE if daytrade else TAX_OVERNIGHT
    buy_cash = buy_px * (1.0 + fee)
    sell_cash = sell_px * (1.0 - fee - tax)
    gross = sell_raw / buy_raw - 1.0
    slipped = sell_px / buy_px - 1.0
    net = sell_cash / buy_cash - 1.0
    return {
        "entry_fill": buy_px,
        "exit_fill": sell_px,
        "gross_ret": gross,
        "slipped_ret": slipped,
        "net_ret": net,
        "commission_rate": fee,
        "tax_rate": tax,
        "daytrade": bool(daytrade),
    }
