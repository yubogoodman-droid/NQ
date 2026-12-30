"""台股交易成本：手續費、證交稅（當沖／隔日／ETF）、跳動滑價。"""

from __future__ import annotations

from dataclasses import dataclass

from .config import (
    ETF_SYMBOLS,
    FEE_DISCOUNT,
    FEE_RATE,
    LOT_SIZE,
    SLIPPAGE_TICKS,
    TAX_DAYTRADE,
    TAX_ETF,
    TAX_STOCK,
)


def tw_tick(price: float) -> float:
    p = abs(float(price))
    if p < 10:
        return 0.01
    if p < 50:
        return 0.05
    if p < 100:
        return 0.1
    if p < 500:
        return 0.5
    if p < 1000:
        return 1.0
    return 5.0


def is_etf(symbol: str) -> bool:
    return symbol in ETF_SYMBOLS or symbol.startswith("00")


@dataclass(frozen=True)
class CostModel:
    fee_rate: float = FEE_RATE
    fee_discount: float = FEE_DISCOUNT
    tax_stock: float = TAX_STOCK
    tax_daytrade: float = TAX_DAYTRADE
    tax_etf: float = TAX_ETF
    slippage_ticks: float = SLIPPAGE_TICKS
    lot_size: int = LOT_SIZE
    name: str = "conservative"

    @property
    def fee_one_way(self) -> float:
        return self.fee_rate * self.fee_discount

    def tax_rate(self, symbol: str, same_day: bool) -> float:
        if is_etf(symbol):
            return self.tax_etf
        return self.tax_daytrade if same_day else self.tax_stock

    def buy_fill(self, raw_price: float) -> float:
        return float(raw_price) + self.slippage_ticks * tw_tick(raw_price)

    def sell_fill(self, raw_price: float) -> float:
        px = float(raw_price) - self.slippage_ticks * tw_tick(raw_price)
        return max(px, tw_tick(raw_price))

    def net_return(
        self,
        symbol: str,
        raw_entry: float,
        raw_exit: float,
        same_day: bool,
    ) -> dict:
        buy = self.buy_fill(raw_entry)
        sell = self.sell_fill(raw_exit)
        gross = raw_exit / raw_entry - 1.0
        # 以成交價計費稅；報酬以含滑價成交價相對投入
        buy_cost = buy * (1.0 + self.fee_one_way)
        sell_proceeds = sell * (1.0 - self.fee_one_way - self.tax_rate(symbol, same_day))
        net = sell_proceeds / buy_cost - 1.0
        slip_pct = (buy - raw_entry) / raw_entry + (raw_exit - sell) / raw_entry
        fee_pct = self.fee_one_way * (buy / raw_entry + sell / raw_entry)
        tax_pct = self.tax_rate(symbol, same_day) * (sell / raw_entry)
        return {
            "gross_return": gross,
            "net_return": net,
            "buy_fill": buy,
            "sell_fill": sell,
            "fee_pct": fee_pct,
            "tax_pct": tax_pct,
            "slip_pct": slip_pct,
            "same_day": same_day,
            "tax_rate": self.tax_rate(symbol, same_day),
        }


GROSS = CostModel(fee_rate=0.0, fee_discount=0.0, tax_stock=0.0, tax_daytrade=0.0, tax_etf=0.0, slippage_ticks=0.0, name="gross")
CONSERVATIVE = CostModel(name="conservative")
RETAIL = CostModel(fee_discount=0.6, slippage_ticks=0.5, name="retail_6disc_half_tick")
ZERO_SLIP = CostModel(slippage_ticks=0.0, name="fee_tax_only")
