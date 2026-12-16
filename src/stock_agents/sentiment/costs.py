"""Trading costs for NSE stock options, per order (one leg), in rupees.

GUESS, based on typical discount-broker charges in 2026 (check your broker's
contract note): flat Rs 20 brokerage per order; STT 0.1% of premium on the sell
side; exchange charges 0.0355% and SEBI fee Rs 10/crore of premium; stamp duty
0.003% on the buy side; GST 18% on brokerage + exchange + SEBI charges; plus
slippage of half the bid-ask spread, assumed 0.5% of premium (at least Rs 0.05
per share).
"""

from __future__ import annotations

BROKERAGE = 20.0
STT_SELL = 0.001
EXCHANGE = 0.000355
SEBI = 10 / 1e7
STAMP_BUY = 0.00003
GST = 0.18
SLIPPAGE_PCT = 0.005
SLIPPAGE_MIN = 0.05


def leg_cost(premium: float, lot: int, sell: bool) -> float:
    turnover = premium * lot
    exch, sebi = EXCHANGE * turnover, SEBI * turnover
    cost = BROKERAGE + exch + sebi + GST * (BROKERAGE + exch + sebi)
    cost += STT_SELL * turnover if sell else STAMP_BUY * turnover
    cost += max(SLIPPAGE_MIN, SLIPPAGE_PCT * premium) * lot
    return round(cost, 2)
