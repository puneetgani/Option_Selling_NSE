"""
Options Strategy Definitions — Premium Selling Only
----------------------------------------------------
Each strategy class knows how to:
  1. Check if it's applicable given market context
  2. Select optimal strikes from the option chain
  3. Define entry, exit, and risk parameters
  4. Produce a TradeSetup object for the execution layer

All strategies in this module are net-credit (option selling) plays.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

from data.kite_pipeline import MarketContext, OptionChainSnapshot, OptionContract

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trade setup model
# ---------------------------------------------------------------------------

@dataclass
class Leg:
    """One leg of a multi-leg options strategy."""
    contract: OptionContract
    action: str          # "BUY" or "SELL"
    quantity: int        # Number of lots
    entry_price: float   # Mid-price at time of setup
    lot_size: int        # Exchange lot size (NIFTY=25, BANKNIFTY=15)

    @property
    def premium_flow(self) -> float:
        """Positive = credit received, negative = debit paid."""
        sign = 1 if self.action == "SELL" else -1
        return sign * self.entry_price * self.quantity * self.lot_size


@dataclass
class TradeSetup:
    """Complete trade plan — passed to the execution / paper-trade engine."""
    strategy_name: str
    symbol: str
    expiry: date
    legs: list[Leg]
    max_profit: float
    max_loss: float
    breakeven_upper: float
    breakeven_lower: float
    profit_target_pct: float       # % of max profit to exit at
    stop_loss_pct: float           # % of premium received to exit at loss
    entry_rationale: str           # Human-readable reason
    regime: str
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def net_premium(self) -> float:
        return sum(l.premium_flow for l in self.legs)

    @property
    def total_margin_required(self) -> float:
        """Rough SPAN margin estimate (actual computed by broker)."""
        sell_legs = [l for l in self.legs if l.action == "SELL"]
        return sum(l.contract.strike * l.quantity * l.lot_size * 0.20 for l in sell_legs)

    def summary(self) -> str:
        lines = [f"Strategy  : {self.strategy_name}"]
        lines.append(f"Symbol    : {self.symbol} | Expiry: {self.expiry}")
        lines.append(f"Regime    : {self.regime}")
        for i, leg in enumerate(self.legs, 1):
            lines.append(
                f"  Leg {i}: {leg.action} {leg.contract.option_type} "
                f"Strike={leg.contract.strike} @ ₹{leg.entry_price:.1f} "
                f"(IV={leg.contract.iv:.1f}% δ={leg.contract.delta:.3f})"
            )
        lines.append(f"Net premium: ₹{self.net_premium:+.0f}")
        lines.append(f"Max profit : ₹{self.max_profit:.0f} | Max loss: ₹{self.max_loss:.0f}")
        lines.append(f"Breakevens: {self.breakeven_lower:.0f} – {self.breakeven_upper:.0f}")
        lines.append(f"Rationale : {self.entry_rationale}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Base strategy
# ---------------------------------------------------------------------------

class BaseStrategy(ABC):
    name: str = "base"
    description: str = ""

    def __init__(self, config):
        self.config = config

    @abstractmethod
    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        """Return (applicable, reason)."""

    @abstractmethod
    def build_setup(
        self, ctx: MarketContext, chain: OptionChainSnapshot
    ) -> Optional[TradeSetup]:
        """Build a TradeSetup from the chain. Return None if strikes unavailable."""

    def _lot_size(self, symbol: str) -> int:
        return {"NIFTY": 25, "BANKNIFTY": 15, "FINNIFTY": 40}.get(symbol, 25)

    def _strike_gap(self, symbol: str) -> int:
        return 50 if symbol in ("NIFTY", "FINNIFTY") else 100

    def _find_contract(
        self, chain: OptionChainSnapshot, strike: float, option_type: str
    ) -> Optional[OptionContract]:
        pool = chain.calls if option_type == "CE" else chain.puts
        return next((c for c in pool if c.strike == strike), None)

    def _lots(self, symbol: str, capital: float, premium_per_lot: float) -> int:
        lot = self._lot_size(symbol)
        if premium_per_lot <= 0:
            return 1
        return max(1, int(capital / (premium_per_lot * lot)))

    def _trade_setup(
        self,
        ctx: MarketContext,
        chain: OptionChainSnapshot,
        legs: list[Leg],
        max_profit: float,
        max_loss: float,
        breakeven_upper: float,
        breakeven_lower: float,
        rationale: str,
        stop_loss_pct: Optional[float] = None,
    ) -> TradeSetup:
        return TradeSetup(
            strategy_name=self.name,
            symbol=ctx.symbol,
            expiry=chain.expiry,
            legs=legs,
            max_profit=max_profit,
            max_loss=max_loss,
            breakeven_upper=breakeven_upper,
            breakeven_lower=breakeven_lower,
            profit_target_pct=self.config.trading.profit_target_pct,
            stop_loss_pct=stop_loss_pct or self.config.trading.stop_loss_pct,
            entry_rationale=rationale,
            regime=ctx.market_regime,
        )


# ---------------------------------------------------------------------------
# Naked premium selling
# ---------------------------------------------------------------------------

class ShortPutStrategy(BaseStrategy):
    name = "Short Put"
    description = "Sell OTM put. Bullish/neutral cash-secured put write."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 40:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low (need ≥40)"
        if ctx.trend_direction == "bearish":
            return False, "Bearish trend — avoid naked put selling"
        if ctx.days_to_expiry < 3 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 3–21 window"
        return True, f"Bullish/neutral, IV Rank={ctx.iv_rank:.0f}, sell OTM put"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        short_pe = chain.get_contracts_by_delta(self.config.trading.target_delta, "PE")
        if not short_pe:
            return None

        qty = 1
        legs = [Leg(short_pe, "SELL", qty, short_pe.mid_price, lot)]
        net_credit = sum(l.premium_flow for l in legs)
        credit_per_unit = net_credit / (qty * lot)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf"),
            breakeven_upper=float("inf"),
            breakeven_lower=short_pe.strike - credit_per_unit,
            rationale=(
                f"Bullish/neutral bias, IV rank {ctx.iv_rank:.0f}. "
                f"Sell {short_pe.strike} PE @ ₹{credit_per_unit:.0f} credit."
            ),
        )


class ShortCallStrategy(BaseStrategy):
    name = "Short Call"
    description = "Sell OTM call. Bearish/neutral naked call write."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 40:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low (need ≥40)"
        if ctx.trend_direction == "bullish":
            return False, "Bullish trend — avoid naked call selling"
        if ctx.days_to_expiry < 3 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 3–21 window"
        return True, f"Bearish/neutral, IV Rank={ctx.iv_rank:.0f}, sell OTM call"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        short_ce = chain.get_contracts_by_delta(self.config.trading.target_delta, "CE")
        if not short_ce:
            return None

        qty = 1
        legs = [Leg(short_ce, "SELL", qty, short_ce.mid_price, lot)]
        net_credit = sum(l.premium_flow for l in legs)
        credit_per_unit = net_credit / (qty * lot)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf"),
            breakeven_upper=short_ce.strike + credit_per_unit,
            breakeven_lower=0.0,
            rationale=(
                f"Bearish/neutral bias, IV rank {ctx.iv_rank:.0f}. "
                f"Sell {short_ce.strike} CE @ ₹{credit_per_unit:.0f} credit."
            ),
        )


class ShortStraddleStrategy(BaseStrategy):
    name = "Short Straddle"
    description = "Sell ATM call + put. Max theta decay. High IV crush play."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 65:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low (need ≥65 for straddle)"
        if ctx.days_to_expiry > 10:
            return False, f"{ctx.days_to_expiry} DTE — straddle works best ≤10 DTE"
        if ctx.days_to_expiry < 2:
            return False, "Too close to expiry — gamma risk"
        if ctx.trend_direction != "neutral":
            return False, f"Trend is {ctx.trend_direction} — straddle needs neutral"
        return True, f"Very high IV rank ({ctx.iv_rank:.0f}), {ctx.days_to_expiry} DTE, neutral"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        atm_ce, atm_pe = chain.get_atm_contracts()
        if not atm_ce or not atm_pe:
            return None

        qty = 1
        legs = [
            Leg(atm_ce, "SELL", qty, atm_ce.mid_price, lot),
            Leg(atm_pe, "SELL", qty, atm_pe.mid_price, lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        credit_per_unit = net_credit / (qty * lot)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf"),
            breakeven_upper=ctx.atm_strike + credit_per_unit,
            breakeven_lower=ctx.atm_strike - credit_per_unit,
            rationale=(
                f"IV rank {ctx.iv_rank:.0f} extremely high, IV crush expected. "
                f"Sell {ctx.atm_strike} ATM straddle @ ₹{credit_per_unit:.0f} credit."
            ),
        )


class ShortStrangleStrategy(BaseStrategy):
    name = "Short Strangle"
    description = "Sell OTM call + OTM put. Rangebound premium collection with wider breakevens than straddle."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 55:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low (need ≥55)"
        if ctx.days_to_expiry < 3 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 3–21 window"
        if ctx.trend_direction != "neutral":
            return False, f"Trend is {ctx.trend_direction} — strangle needs neutral"
        return True, f"High IV ({ctx.iv_rank:.0f}), neutral, {ctx.days_to_expiry} DTE"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        delta_target = self.config.trading.target_delta

        short_ce = chain.get_contracts_by_delta(delta_target, "CE")
        short_pe = chain.get_contracts_by_delta(delta_target, "PE")
        if not short_ce or not short_pe:
            return None

        qty = 1
        legs = [
            Leg(short_ce, "SELL", qty, short_ce.mid_price, lot),
            Leg(short_pe, "SELL", qty, short_pe.mid_price, lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        credit_per_unit = net_credit / (qty * lot)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf"),
            breakeven_upper=short_ce.strike + credit_per_unit,
            breakeven_lower=short_pe.strike - credit_per_unit,
            rationale=(
                f"High IV rank ({ctx.iv_rank:.0f}), neutral range expected. "
                f"Sell {short_ce.strike} CE + {short_pe.strike} PE."
            ),
        )


class ShortStripStrategy(BaseStrategy):
    name = "Short Strip"
    description = "Sell 2 puts + 1 call at same strike. Bearish volatility / downside bias."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 60:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low (need ≥60)"
        if ctx.trend_direction != "bearish":
            return False, "Strip selling suits bearish bias"
        if ctx.days_to_expiry < 3 or ctx.days_to_expiry > 14:
            return False, f"DTE {ctx.days_to_expiry} outside 3–14 window"
        return True, f"Bearish, high IV ({ctx.iv_rank:.0f}), short strip"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        atm_ce, atm_pe = chain.get_atm_contracts()
        if not atm_ce or not atm_pe:
            return None

        qty_puts, qty_call = 2, 1
        legs = [
            Leg(atm_pe, "SELL", qty_puts, atm_pe.mid_price, lot),
            Leg(atm_ce, "SELL", qty_call, atm_ce.mid_price, lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf"),
            breakeven_upper=ctx.atm_strike + net_credit / (qty_call * lot),
            breakeven_lower=ctx.atm_strike - net_credit / (qty_puts * lot),
            rationale=(
                f"Bearish bias, IV rank {ctx.iv_rank:.0f}. "
                f"Sell 2×{ctx.atm_strike} PE + 1×{ctx.atm_strike} CE strip."
            ),
        )


class ShortStrapStrategy(BaseStrategy):
    name = "Short Strap"
    description = "Sell 2 calls + 1 put at same strike. Bullish volatility / upside bias."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 60:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low (need ≥60)"
        if ctx.trend_direction != "bullish":
            return False, "Strap selling suits bullish bias"
        if ctx.days_to_expiry < 3 or ctx.days_to_expiry > 14:
            return False, f"DTE {ctx.days_to_expiry} outside 3–14 window"
        return True, f"Bullish, high IV ({ctx.iv_rank:.0f}), short strap"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        atm_ce, atm_pe = chain.get_atm_contracts()
        if not atm_ce or not atm_pe:
            return None

        qty_calls, qty_put = 2, 1
        legs = [
            Leg(atm_ce, "SELL", qty_calls, atm_ce.mid_price, lot),
            Leg(atm_pe, "SELL", qty_put, atm_pe.mid_price, lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf"),
            breakeven_upper=ctx.atm_strike + net_credit / (qty_calls * lot),
            breakeven_lower=ctx.atm_strike - net_credit / (qty_put * lot),
            rationale=(
                f"Bullish bias, IV rank {ctx.iv_rank:.0f}. "
                f"Sell 2×{ctx.atm_strike} CE + 1×{ctx.atm_strike} PE strap."
            ),
        )


# ---------------------------------------------------------------------------
# Credit spreads (defined risk)
# ---------------------------------------------------------------------------

class BullPutSpreadStrategy(BaseStrategy):
    name = "Bull Put Spread"
    description = "Sell OTM put, buy further OTM put. Bullish put credit spread."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.trend_direction not in ("bullish", "neutral"):
            return False, f"Trend is {ctx.trend_direction} — need bullish/neutral"
        if ctx.iv_rank < 35:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low"
        if ctx.days_to_expiry < 5 or ctx.days_to_expiry > 30:
            return False, f"DTE {ctx.days_to_expiry} outside 5–30 window"
        return True, f"Bullish/neutral, IV Rank={ctx.iv_rank:.0f}, put credit spread"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)

        short_pe = chain.get_contracts_by_delta(self.config.trading.target_delta, "PE")
        if not short_pe:
            return None
        long_pe = self._find_contract(chain, short_pe.strike - gap, "PE")
        if not long_pe:
            return None

        qty = 1
        legs = [
            Leg(short_pe, "SELL", qty, short_pe.mid_price, lot),
            Leg(long_pe,  "BUY",  qty, long_pe.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        max_loss = (gap * qty * lot) - net_credit

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=max_loss,
            breakeven_upper=float("inf"),
            breakeven_lower=short_pe.strike - net_credit / (qty * lot),
            rationale=(
                f"Bullish/neutral (PCR={ctx.pcr_oi:.2f}). "
                f"Sell {short_pe.strike} PE, buy {long_pe.strike} PE, width {gap}."
            ),
        )


class BearCallSpreadStrategy(BaseStrategy):
    name = "Bear Call Spread"
    description = "Sell OTM call, buy further OTM call. Bearish call credit spread."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.trend_direction not in ("bearish", "neutral"):
            return False, f"Trend is {ctx.trend_direction} — need bearish/neutral"
        if ctx.iv_rank < 35:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low"
        if ctx.days_to_expiry < 5 or ctx.days_to_expiry > 30:
            return False, f"DTE {ctx.days_to_expiry} outside 5–30 window"
        return True, f"Bearish/neutral, IV Rank={ctx.iv_rank:.0f}, call credit spread"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)

        short_ce = chain.get_contracts_by_delta(self.config.trading.target_delta, "CE")
        if not short_ce:
            return None
        long_ce = self._find_contract(chain, short_ce.strike + gap, "CE")
        if not long_ce:
            return None

        qty = 1
        legs = [
            Leg(short_ce, "SELL", qty, short_ce.mid_price, lot),
            Leg(long_ce,  "BUY",  qty, long_ce.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        max_loss = (gap * qty * lot) - net_credit

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=max_loss,
            breakeven_upper=short_ce.strike + net_credit / (qty * lot),
            breakeven_lower=0.0,
            rationale=(
                f"Bearish/neutral (PCR={ctx.pcr_oi:.2f}). "
                f"Sell {short_ce.strike} CE, buy {long_ce.strike} CE, width {gap}."
            ),
        )


# ---------------------------------------------------------------------------
# Multi-leg defined-risk premium selling
# ---------------------------------------------------------------------------

class IronCondorStrategy(BaseStrategy):
    name = "Iron Condor"
    description = "Sell OTM call spread + OTM put spread. Profits in rangebound markets with high IV."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 50:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low (need ≥50)"
        if ctx.days_to_expiry < 3:
            return False, f"Only {ctx.days_to_expiry} DTE — too close to expiry"
        if ctx.days_to_expiry > 30:
            return False, f"{ctx.days_to_expiry} DTE — too far out for condor"
        if ctx.trend_direction != "neutral":
            return False, f"Market trend is {ctx.trend_direction} — condor needs neutral"
        return True, f"IV Rank={ctx.iv_rank:.0f}, DTE={ctx.days_to_expiry}, neutral trend"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)
        delta_target = self.config.trading.target_delta

        short_ce = chain.get_contracts_by_delta(delta_target, "CE")
        short_pe = chain.get_contracts_by_delta(delta_target, "PE")
        if not short_ce or not short_pe:
            logger.warning("Iron Condor: could not find short strikes")
            return None

        long_ce = self._find_contract(chain, short_ce.strike + gap, "CE")
        long_pe = self._find_contract(chain, short_pe.strike - gap, "PE")
        if not long_ce or not long_pe:
            logger.warning("Iron Condor: could not find long strikes")
            return None

        qty = 1
        legs = [
            Leg(short_ce, "SELL", qty, short_ce.mid_price, lot),
            Leg(long_ce,  "BUY",  qty, long_ce.mid_price,  lot),
            Leg(short_pe, "SELL", qty, short_pe.mid_price, lot),
            Leg(long_pe,  "BUY",  qty, long_pe.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        max_loss = (gap * qty * lot) - net_credit  # one side width

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=max_loss,
            breakeven_upper=short_ce.strike + net_credit / (qty * lot),
            breakeven_lower=short_pe.strike - net_credit / (qty * lot),
            rationale=(
                f"High IV rank ({ctx.iv_rank:.0f}), neutral trend. "
                f"Sell CE {short_ce.strike} / PE {short_pe.strike}, wing {gap}pts."
            ),
        )


class IronButterflyStrategy(BaseStrategy):
    name = "Iron Butterfly"
    description = "Sell ATM straddle, buy OTM wings. Tighter profit zone, higher credit than condor."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 55:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low (need ≥55)"
        if ctx.days_to_expiry < 3 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 3–21 window"
        if ctx.trend_direction != "neutral":
            return False, f"Trend is {ctx.trend_direction} — iron butterfly needs neutral"
        return True, f"High IV ({ctx.iv_rank:.0f}), neutral, pin-to-ATM expected"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)
        atm_ce, atm_pe = chain.get_atm_contracts()
        if not atm_ce or not atm_pe:
            return None

        long_ce = self._find_contract(chain, ctx.atm_strike + gap, "CE")
        long_pe = self._find_contract(chain, ctx.atm_strike - gap, "PE")
        if not long_ce or not long_pe:
            return None

        qty = 1
        legs = [
            Leg(atm_ce, "SELL", qty, atm_ce.mid_price, lot),
            Leg(atm_pe, "SELL", qty, atm_pe.mid_price, lot),
            Leg(long_ce, "BUY",  qty, long_ce.mid_price,  lot),
            Leg(long_pe, "BUY",  qty, long_pe.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        max_loss = (gap * qty * lot) - net_credit
        credit_per_unit = net_credit / (qty * lot)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=max_loss,
            breakeven_upper=ctx.atm_strike + credit_per_unit,
            breakeven_lower=ctx.atm_strike - credit_per_unit,
            rationale=(
                f"High IV ({ctx.iv_rank:.0f}), price near max pain ({ctx.max_pain_strike:.0f}). "
                f"Sell {ctx.atm_strike} straddle, wings at ±{gap}."
            ),
        )


class JadeLizardStrategy(BaseStrategy):
    name = "Jade Lizard"
    description = "Sell put + bear call spread. Bullish credit play with no upside risk if net credit > call spread width."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.trend_direction not in ("bullish", "neutral"):
            return False, f"Trend is {ctx.trend_direction} — jade lizard needs bullish/neutral"
        if ctx.iv_rank < 45:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low"
        if ctx.days_to_expiry < 5 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 5–21 window"
        return True, f"Bullish/neutral, IV Rank={ctx.iv_rank:.0f}, jade lizard"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)

        short_pe = chain.get_contracts_by_delta(self.config.trading.target_delta, "PE")
        short_ce = chain.get_contracts_by_delta(self.config.trading.target_delta, "CE")
        if not short_pe or not short_ce:
            return None
        long_ce = self._find_contract(chain, short_ce.strike + gap, "CE")
        if not long_ce:
            return None

        qty = 1
        legs = [
            Leg(short_pe, "SELL", qty, short_pe.mid_price, lot),
            Leg(short_ce, "SELL", qty, short_ce.mid_price, lot),
            Leg(long_ce,  "BUY",  qty, long_ce.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        call_spread_width = gap * qty * lot
        upside_risk = call_spread_width - net_credit
        max_loss = float("inf") if upside_risk > 0 else abs(short_pe.strike * qty * lot)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit if upside_risk <= 0 else net_credit,
            max_loss=max_loss,
            breakeven_upper=float("inf") if upside_risk <= 0 else short_ce.strike + net_credit / (qty * lot),
            breakeven_lower=short_pe.strike - net_credit / (qty * lot),
            rationale=(
                f"Bullish bias, IV rank {ctx.iv_rank:.0f}. "
                f"Sell {short_pe.strike} PE + bear call spread {short_ce.strike}/{long_ce.strike}."
                + (" No upside risk — credit exceeds call width." if upside_risk <= 0 else "")
            ),
        )


class ReverseJadeLizardStrategy(BaseStrategy):
    name = "Reverse Jade Lizard"
    description = "Sell call + bull put spread. Bearish credit play with no downside risk if net credit > put spread width."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.trend_direction not in ("bearish", "neutral"):
            return False, f"Trend is {ctx.trend_direction} — reverse jade lizard needs bearish/neutral"
        if ctx.iv_rank < 45:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low"
        if ctx.days_to_expiry < 5 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 5–21 window"
        return True, f"Bearish/neutral, IV Rank={ctx.iv_rank:.0f}, reverse jade lizard"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)

        short_ce = chain.get_contracts_by_delta(self.config.trading.target_delta, "CE")
        short_pe = chain.get_contracts_by_delta(self.config.trading.target_delta, "PE")
        if not short_ce or not short_pe:
            return None
        long_pe = self._find_contract(chain, short_pe.strike - gap, "PE")
        if not long_pe:
            return None

        qty = 1
        legs = [
            Leg(short_ce, "SELL", qty, short_ce.mid_price, lot),
            Leg(short_pe, "SELL", qty, short_pe.mid_price, lot),
            Leg(long_pe,  "BUY",  qty, long_pe.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        put_spread_width = gap * qty * lot
        downside_risk = put_spread_width - net_credit

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf") if downside_risk > 0 else net_credit,
            breakeven_upper=short_ce.strike + net_credit / (qty * lot),
            breakeven_lower=0.0 if downside_risk <= 0 else short_pe.strike - net_credit / (qty * lot),
            rationale=(
                f"Bearish bias, IV rank {ctx.iv_rank:.0f}. "
                f"Sell {short_ce.strike} CE + bull put spread {short_pe.strike}/{long_pe.strike}."
                + (" No downside risk — credit exceeds put width." if downside_risk <= 0 else "")
            ),
        )


class CallRatioSpreadStrategy(BaseStrategy):
    name = "Call Ratio Spread"
    description = "Sell 1 lower-strike call, buy 2 higher-strike calls. Credit ratio write for neutral/bearish markets."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 50:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low"
        if ctx.trend_direction not in ("neutral", "bearish"):
            return False, "Call ratio spread suits neutral/bearish markets"
        if ctx.days_to_expiry < 5 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 5–21 window"
        return True, f"High IV ({ctx.iv_rank:.0f}), call ratio spread"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)

        short_ce = chain.get_contracts_by_delta(0.30, "CE")
        if not short_ce:
            return None
        long_ce = self._find_contract(chain, short_ce.strike + gap, "CE")
        if not long_ce:
            return None

        qty_sell, qty_buy = 1, 2
        legs = [
            Leg(short_ce, "SELL", qty_sell, short_ce.mid_price, lot),
            Leg(long_ce,  "BUY",  qty_buy, long_ce.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        if net_credit <= 0:
            return None

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf"),
            breakeven_upper=long_ce.strike + net_credit / (qty_sell * lot),
            breakeven_lower=short_ce.strike + net_credit / (qty_sell * lot),
            rationale=(
                f"Neutral/bearish, IV rank {ctx.iv_rank:.0f}. "
                f"Sell 1×{short_ce.strike} CE, buy 2×{long_ce.strike} CE for credit."
            ),
        )


class PutRatioSpreadStrategy(BaseStrategy):
    name = "Put Ratio Spread"
    description = "Sell 1 higher-strike put, buy 2 lower-strike puts. Credit ratio write for neutral/bullish markets."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 50:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low"
        if ctx.trend_direction not in ("neutral", "bullish"):
            return False, "Put ratio spread suits neutral/bullish markets"
        if ctx.days_to_expiry < 5 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 5–21 window"
        return True, f"High IV ({ctx.iv_rank:.0f}), put ratio spread"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)

        short_pe = chain.get_contracts_by_delta(0.30, "PE")
        if not short_pe:
            return None
        long_pe = self._find_contract(chain, short_pe.strike - gap, "PE")
        if not long_pe:
            return None

        qty_sell, qty_buy = 1, 2
        legs = [
            Leg(short_pe, "SELL", qty_sell, short_pe.mid_price, lot),
            Leg(long_pe,  "BUY",  qty_buy, long_pe.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        if net_credit <= 0:
            return None

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=float("inf"),
            breakeven_upper=short_pe.strike - net_credit / (qty_sell * lot),
            breakeven_lower=long_pe.strike - net_credit / (qty_sell * lot),
            rationale=(
                f"Neutral/bullish, IV rank {ctx.iv_rank:.0f}. "
                f"Sell 1×{short_pe.strike} PE, buy 2×{long_pe.strike} PE for credit."
            ),
        )


class BrokenWingButterflyStrategy(BaseStrategy):
    name = "Broken Wing Butterfly"
    description = "Sell ATM straddle, buy asymmetric OTM wings. Skewed credit butterfly for directional neutral bias."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 50:
            return False, f"IV Rank {ctx.iv_rank:.0f} too low"
        if ctx.trend_direction != "neutral":
            return False, "Broken wing butterfly needs neutral trend"
        if ctx.days_to_expiry < 5 or ctx.days_to_expiry > 21:
            return False, f"DTE {ctx.days_to_expiry} outside 5–21 window"
        return True, f"High IV ({ctx.iv_rank:.0f}), broken wing butterfly"

    def build_setup(self, ctx: MarketContext, chain: OptionChainSnapshot) -> Optional[TradeSetup]:
        lot = self._lot_size(ctx.symbol)
        gap = self._strike_gap(ctx.symbol)
        narrow_gap = gap // 2 or gap

        atm_ce, atm_pe = chain.get_atm_contracts()
        if not atm_ce or not atm_pe:
            return None

        # Wider call wing, tighter put wing — common skew adjustment on NIFTY
        long_ce = self._find_contract(chain, ctx.atm_strike + gap * 2, "CE")
        long_pe = self._find_contract(chain, ctx.atm_strike - narrow_gap, "PE")
        if not long_ce or not long_pe:
            return None

        qty = 1
        legs = [
            Leg(atm_ce, "SELL", qty, atm_ce.mid_price, lot),
            Leg(atm_pe, "SELL", qty, atm_pe.mid_price, lot),
            Leg(long_ce, "BUY",  qty, long_ce.mid_price,  lot),
            Leg(long_pe, "BUY",  qty, long_pe.mid_price,  lot),
        ]
        net_credit = sum(l.premium_flow for l in legs)
        if net_credit <= 0:
            return None

        call_wing = long_ce.strike - ctx.atm_strike
        put_wing = ctx.atm_strike - long_pe.strike
        max_loss = max(call_wing, put_wing) * qty * lot - net_credit
        credit_per_unit = net_credit / (qty * lot)

        return self._trade_setup(
            ctx, chain, legs,
            max_profit=net_credit,
            max_loss=max_loss,
            breakeven_upper=ctx.atm_strike + credit_per_unit,
            breakeven_lower=ctx.atm_strike - credit_per_unit,
            rationale=(
                f"High IV ({ctx.iv_rank:.0f}), skew-adjusted wings "
                f"(PE {long_pe.strike}, CE {long_ce.strike}) around {ctx.atm_strike}."
            ),
        )


# ---------------------------------------------------------------------------
# Strategy registry — premium selling only
# ---------------------------------------------------------------------------

ALL_STRATEGIES: list[type[BaseStrategy]] = [
  # Naked / single-side
    ShortPutStrategy,
    ShortCallStrategy,
    ShortStraddleStrategy,
    ShortStrangleStrategy,
    ShortStripStrategy,
    ShortStrapStrategy,
    # Credit spreads
    BullPutSpreadStrategy,
    BearCallSpreadStrategy,
    # Multi-leg defined risk
    IronCondorStrategy,
    IronButterflyStrategy,
    JadeLizardStrategy,
    ReverseJadeLizardStrategy,
    BrokenWingButterflyStrategy,
    # Ratio spreads
    CallRatioSpreadStrategy,
    PutRatioSpreadStrategy,
]

# Alias for clarity in config / agent code
SELL_ONLY_STRATEGIES = ALL_STRATEGIES