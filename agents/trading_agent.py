"""
LangGraph Trading Agent — Phase 1 (Paper Trading)
--------------------------------------------------
State machine with nodes:

  fetch_data → analyse_regime → select_strategy → pick_strikes
      → validate_risk → paper_execute → monitor_position → exit_position

The LLM (Anthropic via ChatAnthropic / Azure AI Foundry) is used in the
`analyse_regime` and `select_strategy` nodes to interpret market context
and justify strategy selection in natural language.
"""

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, time
from typing import Annotated, Any, Optional, TypedDict

import pytz
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, StateGraph, add_messages

from config.settings import CONFIG
from data.kite_pipeline import KiteDataPipeline, MarketContext, OptionChainSnapshot
from strategies.definitions import (
    ALL_STRATEGIES,
    TradeSetup,
    BaseStrategy,
)

logger = logging.getLogger(__name__)
IST = pytz.timezone("Asia/Kolkata")


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """Shared state flowing through every node in the graph."""
    # Inputs
    symbol: str
    run_timestamp: str

    # Data layer
    chain: Optional[Any]            # OptionChainSnapshot (not serialisable, stored as dict)
    market_context: Optional[dict]  # MarketContext as dict

    # Analysis
    regime_analysis: str            # LLM narrative
    selected_strategy_name: str
    strategy_justification: str

    # Trade
    trade_setup: Optional[dict]     # TradeSetup as dict
    paper_trade_id: Optional[str]

    # Monitoring
    position_status: str            # "open", "closed", "not_entered"
    exit_reason: str
    final_pnl: float

    # Flow control
    messages: Annotated[list, add_messages]
    error: Optional[str]
    should_trade: bool


# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------

def _build_llm() -> Optional[ChatAnthropic]:
    cfg = CONFIG.llm
    if not cfg.api_key or not cfg.base_url:
        logger.warning(
            "LLM not configured (need API key + FOUNDRY_BASE_URL) — using rule-based fallback."
        )
        return None
    return ChatAnthropic(
        model=cfg.model,
        anthropic_api_key=cfg.api_key,
        anthropic_api_url=cfg.base_url.rstrip("/"),
        temperature=0.1,
        max_tokens=800,
    )


def _parse_llm_json(response) -> dict:
    """Extract JSON from ChatAnthropic response (handles str or content blocks)."""
    content = response.content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    text = str(content).strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(text)


LLM = _build_llm()


# ---------------------------------------------------------------------------
# Paper trade database
# ---------------------------------------------------------------------------

class PaperTradeDB:
    def __init__(self, db_path: str = CONFIG.db_path):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id TEXT PRIMARY KEY,
                symbol TEXT,
                strategy TEXT,
                regime TEXT,
                entry_time TEXT,
                expiry TEXT,
                legs_json TEXT,
                net_premium REAL,
                max_profit REAL,
                max_loss REAL,
                breakeven_upper REAL,
                breakeven_lower REAL,
                status TEXT DEFAULT 'open',
                exit_time TEXT,
                exit_reason TEXT,
                realized_pnl REAL,
                rationale TEXT
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS trade_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id TEXT,
                timestamp TEXT,
                event TEXT,
                details TEXT
            )
        """)
        self.conn.commit()

    def insert_trade(self, setup: TradeSetup, trade_id: str):
        legs_data = [
            {
                "symbol": l.contract.symbol,
                "action": l.action,
                "strike": l.contract.strike,
                "option_type": l.contract.option_type,
                "entry_price": l.entry_price,
                "quantity": l.quantity,
                "iv": l.contract.iv,
                "delta": l.contract.delta,
            }
            for l in setup.legs
        ]
        self.conn.execute("""
            INSERT INTO paper_trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            trade_id, setup.symbol, setup.strategy_name, setup.regime,
            datetime.now(IST).isoformat(), setup.expiry.isoformat(),
            json.dumps(legs_data), setup.net_premium,
            setup.max_profit, setup.max_loss,
            setup.breakeven_upper, setup.breakeven_lower,
            "open", None, None, None, setup.entry_rationale,
        ))
        self.conn.commit()
        logger.info(f"[DB] Paper trade {trade_id} inserted.")

    def close_trade(self, trade_id: str, reason: str, pnl: float):
        self.conn.execute("""
            UPDATE paper_trades
            SET status=?, exit_time=?, exit_reason=?, realized_pnl=?
            WHERE id=?
        """, ("closed", datetime.now(IST).isoformat(), reason, pnl, trade_id))
        self.conn.commit()

    def log_event(self, trade_id: str, event: str, details: str):
        self.conn.execute(
            "INSERT INTO trade_log (trade_id, timestamp, event, details) VALUES (?,?,?,?)",
            (trade_id, datetime.now(IST).isoformat(), event, details),
        )
        self.conn.commit()


DB = PaperTradeDB()


# ---------------------------------------------------------------------------
# Node: fetch_data
# ---------------------------------------------------------------------------

def node_fetch_data(state: AgentState) -> dict:
    """Pull live (or mock) option chain + market context from Kite pipeline."""
    logger.info(f"[node_fetch_data] Fetching data for {state['symbol']}")
    try:
        pipeline = KiteDataPipeline(CONFIG.kite, CONFIG.db_path)
        chain, ctx, expiry = pipeline.get_market_data(state["symbol"])

        return {
            "chain": chain,
            "market_context": {
                "symbol": ctx.symbol,
                "underlying_price": ctx.underlying_price,
                "vix": ctx.vix,
                "iv_rank": ctx.iv_rank,
                "iv_percentile": ctx.iv_percentile,
                "pcr_oi": ctx.pcr_oi,
                "pcr_volume": ctx.pcr_volume,
                "max_pain_strike": ctx.max_pain_strike,
                "atm_strike": ctx.atm_strike,
                "atm_iv": ctx.atm_iv,
                "trend_direction": ctx.trend_direction,
                "iv_regime": ctx.iv_regime,
                "market_regime": ctx.market_regime,
                "days_to_expiry": ctx.days_to_expiry,
                "expiry": expiry.isoformat(),
            },
            "error": None,
        }
    except Exception as e:
        logger.error(f"[node_fetch_data] Error: {e}")
        return {"error": str(e), "should_trade": False}


# ---------------------------------------------------------------------------
# Node: analyse_regime
# ---------------------------------------------------------------------------

def node_analyse_regime(state: AgentState) -> dict:
    """Use LLM to interpret the market context and determine regime narrative."""
    ctx = state.get("market_context")
    if not ctx:
        return {"regime_analysis": "No data available.", "should_trade": False}

    prompt = f"""You are an expert NSE options trader in India.
Analyse the following market context for {ctx['symbol']} and provide a concise regime assessment.

Market data:
- Underlying price: ₹{ctx['underlying_price']:,.0f}
- India VIX: {ctx['vix']:.1f}
- IV Rank (0–100): {ctx['iv_rank']:.1f}
- IV Percentile: {ctx['iv_percentile']:.1f}
- PCR (OI): {ctx['pcr_oi']:.2f}
- PCR (Volume): {ctx['pcr_volume']:.2f}
- ATM IV: {ctx['atm_iv']:.1f}%
- Max Pain Strike: {ctx['max_pain_strike']:,.0f}
- ATM Strike: {ctx['atm_strike']:,.0f}
- Days to Expiry: {ctx['days_to_expiry']}
- Pre-signal trend: {ctx['trend_direction']}
- Pre-signal regime: {ctx['market_regime']}

Return a JSON object with these exact keys:
{{
  "regime": "<rangebound|trending_up|trending_down|high_volatility>",
  "confidence": <0-100>,
  "key_signals": ["signal1", "signal2", "signal3"],
  "risk_flags": ["flag1"],
  "narrative": "<2-3 sentence summary for trade log>"
}}
Respond ONLY with valid JSON, no markdown."""

    if LLM:
        try:
            response = LLM.invoke([
                SystemMessage(content="You are a quantitative options trading analyst. Output only valid JSON."),
                HumanMessage(content=prompt),
            ])
            analysis = _parse_llm_json(response)
            narrative = analysis.get("narrative", "")
            # Override regime from LLM
            updated_ctx = {**ctx, "market_regime": analysis.get("regime", ctx["market_regime"])}
            return {
                "regime_analysis": narrative,
                "market_context": updated_ctx,
                "should_trade": analysis.get("confidence", 0) >= 50,
            }
        except Exception as e:
            logger.warning(f"LLM regime analysis failed: {e} — using rule-based fallback")

    # Rule-based fallback
    signals = []
    if ctx["iv_rank"] >= 60:
        signals.append(f"High IV rank ({ctx['iv_rank']:.0f}) — premium selling favoured")
    elif ctx["iv_rank"] <= 35:
        signals.append(f"Low IV rank ({ctx['iv_rank']:.0f}) — buying strategies favoured")
    else:
        signals.append(f"Normal IV rank ({ctx['iv_rank']:.0f})")

    if ctx["pcr_oi"] > 1.3:
        signals.append("PCR > 1.3 — bullish undertone (put writing dominant)")
    elif ctx["pcr_oi"] < 0.7:
        signals.append("PCR < 0.7 — bearish undertone (call writing dominant)")

    max_pain_diff_pct = abs(ctx["max_pain_strike"] - ctx["underlying_price"]) / ctx["underlying_price"] * 100
    if max_pain_diff_pct < 0.5:
        signals.append(f"Price near max pain ({ctx['max_pain_strike']:.0f}) — expect pinning")

    narrative = f"Regime: {ctx['market_regime']}. " + " | ".join(signals)
    return {
        "regime_analysis": narrative,
        "should_trade": True,
    }


# ---------------------------------------------------------------------------
# Node: select_strategy
# ---------------------------------------------------------------------------

def node_select_strategy(state: AgentState) -> dict:
    """Evaluate all strategies against market context; use LLM to pick the best."""
    ctx_dict = state.get("market_context", {})
    from data.kite_pipeline import MarketContext
    from datetime import date as d
    ctx = MarketContext(
        symbol=ctx_dict.get("symbol", "NIFTY"),
        timestamp=datetime.now(IST),
        underlying_price=ctx_dict.get("underlying_price", 0),
        vix=ctx_dict.get("vix", 0),
        iv_rank=ctx_dict.get("iv_rank", 50),
        iv_percentile=ctx_dict.get("iv_percentile", 50),
        pcr_oi=ctx_dict.get("pcr_oi", 1.0),
        pcr_volume=ctx_dict.get("pcr_volume", 1.0),
        max_pain_strike=ctx_dict.get("max_pain_strike", 0),
        atm_strike=ctx_dict.get("atm_strike", 0),
        atm_iv=ctx_dict.get("atm_iv", 0),
        trend_direction=ctx_dict.get("trend_direction", "neutral"),
        iv_regime=ctx_dict.get("iv_regime", "normal"),
        market_regime=ctx_dict.get("market_regime", "rangebound"),
        days_to_expiry=ctx_dict.get("days_to_expiry", 7),
    )

    # Evaluate each strategy's applicability
    applicable = []
    rejected = []
    for StratClass in ALL_STRATEGIES:
        strat = StratClass(CONFIG)
        ok, reason = strat.is_applicable(ctx)
        if ok:
            applicable.append({"name": strat.name, "description": strat.description, "reason": reason})
        else:
            rejected.append({"name": strat.name, "rejected_reason": reason})

    if not applicable:
        logger.warning("No strategies applicable today.")
        return {
            "selected_strategy_name": "none",
            "strategy_justification": f"No strategy passed filters. Rejected: {rejected}",
            "should_trade": False,
        }

    if len(applicable) == 1 or not LLM:
        chosen = applicable[0]
        return {
            "selected_strategy_name": chosen["name"],
            "strategy_justification": chosen["reason"],
            "should_trade": True,
        }

    # LLM arbitration between multiple applicable strategies
    prompt = f"""You are a professional NSE options trader. 
Current market context:
- Regime: {ctx.market_regime}
- IV Rank: {ctx.iv_rank:.0f}
- Trend: {ctx.trend_direction}
- DTE: {ctx.days_to_expiry}
- VIX: {ctx.vix:.1f}

Regime analysis: {state.get('regime_analysis', '')}

Applicable strategies (choose ONE):
{json.dumps(applicable, indent=2)}

Return JSON:
{{
  "chosen_strategy": "<exact strategy name>",
  "justification": "<2-3 sentences explaining why this strategy best fits today>"
}}
Respond ONLY with valid JSON."""

    try:
        resp = LLM.invoke([
            SystemMessage(content="You pick the single best options strategy for the day. Output only JSON."),
            HumanMessage(content=prompt),
        ])
        data = _parse_llm_json(resp)
        return {
            "selected_strategy_name": data["chosen_strategy"],
            "strategy_justification": data["justification"],
            "should_trade": True,
        }
    except Exception as e:
        logger.warning(f"LLM strategy selection failed: {e}")
        chosen = applicable[0]
        return {
            "selected_strategy_name": chosen["name"],
            "strategy_justification": chosen["reason"],
            "should_trade": True,
        }


# ---------------------------------------------------------------------------
# Node: pick_strikes
# ---------------------------------------------------------------------------

def node_pick_strikes(state: AgentState) -> dict:
    """Build the concrete TradeSetup with selected strikes."""
    strategy_name = state.get("selected_strategy_name", "none")
    chain: OptionChainSnapshot = state.get("chain")

    if strategy_name == "none" or not chain:
        return {"trade_setup": None, "should_trade": False}

    ctx_dict = state.get("market_context", {})
    from data.kite_pipeline import MarketContext
    ctx = MarketContext(
        symbol=ctx_dict.get("symbol", "NIFTY"),
        timestamp=datetime.now(IST),
        underlying_price=ctx_dict.get("underlying_price", 0),
        vix=ctx_dict.get("vix", 0),
        iv_rank=ctx_dict.get("iv_rank", 50),
        iv_percentile=ctx_dict.get("iv_percentile", 50),
        pcr_oi=ctx_dict.get("pcr_oi", 1.0),
        pcr_volume=ctx_dict.get("pcr_volume", 1.0),
        max_pain_strike=ctx_dict.get("max_pain_strike", 0),
        atm_strike=ctx_dict.get("atm_strike", 0),
        atm_iv=ctx_dict.get("atm_iv", 0),
        trend_direction=ctx_dict.get("trend_direction", "neutral"),
        iv_regime=ctx_dict.get("iv_regime", "normal"),
        market_regime=ctx_dict.get("market_regime", "rangebound"),
        days_to_expiry=ctx_dict.get("days_to_expiry", 7),
    )

    for StratClass in ALL_STRATEGIES:
        strat = StratClass(CONFIG)
        if strat.name == strategy_name:
            setup = strat.build_setup(ctx, chain)
            if setup:
                logger.info(f"[node_pick_strikes] Setup built:\n{setup.summary()}")
                return {"trade_setup": setup, "should_trade": True}
            else:
                return {
                    "trade_setup": None,
                    "should_trade": False,
                    "error": f"Could not build {strategy_name} setup — strikes not available",
                }

    return {"trade_setup": None, "should_trade": False}


# ---------------------------------------------------------------------------
# Node: validate_risk
# ---------------------------------------------------------------------------

def node_validate_risk(state: AgentState) -> dict:
    """Pre-trade risk checks before paper/live execution."""
    setup: TradeSetup = state.get("trade_setup")
    if not setup:
        return {"should_trade": False, "error": "No trade setup to validate"}

    now_ist = datetime.now(IST).time()
    entry_start = time(9, 30)
    entry_end = time(11, 0)

    checks = []

    # 1. Entry time window
    if not (entry_start <= now_ist <= entry_end):
        checks.append(f"Outside entry window ({now_ist.strftime('%H:%M')} IST)")

    # 2. Max loss within daily loss limit
    daily_loss_limit = CONFIG.trading.capital_per_trade * CONFIG.trading.max_daily_loss_pct / 100
    if setup.max_loss != float("inf") and setup.max_loss > daily_loss_limit:
        checks.append(f"Max loss ₹{setup.max_loss:.0f} > daily limit ₹{daily_loss_limit:.0f}")

    # 3. Minimum liquidity on all legs
    for leg in setup.legs:
        if leg.contract.oi < CONFIG.trading.min_oi_threshold:
            checks.append(f"Low OI on {leg.contract.symbol}: {leg.contract.oi}")
        if leg.contract.spread_pct > 5.0:
            checks.append(f"Wide spread on {leg.contract.symbol}: {leg.contract.spread_pct:.1f}%")

    if checks:
        logger.warning(f"[validate_risk] Failed checks: {checks}")
        # In Phase 1, log but don't block — note the issues
        return {
            "should_trade": True,  # paper trade proceeds anyway for learning
            "messages": [HumanMessage(content=f"RISK FLAGS (paper trade proceeds): {'; '.join(checks)}")],
        }

    return {"should_trade": True}


# ---------------------------------------------------------------------------
# Node: paper_execute
# ---------------------------------------------------------------------------

def node_paper_execute(state: AgentState) -> dict:
    """Log the trade to the paper trade database. No real orders placed."""
    setup: TradeSetup = state.get("trade_setup")
    if not setup or not state.get("should_trade"):
        return {
            "paper_trade_id": None,
            "position_status": "not_entered",
            "exit_reason": "Conditions not met",
        }

    import uuid
    trade_id = f"PT-{datetime.now(IST).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"

    DB.insert_trade(setup, trade_id)
    DB.log_event(trade_id, "ENTRY", json.dumps({
        "strategy": setup.strategy_name,
        "regime": setup.regime,
        "net_premium": setup.net_premium,
        "justification": state.get("strategy_justification", ""),
        "regime_analysis": state.get("regime_analysis", ""),
    }))

    print("\n" + "="*60)
    print("📋  PAPER TRADE EXECUTED")
    print("="*60)
    print(setup.summary())
    print(f"\nTrade ID : {trade_id}")
    print(f"Mode     : PAPER TRADING — no real orders placed")
    print("="*60 + "\n")

    return {
        "paper_trade_id": trade_id,
        "position_status": "open",
        "exit_reason": "",
    }


# ---------------------------------------------------------------------------
# Node: monitor_position
# ---------------------------------------------------------------------------

def node_monitor_position(state: AgentState) -> dict:
    """
    Simulate position monitoring — check P&L against exit rules.
    In Phase 1 this is a snapshot check; in Phase 2 this runs on a loop/scheduler.
    """
    trade_id = state.get("paper_trade_id")
    setup: TradeSetup = state.get("trade_setup")

    if not trade_id or not setup or state.get("position_status") != "open":
        return {}

    now_ist = datetime.now(IST).time()
    hard_exit = time(15, 15)

    # Simulated current P&L (in Phase 1: fetch fresh quote and compare to entry)
    # For now, simulate with a small random fluctuation
    import random
    simulated_pnl_pct = random.uniform(-30, 35)  # % of net premium
    current_pnl = setup.net_premium * simulated_pnl_pct / 100

    exit_reason = None

    if now_ist >= hard_exit:
        exit_reason = f"Hard exit time {hard_exit.strftime('%H:%M')} IST reached"
    elif setup.net_premium > 0:
        # Credit strategy: exit if profit target or stop loss hit
        profit_target = setup.net_premium * setup.profit_target_pct / 100
        stop_loss_trigger = -setup.net_premium * setup.stop_loss_pct / 100
        if current_pnl >= profit_target:
            exit_reason = f"Profit target hit: {simulated_pnl_pct:.1f}% gain"
        elif current_pnl <= stop_loss_trigger:
            exit_reason = f"Stop loss triggered: {simulated_pnl_pct:.1f}% loss"
    else:
        # Debit strategy
        if simulated_pnl_pct >= setup.profit_target_pct:
            exit_reason = f"Profit target hit: {simulated_pnl_pct:.1f}% gain"
        elif simulated_pnl_pct <= -setup.stop_loss_pct:
            exit_reason = f"Stop loss triggered: {simulated_pnl_pct:.1f}% loss"

    if exit_reason:
        DB.close_trade(trade_id, exit_reason, current_pnl)
        DB.log_event(trade_id, "EXIT", json.dumps({
            "reason": exit_reason,
            "pnl": current_pnl,
            "pnl_pct": simulated_pnl_pct,
        }))
        print(f"\n[EXIT] Trade {trade_id} | Reason: {exit_reason} | P&L: ₹{current_pnl:+.0f}")
        return {
            "position_status": "closed",
            "exit_reason": exit_reason,
            "final_pnl": current_pnl,
        }

    # Position still open
    logger.info(f"[monitor] {trade_id} open | Simulated P&L: ₹{current_pnl:+.0f} ({simulated_pnl_pct:.1f}%)")
    return {"final_pnl": current_pnl}


# ---------------------------------------------------------------------------
# Edge routing
# ---------------------------------------------------------------------------

def route_after_fetch(state: AgentState) -> str:
    if state.get("error"):
        return END
    return "analyse_regime"

def route_after_analyse(state: AgentState) -> str:
    if not state.get("should_trade", True):
        return END
    return "select_strategy"

def route_after_select(state: AgentState) -> str:
    if not state.get("should_trade", True) or state.get("selected_strategy_name") == "none":
        return END
    return "pick_strikes"

def route_after_strikes(state: AgentState) -> str:
    if not state.get("trade_setup") or not state.get("should_trade", True):
        return END
    return "validate_risk"

def route_after_validate(state: AgentState) -> str:
    if not state.get("should_trade", True):
        return END
    return "paper_execute"

def route_after_execute(state: AgentState) -> str:
    if state.get("position_status") == "open":
        return "monitor_position"
    return END


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_trading_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("fetch_data",       node_fetch_data)
    graph.add_node("analyse_regime",   node_analyse_regime)
    graph.add_node("select_strategy",  node_select_strategy)
    graph.add_node("pick_strikes",     node_pick_strikes)
    graph.add_node("validate_risk",    node_validate_risk)
    graph.add_node("paper_execute",    node_paper_execute)
    graph.add_node("monitor_position", node_monitor_position)

    graph.set_entry_point("fetch_data")
    graph.add_conditional_edges("fetch_data",       route_after_fetch)
    graph.add_conditional_edges("analyse_regime",   route_after_analyse)
    graph.add_conditional_edges("select_strategy",  route_after_select)
    graph.add_conditional_edges("pick_strikes",     route_after_strikes)
    graph.add_conditional_edges("validate_risk",    route_after_validate)
    graph.add_conditional_edges("paper_execute",    route_after_execute)
    graph.add_edge("monitor_position", END)

    return graph.compile()


TRADING_AGENT = build_trading_graph()