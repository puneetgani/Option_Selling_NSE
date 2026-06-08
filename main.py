"""
Options Trading Bot — Main Runner
----------------------------------
Phase 1: Paper Trading

Run modes:
  python main.py run          — execute one full trading session now
  python main.py schedule     — run on IST market schedule (9:30 AM daily)
  python main.py status       — show today's paper trades from DB
  python main.py backtest     — run mock sessions over N days
  python main.py collect-history — backfill last N trading days from Kite
"""

import argparse
import json
import logging
import sqlite3
import sys
import time
from datetime import datetime

import pytz

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/bot.log", mode="a"),
    ],
)
logger = logging.getLogger("main")
IST = pytz.timezone("Asia/Kolkata")


def run_session(symbol: str = "NIFTY") -> dict:
    """Execute one complete trading session for a given instrument."""
    from agents.trading_agent import TRADING_AGENT

    logger.info(f"=== Starting trading session: {symbol} ===")
    initial_state = {
        "symbol": symbol,
        "run_timestamp": datetime.now(IST).isoformat(),
        "chain": None,
        "market_context": None,
        "regime_analysis": "",
        "selected_strategy_name": "",
        "strategy_justification": "",
        "trade_setup": None,
        "paper_trade_id": None,
        "position_status": "not_entered",
        "exit_reason": "",
        "final_pnl": 0.0,
        "messages": [],
        "error": None,
        "should_trade": True,
    }

    final_state = TRADING_AGENT.invoke(initial_state)

    logger.info(f"Session complete | Status: {final_state.get('position_status')} "
                f"| P&L: ₹{final_state.get('final_pnl', 0):+.0f}")
    return final_state


def show_status():
    """Print today's paper trades from SQLite."""
    from config.settings import CONFIG
    conn = sqlite3.connect(CONFIG.db_path)
    conn.row_factory = sqlite3.Row

    print("\n" + "="*70)
    print("📊  PAPER TRADE STATUS")
    print("="*70)

    trades = conn.execute(
        "SELECT * FROM paper_trades ORDER BY entry_time DESC LIMIT 10"
    ).fetchall()

    if not trades:
        print("No paper trades found yet.")
    else:
        for t in trades:
            pnl_str = f"₹{t['realized_pnl']:+.0f}" if t["realized_pnl"] is not None else "—"
            print(f"  {t['id']}  |  {t['symbol']} {t['strategy']:<20}  |  "
                  f"status={t['status']:<6}  |  pnl={pnl_str:<10}  |  "
                  f"entered={t['entry_time'][:16]}")

    # Daily P&L
    today = datetime.now(IST).strftime("%Y-%m-%d")
    row = conn.execute(
        "SELECT SUM(realized_pnl) as total FROM paper_trades WHERE entry_time LIKE ? AND status='closed'",
        (f"{today}%",)
    ).fetchone()
    total = row["total"] or 0
    print(f"\n  Daily realised P&L ({today}): ₹{total:+.0f}")
    print("="*70 + "\n")


def collect_history(symbol: str = "NIFTY", days: int = 5):
    """Backfill market_snapshots from Kite historical API (last N trading days)."""
    from config.settings import CONFIG
    from data.kite_pipeline import KiteDataPipeline

    print(f"\n{'='*60}")
    print(f"COLLECT HISTORY: {symbol} — last {days} trading day(s)")
    print(f"{'='*60}\n")

    pipeline = KiteDataPipeline(CONFIG.kite, CONFIG.db_path)
    saved = pipeline.collect_historical(symbol, days=days)
    print(f"\nSaved {len(saved)} snapshot(s) to {CONFIG.db_path}")
    if saved:
        print(f"Snapshot IDs: {saved}")
    print()


def run_backtest(symbol: str = "NIFTY", days: int = 5):
    """
    Run N simulated sessions in succession (mock data mode).
    Useful for validating strategy logic before live trading.
    """
    from agents.trading_agent import TRADING_AGENT

    print(f"\n{'='*60}")
    print(f"BACKTEST: {days} sessions for {symbol}")
    print(f"{'='*60}\n")

    results = []
    for i in range(days):
        print(f"\n--- Session {i+1}/{days} ---")
        state = run_session(symbol)
        results.append({
            "session": i + 1,
            "strategy": state.get("selected_strategy_name", "none"),
            "status": state.get("position_status"),
            "pnl": state.get("final_pnl", 0),
            "exit_reason": state.get("exit_reason", ""),
        })

    # Summary
    wins = [r for r in results if r["pnl"] > 0]
    losses = [r for r in results if r["pnl"] < 0]
    total_pnl = sum(r["pnl"] for r in results)

    print(f"\n{'='*60}")
    print("BACKTEST SUMMARY")
    print(f"{'='*60}")
    print(f"Sessions  : {days}")
    print(f"Traded    : {len([r for r in results if r['status'] != 'not_entered'])}")
    print(f"Wins      : {len(wins)}  |  Losses: {len(losses)}")
    print(f"Win rate  : {len(wins)/max(1,len(results))*100:.0f}%")
    print(f"Total P&L : ₹{total_pnl:+,.0f}")
    print()
    for r in results:
        print(f"  S{r['session']:02d}  {r['strategy']:<22}  {r['status']:<12}  ₹{r['pnl']:+8.0f}  {r['exit_reason']}")
    print()


def schedule_daily(symbols: list[str]):
    """
    Schedule bot to run at 9:30 AM IST each day.
    Uses a simple polling loop — replace with APScheduler or cron in production.
    """
    from datetime import time as dt_time
    TARGET_TIME = dt_time(9, 30)
    logger.info(f"Scheduler started. Will run at {TARGET_TIME} IST daily for: {symbols}")

    while True:
        now = datetime.now(IST)
        if now.weekday() >= 5:  # Skip Saturday (5) and Sunday (6)
            logger.info("Weekend — sleeping 1 hour.")
            time.sleep(3600)
            continue

        if now.time().hour == TARGET_TIME.hour and now.time().minute == TARGET_TIME.minute:
            for sym in symbols:
                try:
                    run_session(sym)
                except Exception as e:
                    logger.error(f"Session failed for {sym}: {e}")
            time.sleep(70)  # Prevent double-trigger within same minute
        else:
            time.sleep(30)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    os.makedirs("logs", exist_ok=True)

    parser = argparse.ArgumentParser(description="NSE Options Trading Bot — Phase 1")
    parser.add_argument(
        "command",
        choices=["run", "schedule", "status", "backtest", "collect-history"],
        help="Command to execute",
    )
    parser.add_argument("--symbol", default="NIFTY", choices=["NIFTY", "BANKNIFTY"],
                        help="Instrument to trade (default: NIFTY)")
    parser.add_argument("--days", type=int, default=5,
                        help="Backtest sessions or historical trading days (default: 5)")

    args = parser.parse_args()

    if args.command == "run":
        run_session(args.symbol)

    elif args.command == "schedule":
        schedule_daily([args.symbol])

    elif args.command == "status":
        show_status()

    elif args.command == "backtest":
        run_backtest(args.symbol, args.days)

    elif args.command == "collect-history":
        collect_history(args.symbol, args.days)