"""
Kite Connect Data Pipeline
--------------------------
Fetches live option chain data, computes IV rank, PCR, max pain,
OI concentration, and Greeks for NIFTY / BANKNIFTY.

In Phase 1 (paper trading), all data flows through this module but
no orders are placed — the bot only logs decisions.
"""

import json
import logging
import math
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta, time as dt_time
from typing import Optional, Tuple, List
import pytz

logger = logging.getLogger(__name__)
IST = pytz.timezone("Asia/Kolkata")
# Kite rate limit ~3 requests/sec for historical API
_HISTORICAL_REQUEST_DELAY_SEC = 0.35

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class OptionContract:
    symbol: str
    expiry: date
    strike: float
    option_type: str          # "CE" or "PE"
    last_price: float
    bid: float
    ask: float
    oi: int
    volume: int
    iv: float                 # Implied Volatility (annualised %)
    delta: float
    gamma: float
    theta: float
    vega: float
    intrinsic_value: float
    time_value: float

    @property
    def mid_price(self) -> float:
        return (self.bid + self.ask) / 2 if self.bid and self.ask else self.last_price

    @property
    def spread_pct(self) -> float:
        if self.mid_price == 0:
            return 999.0
        return (self.ask - self.bid) / self.mid_price * 100


@dataclass
class OptionChainSnapshot:
    symbol: str                          # e.g. "NIFTY"
    underlying_price: float
    expiry: date
    timestamp: datetime
    calls: list[OptionContract] = field(default_factory=list)
    puts: list[OptionContract] = field(default_factory=list)

    # Computed metrics
    iv_rank: float = 0.0                 # 0–100: percentile of current IV vs 52w range
    iv_percentile: float = 0.0
    pcr_oi: float = 0.0                  # Put-Call Ratio by Open Interest
    pcr_volume: float = 0.0
    max_pain_strike: float = 0.0
    atm_strike: float = 0.0
    atm_iv: float = 0.0                  # ATM straddle IV (avg of CE+PE)
    vix: float = 0.0

    def get_atm_contracts(self) -> tuple[Optional[OptionContract], Optional[OptionContract]]:
        """Return ATM call and put contracts."""
        atm = self.atm_strike
        ce = next((c for c in self.calls if c.strike == atm), None)
        pe = next((p for p in self.puts if p.strike == atm), None)
        return ce, pe

    def get_contracts_by_delta(
        self, target_delta: float, option_type: str
    ) -> Optional[OptionContract]:
        """Find contract closest to target delta magnitude."""
        pool = self.calls if option_type == "CE" else self.puts
        candidates = [c for c in pool if c.oi > 0 and c.volume > 0]
        if not candidates:
            return None
        return min(candidates, key=lambda c: abs(abs(c.delta) - target_delta))


@dataclass
class MarketContext:
    """Aggregated market-level context for regime detection."""
    symbol: str
    timestamp: datetime
    underlying_price: float
    vix: float
    iv_rank: float
    iv_percentile: float
    pcr_oi: float
    pcr_volume: float
    max_pain_strike: float
    atm_strike: float
    atm_iv: float
    # Technical indicators
    ema_9: float = 0.0
    ema_21: float = 0.0
    rsi_14: float = 50.0
    # Derived signals
    trend_direction: str = "neutral"     # "bullish", "bearish", "neutral"
    iv_regime: str = "normal"            # "high", "normal", "low"
    market_regime: str = "unknown"       # "rangebound", "trending_up", "trending_down", "event"
    days_to_expiry: int = 0


# ---------------------------------------------------------------------------
# Market data persistence
# ---------------------------------------------------------------------------

def _contract_to_dict(contract: OptionContract) -> dict:
    return {
        "symbol": contract.symbol,
        "expiry": contract.expiry.isoformat(),
        "strike": contract.strike,
        "option_type": contract.option_type,
        "last_price": contract.last_price,
        "bid": contract.bid,
        "ask": contract.ask,
        "oi": contract.oi,
        "volume": contract.volume,
        "iv": contract.iv,
        "delta": contract.delta,
        "gamma": contract.gamma,
        "theta": contract.theta,
        "vega": contract.vega,
        "intrinsic_value": contract.intrinsic_value,
        "time_value": contract.time_value,
    }


class MarketDataStore:
    """Persist option chain snapshots and IV history to SQLite."""

    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS market_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                expiry TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                source TEXT NOT NULL,
                underlying_price REAL,
                vix REAL,
                iv_rank REAL,
                iv_percentile REAL,
                pcr_oi REAL,
                pcr_volume REAL,
                max_pain_strike REAL,
                atm_strike REAL,
                atm_iv REAL,
                trend_direction TEXT,
                iv_regime TEXT,
                market_regime TEXT,
                days_to_expiry INTEGER,
                ema_9 REAL,
                ema_21 REAL,
                rsi_14 REAL,
                calls_json TEXT NOT NULL,
                puts_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_market_snapshots_symbol_time
                ON market_snapshots (symbol, fetched_at DESC);

            CREATE TABLE IF NOT EXISTS iv_history (
                symbol TEXT NOT NULL,
                recorded_date TEXT NOT NULL,
                atm_iv REAL NOT NULL,
                PRIMARY KEY (symbol, recorded_date)
            );
        """)
        self.conn.commit()

    def save_snapshot(
        self,
        chain: OptionChainSnapshot,
        ctx: MarketContext,
        source: str,
    ) -> int:
        calls_json = json.dumps([_contract_to_dict(c) for c in chain.calls])
        puts_json = json.dumps([_contract_to_dict(p) for p in chain.puts])
        fetched_at = chain.timestamp.isoformat()

        cursor = self.conn.execute(
            """
            INSERT INTO market_snapshots (
                symbol, expiry, fetched_at, source,
                underlying_price, vix, iv_rank, iv_percentile,
                pcr_oi, pcr_volume, max_pain_strike, atm_strike, atm_iv,
                trend_direction, iv_regime, market_regime, days_to_expiry,
                ema_9, ema_21, rsi_14, calls_json, puts_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                chain.symbol,
                chain.expiry.isoformat(),
                fetched_at,
                source,
                chain.underlying_price,
                chain.vix,
                chain.iv_rank,
                chain.iv_percentile,
                chain.pcr_oi,
                chain.pcr_volume,
                chain.max_pain_strike,
                chain.atm_strike,
                chain.atm_iv,
                ctx.trend_direction,
                ctx.iv_regime,
                ctx.market_regime,
                ctx.days_to_expiry,
                ctx.ema_9,
                ctx.ema_21,
                ctx.rsi_14,
                calls_json,
                puts_json,
            ),
        )
        self.conn.commit()
        row_id = cursor.lastrowid
        logger.info(
            f"[DB] Market snapshot saved id={row_id} | {chain.symbol} "
            f"{chain.expiry} | {len(chain.calls)} CE + {len(chain.puts)} PE"
        )
        return row_id

    def load_iv_history(self, symbol: str) -> list[float]:
        rows = self.conn.execute(
            "SELECT atm_iv FROM iv_history WHERE symbol=? ORDER BY recorded_date",
            (symbol,),
        ).fetchall()
        return [row[0] for row in rows]

    def save_iv_daily(self, symbol: str, atm_iv: float, recorded_date: Optional[date] = None):
        recorded_date = recorded_date or date.today()
        self.conn.execute(
            "INSERT OR REPLACE INTO iv_history (symbol, recorded_date, atm_iv) VALUES (?,?,?)",
            (symbol, recorded_date.isoformat(), atm_iv),
        )
        self.conn.commit()

    def has_snapshot_for_date(
        self, symbol: str, day: date, source: Optional[str] = None
    ) -> bool:
        query = "SELECT 1 FROM market_snapshots WHERE symbol=? AND fetched_at LIKE ?"
        params: list = [symbol, f"{day.isoformat()}%"]
        if source:
            query += " AND source=?"
            params.append(source)
        return self.conn.execute(query, params).fetchone() is not None


# ---------------------------------------------------------------------------
# Kite Connect client wrapper
# ---------------------------------------------------------------------------

class KiteDataPipeline:
    """
    Wraps KiteConnect to provide structured option chain data.
    Falls back to mock data when access token is not configured,
    enabling dry-run / paper-trade development.
    """

    def __init__(self, config, db_path: Optional[str] = None):
        self.config = config
        self._kite = None
        self._mock_mode = True
        self._52w_iv_history: dict[str, list[float]] = {}  # symbol → daily ATM IV list
        self._chain_cache: dict[tuple[str, date], OptionChainSnapshot] = {}

        if db_path is None:
            from config.settings import CONFIG
            db_path = CONFIG.db_path
        self._store = MarketDataStore(db_path)

        self._init_kite()
        for symbol in ("NIFTY", "BANKNIFTY"):
            self._52w_iv_history[symbol] = self._store.load_iv_history(symbol)

    def _init_kite(self):
        """Initialise Kite SDK if credentials are present."""
        try:
            from kiteconnect import KiteConnect
            if not self.config.api_key or not self.config.access_token:
                logger.warning("Kite credentials missing — running in MOCK mode.")
                return
            self._kite = KiteConnect(api_key=self.config.api_key)
            self._kite.set_access_token(self.config.access_token)
            logger.info("Kite Connect initialised (live data).")
            self._mock_mode = False
        except ImportError:
            logger.warning("kiteconnect not installed — running in MOCK mode.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_option_chain(self, symbol: str, expiry: date) -> OptionChainSnapshot:
        """
        Fetch and enrich the full option chain for a symbol + expiry.
        Returns a structured OptionChainSnapshot with all computed metrics.
        """
        cache_key = (symbol, expiry)
        if cache_key in self._chain_cache:
            return self._chain_cache[cache_key]

        if self._mock_mode:
            chain = self._mock_option_chain(symbol, expiry)
        else:
            chain = self._fetch_live_chain(symbol, expiry)

        self._chain_cache[cache_key] = chain
        return chain

    def get_market_context(self, symbol: str, expiry: date) -> MarketContext:
        """Fetch option chain, compute market context, and persist to DB."""
        _, ctx, _ = self.get_market_data(symbol, expiry)
        return ctx

    def get_market_data(
        self, symbol: str, expiry: Optional[date] = None
    ) -> Tuple[OptionChainSnapshot, MarketContext, date]:
        """Fetch chain + context in one call (single Kite fetch, one DB write)."""
        expiry = expiry or self.get_nearest_expiry(symbol)
        chain = self.get_option_chain(symbol, expiry)
        if chain.atm_iv > 0:
            self.update_iv_history(chain.symbol, chain.atm_iv)
            self._compute_chain_metrics(chain)
        ctx = self._build_market_context(chain)
        source = "mock" if self._mock_mode else "live"
        self._store.save_snapshot(chain, ctx, source)
        return chain, ctx, expiry

    def get_vix(self) -> float:
        """Fetch India VIX."""
        if self._mock_mode:
            return 14.5
        try:
            data = self._kite.quote(["NSE:INDIA VIX"])
            return data["NSE:INDIA VIX"]["last_price"]
        except Exception as e:
            logger.error(f"VIX fetch failed: {e}")
            return 0.0

    def get_nearest_expiry(self, symbol: str, as_of: Optional[date] = None) -> date:
        """Get the nearest weekly/monthly expiry on or after as_of (default: today)."""
        as_of = as_of or date.today()
        if self._mock_mode:
            return self._mock_nearest_expiry()
        try:
            return self._nearest_expiry_from_instruments(symbol, as_of)
        except Exception as e:
            logger.error(f"Expiry fetch failed: {e}")
            return self._mock_nearest_expiry()

    @staticmethod
    def _last_trading_days(count: int, include_today: bool = False) -> List[date]:
        """Return the last N weekdays (Mon–Fri), oldest first."""
        days: List[date] = []
        cursor = date.today() if include_today else date.today() - timedelta(days=1)
        while len(days) < count:
            if cursor.weekday() < 5:
                days.append(cursor)
            cursor -= timedelta(days=1)
        return sorted(days)

    def collect_historical(
        self, symbol: str, days: int = 5, skip_existing: bool = True
    ) -> List[int]:
        """
        Backfill market_snapshots from Kite historical API (daily OHLC + OI).

        One day candle per contract; ~3 req/sec rate limit applies.
        OI history is only available for contracts that were active on that date.
        """
        if self._mock_mode:
            raise RuntimeError(
                "Historical collection requires KITE_API_KEY and KITE_ACCESS_TOKEN."
            )

        saved_ids: List[int] = []
        for day in self._last_trading_days(days, include_today=False):
            if skip_existing and self._store.has_snapshot_for_date(
                symbol, day, source="kite_historical"
            ):
                logger.info(f"Skip {symbol} {day} — already in DB")
                continue

            logger.info(f"Collecting {symbol} for {day}...")
            snapshot_id = self._collect_historical_day(symbol, day)
            if snapshot_id:
                saved_ids.append(snapshot_id)

        logger.info(f"Historical collect done: {len(saved_ids)} new snapshot(s) for {symbol}")
        return saved_ids

    def _collect_historical_day(self, symbol: str, day: date) -> Optional[int]:
        spot_candle = self._historical_day_candle(self._index_token(symbol), day)
        if not spot_candle:
            logger.warning(f"No index candle for {symbol} on {day}")
            return None

        spot = float(spot_candle["close"])
        vix = 0.0
        try:
            vix_candle = self._historical_day_candle(self._vix_token(), day)
            if vix_candle:
                vix = float(vix_candle["close"])
        except ValueError:
            logger.warning("INDIA VIX instrument not found — VIX will be 0")

        expiry = self._nearest_expiry_from_instruments(symbol, day)
        chain = self._fetch_historical_chain(symbol, expiry, day, spot, vix)
        if not chain.calls and not chain.puts:
            logger.warning(f"No option candles for {symbol} expiry {expiry} on {day}")
            return None

        self._52w_iv_history[symbol] = self._store.load_iv_history(symbol)
        self._compute_chain_metrics(chain)
        if chain.atm_iv > 0:
            self._store.save_iv_daily(symbol, chain.atm_iv, day)
            self._52w_iv_history[symbol] = self._store.load_iv_history(symbol)
            self._compute_chain_metrics(chain)

        ctx = self._build_market_context(chain)
        return self._store.save_snapshot(chain, ctx, "kite_historical")

    def _nearest_expiry_from_instruments(self, symbol: str, as_of: date) -> date:
        instruments = self._kite.instruments("NFO")
        expiries = sorted(
            i["expiry"]
            for i in instruments
            if i["name"] == symbol and i["instrument_type"] in ("CE", "PE")
        )
        if not expiries:
            raise ValueError(f"No NFO expiries found for {symbol}")
        future = [e for e in expiries if e >= as_of]
        return future[0] if future else expiries[-1]

    def _index_token(self, symbol: str) -> int:
        tradingsymbol = {"NIFTY": "NIFTY 50", "BANKNIFTY": "BANKNIFTY"}.get(symbol, symbol)
        for inst in self._kite.instruments("NSE"):
            if inst.get("tradingsymbol") == tradingsymbol:
                return inst["instrument_token"]
        raise ValueError(f"NSE index not found: {tradingsymbol}")

    def _vix_token(self) -> int:
        for inst in self._kite.instruments("NSE"):
            if inst.get("tradingsymbol") == "INDIA VIX":
                return inst["instrument_token"]
        raise ValueError("INDIA VIX instrument not found")

    def _historical_day_candle(self, instrument_token: int, day: date) -> Optional[dict]:
        time.sleep(_HISTORICAL_REQUEST_DELAY_SEC)
        try:
            candles = self._kite.historical_data(
                instrument_token, day, day, "day", continuous=False, oi=True
            )
            return candles[0] if candles else None
        except Exception as e:
            logger.warning(f"Historical API failed token={instrument_token} day={day}: {e}")
            return None

    def _fetch_historical_chain(
        self, symbol: str, expiry: date, as_of: date, spot: float, vix: float
    ) -> OptionChainSnapshot:
        instruments = self._kite.instruments("NFO")
        chain_instruments = [
            i for i in instruments
            if i["name"] == symbol
            and i["expiry"] == expiry
            and i["instrument_type"] in ("CE", "PE")
        ]
        dte = max(1, (expiry - as_of).days)
        calls, puts = [], []

        for inst in chain_instruments:
            candle = self._historical_day_candle(inst["instrument_token"], as_of)
            if not candle:
                continue
            price = float(candle.get("close") or 0)
            if price <= 0:
                continue

            opt_type = inst["instrument_type"]
            strike = float(inst["strike"])
            intrinsic = (
                max(0.0, spot - strike) if opt_type == "CE" else max(0.0, strike - spot)
            )
            contract = OptionContract(
                symbol=inst["tradingsymbol"],
                expiry=inst["expiry"],
                strike=strike,
                option_type=opt_type,
                last_price=price,
                bid=round(price * 0.99, 1),
                ask=round(price * 1.01, 1),
                oi=int(candle.get("oi") or 0),
                volume=int(candle.get("volume") or 0),
                iv=self._compute_iv(price, spot, strike, opt_type, dte),
                delta=0.0,
                gamma=0.0,
                theta=0.0,
                vega=0.0,
                intrinsic_value=round(intrinsic, 2),
                time_value=round(max(0.0, price - intrinsic), 2),
            )
            self._fill_greeks(contract, spot, dte)
            if opt_type == "CE":
                calls.append(contract)
            else:
                puts.append(contract)

        calls.sort(key=lambda c: c.strike)
        puts.sort(key=lambda p: p.strike)
        ts = IST.localize(datetime.combine(as_of, dt_time(9, 30)))

        return OptionChainSnapshot(
            symbol=symbol,
            underlying_price=round(spot, 2),
            expiry=expiry,
            timestamp=ts,
            calls=calls,
            puts=puts,
            vix=round(vix, 2),
        )

    # ------------------------------------------------------------------
    # Live Kite data fetch
    # ------------------------------------------------------------------

    def _fetch_live_chain(self, symbol: str, expiry: date) -> OptionChainSnapshot:
        """Pull live data from Kite and build OptionChainSnapshot."""
        try:
            # 1. Get all NFO instruments for this symbol+expiry
            instruments = self._kite.instruments("NFO")
            chain_instruments = [
                i for i in instruments
                if i["name"] == symbol
                and i["expiry"] == expiry
                and i["instrument_type"] in ("CE", "PE")
            ]

            # 2. Get underlying spot price
            underlying_token = f"NSE:{symbol} 50" if symbol == "NIFTY" else f"NSE:{symbol}"
            spot_data = self._kite.quote([underlying_token])
            spot_price = spot_data[underlying_token]["last_price"]

            # 3. Build trading symbols for batch quote fetch
            tokens = [f"NFO:{i['tradingsymbol']}" for i in chain_instruments]
            # Kite allows max 500 symbols per call
            quote_data = {}
            for i in range(0, len(tokens), 499):
                batch = tokens[i:i+499]
                quote_data.update(self._kite.quote(batch))

            # 4. Parse into OptionContract objects
            calls, puts = [], []
            for inst in chain_instruments:
                ts = f"NFO:{inst['tradingsymbol']}"
                q = quote_data.get(ts)
                if not q:
                    continue
                ohlc = q.get("ohlc", {})
                contract = OptionContract(
                    symbol=inst["tradingsymbol"],
                    expiry=inst["expiry"],
                    strike=inst["strike"],
                    option_type=inst["instrument_type"],
                    last_price=q.get("last_price", 0),
                    bid=q.get("depth", {}).get("buy", [{}])[0].get("price", 0),
                    ask=q.get("depth", {}).get("sell", [{}])[0].get("price", 0),
                    oi=q.get("oi", 0),
                    volume=q.get("volume", 0),
                    iv=self._compute_iv(
                        q.get("last_price", 0),
                        spot_price,
                        inst["strike"],
                        inst["instrument_type"],
                        (expiry - date.today()).days
                    ),
                    delta=0.0, gamma=0.0, theta=0.0, vega=0.0,  # computed below
                    intrinsic_value=max(0, spot_price - inst["strike"]) if inst["instrument_type"] == "CE"
                                    else max(0, inst["strike"] - spot_price),
                    time_value=max(0, q.get("last_price", 0) - max(0, spot_price - inst["strike"]))
                )
                # Compute Greeks with BSM approximation
                self._fill_greeks(contract, spot_price, (expiry - date.today()).days)
                if inst["instrument_type"] == "CE":
                    calls.append(contract)
                else:
                    puts.append(contract)

            calls.sort(key=lambda c: c.strike)
            puts.sort(key=lambda p: p.strike)

            snapshot = OptionChainSnapshot(
                symbol=symbol,
                underlying_price=spot_price,
                expiry=expiry,
                timestamp=datetime.now(IST),
                calls=calls,
                puts=puts,
                vix=self.get_vix(),
            )
            self._compute_chain_metrics(snapshot)
            return snapshot

        except Exception as e:
            logger.error(f"Live chain fetch failed for {symbol}: {e}")
            return self._mock_option_chain(symbol, expiry)

    # ------------------------------------------------------------------
    # Computed metrics
    # ------------------------------------------------------------------

    def _compute_chain_metrics(self, snap: OptionChainSnapshot):
        """Compute ATM strike, PCR, max pain, IV rank in-place."""
        # ATM strike = nearest strike to spot
        all_strikes = sorted(set(c.strike for c in snap.calls))
        if not all_strikes:
            return
        snap.atm_strike = min(all_strikes, key=lambda s: abs(s - snap.underlying_price))

        # ATM IV (average of CE + PE ATM)
        atm_ce = next((c for c in snap.calls if c.strike == snap.atm_strike), None)
        atm_pe = next((p for p in snap.puts if p.strike == snap.atm_strike), None)
        if atm_ce and atm_pe:
            snap.atm_iv = (atm_ce.iv + atm_pe.iv) / 2

        # PCR
        total_put_oi = sum(p.oi for p in snap.puts)
        total_call_oi = sum(c.oi for c in snap.calls)
        snap.pcr_oi = total_put_oi / total_call_oi if total_call_oi else 0

        total_put_vol = sum(p.volume for p in snap.puts)
        total_call_vol = sum(c.volume for c in snap.calls)
        snap.pcr_volume = total_put_vol / total_call_vol if total_call_vol else 0

        # Max pain: strike where total option buyers lose maximum
        snap.max_pain_strike = self._compute_max_pain(snap)

        # IV rank (using stored history; needs 2+ distinct values for a real range)
        iv_history = self._52w_iv_history.get(snap.symbol, [])
        if len(iv_history) >= 2 and snap.atm_iv > 0:
            iv_min = min(iv_history)
            iv_max = max(iv_history)
            if iv_max > iv_min:
                snap.iv_rank = (snap.atm_iv - iv_min) / (iv_max - iv_min) * 100
                snap.iv_percentile = (
                    sum(1 for v in iv_history if v < snap.atm_iv) / len(iv_history) * 100
                )
            else:
                snap.iv_rank, snap.iv_percentile = self._vix_iv_proxy(snap)
        else:
            snap.iv_rank, snap.iv_percentile = self._vix_iv_proxy(snap)

    @staticmethod
    def _vix_iv_proxy(snap: OptionChainSnapshot) -> Tuple[float, float]:
        """Rough IV rank / percentile from VIX when 52-week history is insufficient."""
        rank = min(100.0, snap.vix * 4) if snap.vix else 50.0
        return rank, rank

    def _compute_max_pain(self, snap: OptionChainSnapshot) -> float:
        """
        Max pain = strike where total payout to option holders is minimised.
        For each potential expiry strike K:
          loss = Σ_calls max(0, K - strike_i) * OI_i + Σ_puts max(0, strike_j - K) * OI_j
        """
        strikes = sorted(set(c.strike for c in snap.calls))
        min_pain, max_pain_strike = float("inf"), strikes[0] if strikes else 0

        for k in strikes:
            call_pain = sum(max(0, k - c.strike) * c.oi for c in snap.calls)
            put_pain = sum(max(0, p.strike - k) * p.oi for p in snap.puts)
            total = call_pain + put_pain
            if total < min_pain:
                min_pain = total
                max_pain_strike = k

        return max_pain_strike

    def _build_market_context(self, chain: OptionChainSnapshot) -> MarketContext:
        """Convert a chain snapshot into a MarketContext for the strategy agent."""
        as_of = chain.timestamp.date()
        dte = (chain.expiry - as_of).days

        # Regime classification (will be refined by LLM agent)
        if chain.iv_rank >= 60:
            iv_regime = "high"
        elif chain.iv_rank <= 40:
            iv_regime = "low"
        else:
            iv_regime = "normal"

        # Trend via PCR heuristic (LLM agent will refine with technicals)
        if chain.pcr_oi > 1.3:
            trend = "bullish"   # heavy put writing = market expects support
        elif chain.pcr_oi < 0.7:
            trend = "bearish"
        else:
            trend = "neutral"

        # Rough regime label
        if iv_regime == "high" and trend == "neutral":
            regime = "rangebound"
        elif trend == "bullish":
            regime = "trending_up"
        elif trend == "bearish":
            regime = "trending_down"
        else:
            regime = "rangebound"

        return MarketContext(
            symbol=chain.symbol,
            timestamp=chain.timestamp,
            underlying_price=chain.underlying_price,
            vix=chain.vix,
            iv_rank=chain.iv_rank,
            iv_percentile=chain.iv_percentile,
            pcr_oi=chain.pcr_oi,
            pcr_volume=chain.pcr_volume,
            max_pain_strike=chain.max_pain_strike,
            atm_strike=chain.atm_strike,
            atm_iv=chain.atm_iv,
            trend_direction=trend,
            iv_regime=iv_regime,
            market_regime=regime,
            days_to_expiry=dte,
        )

    # ------------------------------------------------------------------
    # BSM Greeks (lightweight, no scipy dependency for Phase 1)
    # ------------------------------------------------------------------

    @staticmethod
    def _norm_cdf(x: float) -> float:
        """Approximation of standard normal CDF (Abramowitz & Stegun)."""
        a = (1 + 0.2316419 * abs(x)) ** -1
        poly = a * (0.319381530 + a * (-0.356563782 + a * (1.781477937 + a * (-1.821255978 + a * 1.330274429))))
        cdf = 1 - (1 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * x ** 2) * poly
        return cdf if x >= 0 else 1 - cdf

    @staticmethod
    def _norm_pdf(x: float) -> float:
        return math.exp(-0.5 * x ** 2) / math.sqrt(2 * math.pi)

    def _compute_iv(self, price: float, spot: float, strike: float,
                    opt_type: str, dte: int, r: float = 0.065) -> float:
        """Newton-Raphson IV solver."""
        if price <= 0 or spot <= 0 or strike <= 0 or dte <= 0:
            return 0.0
        T = dte / 365.0
        sigma = 0.20  # initial guess
        for _ in range(50):
            d1 = (math.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            if opt_type == "CE":
                bs_price = spot * self._norm_cdf(d1) - strike * math.exp(-r * T) * self._norm_cdf(d2)
            else:
                bs_price = strike * math.exp(-r * T) * self._norm_cdf(-d2) - spot * self._norm_cdf(-d1)
            vega = spot * math.sqrt(T) * self._norm_pdf(d1)
            diff = bs_price - price
            if abs(diff) < 0.001:
                break
            if vega < 1e-10:
                break
            sigma -= diff / vega
            sigma = max(0.001, min(sigma, 5.0))
        return round(sigma * 100, 2)

    def _fill_greeks(self, contract: OptionContract, spot: float, dte: int, r: float = 0.065):
        """Compute and fill BSM Greeks on a contract object."""
        if contract.iv <= 0 or dte <= 0:
            return
        T = dte / 365.0
        sigma = contract.iv / 100
        try:
            d1 = (math.log(spot / contract.strike) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            pdf_d1 = self._norm_pdf(d1)
            if contract.option_type == "CE":
                contract.delta = round(self._norm_cdf(d1), 4)
            else:
                contract.delta = round(self._norm_cdf(d1) - 1, 4)
            contract.gamma = round(pdf_d1 / (spot * sigma * math.sqrt(T)), 6)
            contract.theta = round(
                (-spot * pdf_d1 * sigma / (2 * math.sqrt(T))
                 - r * contract.strike * math.exp(-r * T) * (
                     self._norm_cdf(d2) if contract.option_type == "CE" else self._norm_cdf(-d2)
                 )) / 365,
                4
            )
            contract.vega = round(spot * math.sqrt(T) * pdf_d1 / 100, 4)
        except (ValueError, ZeroDivisionError):
            pass

    def update_iv_history(self, symbol: str, iv: float):
        """Persist today's ATM IV and refresh in-memory 52-week history."""
        self._store.save_iv_daily(symbol, iv, date.today())
        history = self._store.load_iv_history(symbol)
        self._52w_iv_history[symbol] = history[-252:]

    # ------------------------------------------------------------------
    # Mock data (Phase 1 dev / CI mode)
    # ------------------------------------------------------------------

    def _mock_nearest_expiry(self) -> date:
        from datetime import timedelta
        today = date.today()
        # Next Thursday
        days_ahead = (3 - today.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        return today + timedelta(days=days_ahead)

    def _mock_option_chain(self, symbol: str, expiry: date) -> OptionChainSnapshot:
        """
        Realistic synthetic option chain for NIFTY around 24,500.
        Used for paper trading and development when live keys are absent.
        """
        import random
        random.seed(int(datetime.now().timestamp()) // 300)  # stable per 5-min window

        spot = {"NIFTY": 24480.0, "BANKNIFTY": 52300.0}.get(symbol, 24480.0)
        spot += random.uniform(-80, 80)
        vix = random.uniform(13.0, 18.0)
        dte = max(1, (expiry - date.today()).days)
        atm = round(spot / 50) * 50  # NIFTY strikes in 50-pt intervals

        calls, puts = [], []
        for strike_offset in range(-15, 16):
            strike = atm + strike_offset * 50
            for opt_type in ("CE", "PE"):
                # Generate realistic premiums
                intrinsic = max(0, spot - strike) if opt_type == "CE" else max(0, strike - spot)
                time_val = max(0, (vix / 100) * spot * math.sqrt(dte / 365) * random.uniform(0.8, 1.2))
                price = round(intrinsic + time_val * (1 - abs(strike_offset) * 0.08), 1)
                price = max(0.5, price)

                # OI higher near ATM
                base_oi = int(500000 * math.exp(-0.3 * abs(strike_offset)) * random.uniform(0.7, 1.3))
                iv = self._compute_iv(price, spot, strike, opt_type, dte)
                contract = OptionContract(
                    symbol=f"{symbol}{expiry.strftime('%y%b').upper()}{int(strike)}{opt_type}",
                    expiry=expiry,
                    strike=strike,
                    option_type=opt_type,
                    last_price=price,
                    bid=round(price * 0.98, 1),
                    ask=round(price * 1.02, 1),
                    oi=base_oi,
                    volume=int(base_oi * random.uniform(0.1, 0.4)),
                    iv=iv if iv > 0 else vix * random.uniform(0.9, 1.2),
                    delta=0.0, gamma=0.0, theta=0.0, vega=0.0,
                    intrinsic_value=round(intrinsic, 2),
                    time_value=round(time_val, 2),
                )
                self._fill_greeks(contract, spot, dte)
                if opt_type == "CE":
                    calls.append(contract)
                else:
                    puts.append(contract)

        calls.sort(key=lambda c: c.strike)
        puts.sort(key=lambda p: p.strike)

        snap = OptionChainSnapshot(
            symbol=symbol,
            underlying_price=round(spot, 2),
            expiry=expiry,
            timestamp=datetime.now(IST),
            calls=calls,
            puts=puts,
            vix=round(vix, 2),
        )
        self._compute_chain_metrics(snap)
        return snap