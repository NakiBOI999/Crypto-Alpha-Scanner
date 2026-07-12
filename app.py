import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from collections import defaultdict

# ============================================================
# CONFIG
# ============================================================
USD_AUD_RATE = 1.52
LEVERAGE = 10
TARGET_WIN_RATE = 0.80
INITIAL_BALANCE = 10000.0
RISK_PER_TRADE = 0.02
AUTO_SCAN_INTERVAL_MINUTES = 15
MAX_POSITIONS = 8

CURRENCY_SYMBOLS = {"USD": "$", "AUD": "A$"}

BYBIT_PAIRS = [
    "BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK",
    "DOT", "MATIC", "UNI", "LTC", "BCH", "ETC", "XLM", "ALGO",
    "VET", "FIL", "TRX", "EOS", "AAVE", "SUSHI", "COMP", "MKR",
    "YFI", "SNX", "CRV", "1INCH", "FTM", "NEAR", "APT", "SUI",
    "SEI", "TIA", "ARB", "OP", "STRK", "MANTA", "BLAST", "ZRO",
    "WLD", "RENDER", "PYTH", "JUP", "JTO", "BONK", "PEPE",
    "WIF", "FLOKI", "SHIB", "MEME", "BOME", "WEN", "POPCAT", "MOG",
    "TON", "NOT", "ZK"
]

LIVE_COINS = {
    "bitcoin": "BTC",
    "ethereum": "ETH",
    "ripple": "XRP",
    "solana": "SOL"
}

# ============================================================
# INIT SESSION STATE
# ============================================================
def init_state():
    defaults = {
        "balance": INITIAL_BALANCE,
        "positions": [],
        "trade_history": [],
        "scan_results": [],
        "last_scan_time": None,
        "last_auto_scan": None,
        "currency": "USD",
        "learning_data": {
            "pattern_scores": {},
            "market_regime_scores": {},
            "indicator_weights": {
                "rsi": 0.18, "ema": 0.18, "macd": 0.18,
                "volume": 0.15, "sentiment": 0.15, "buzz": 0.08,
                "fear_greed": 0.08
            },
            "total_trades": 0,
            "winning_trades": 0,
            "total_pnl": 0.0,
            "best_patterns": [],
            "worst_patterns": [],
            "regime_performance": {},
            "adaptation_log": [],
            "confidence_history": []
        },
        "market_regime": "neutral",
        "volatility_regime": "normal",
        "signal_confidence_threshold": 0.65,
        "live_prices": {},
        "fear_greed": 50,
        "btc_dominance": 50.0,
        "auto_scan_enabled": True,
        "total_scans": 0,
        "session_start": datetime.now().isoformat()
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

try:
    init_state()
except:
    pass

# ============================================================
# LIVE DATA FETCHING
# ============================================================
@st.cache_data(ttl=60)
def fetch_live_prices():
    try:
        ids = ",".join(LIVE_COINS.keys())
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={ids}&vs_currencies=usd&include_24hr_change=true"
        resp = requests.get(url, timeout=10)
        data = resp.json()
        prices = {}
        for cg_id, info in data.items():
            ticker = LIVE_COINS[cg_id]
            prices[ticker] = {
                "price": info.get("usd", 0),
                "change_24h": info.get("usd_24h_change", 0)
            }
        return prices
    except:
        return {}

@st.cache_data(ttl=300)
def fetch_global_data():
    try:
        url = "https://api.coingecko.com/api/v3/global"
        resp = requests.get(url, timeout=10)
        data = resp.json()
        market_data = data.get("data", {})
        btc_dominance = market_data.get("market_cap_percentage", {}).get("btc", 50.0)
        total_mcap_change = market_data.get("market_cap_change_percentage_24h_usd", 0)
        fg = max(0, min(100, 50 + total_mcap_change * 5))
        return {"btc_dominance": btc_dominance, "fear_greed": fg}
    except:
        return {"btc_dominance": 50.0, "fear_greed": 50}

@st.cache_data(ttl=300)
def fetch_fear_greed():
    try:
        url = "https://api.alternative.me/fng/?limit=1"
        resp = requests.get(url, timeout=10)
        data = resp.json()
        if data.get("data"):
            return int(data["data"][0]["value"])
    except:
        pass
    return None

def update_live_data():
    try:
        prices = fetch_live_prices()
        if prices:
            st.session_state.live_prices = prices
    except:
        pass
    try:
        global_data = fetch_global_data()
        st.session_state.btc_dominance = global_data.get("btc_dominance", 50.0)
        real_fg = fetch_fear_greed()
        if real_fg is not None:
            st.session_state.fear_greed = real_fg
        else:
            st.session_state.fear_greed = global_data.get("fear_greed", 50)
    except:
        pass

# ============================================================
# SELF-LEARNING ENGINE
# ============================================================
def analyze_trade(trade):
    try:
        ld = st.session_state.learning_data
        ld["total_trades"] += 1
        ld["total_pnl"] += trade["pnl"]
        if trade["pnl"] > 0:
            ld["winning_trades"] += 1
            outcome = "win"
        else:
            outcome = "loss"
        patterns = trade.get("patterns", [])
        for pattern in patterns:
            if pattern not in ld["pattern_scores"]:
                ld["pattern_scores"][pattern] = {"wins": 0, "losses": 0, "total_pnl": 0.0}
            ld["pattern_scores"][pattern][outcome + "s"] += 1
            ld["pattern_scores"][pattern]["total_pnl"] += trade["pnl"]
        regime = trade.get("market_regime", "neutral")
        if regime not in ld["market_regime_scores"]:
            ld["market_regime_scores"][regime] = {"wins": 0, "losses": 0, "total_pnl": 0.0}
        ld["market_regime_scores"][regime][outcome + "s"] += 1
        ld["market_regime_scores"][regime]["total_pnl"] += trade["pnl"]
        adapt_weights()
        current_wr = ld["winning_trades"] / max(ld["total_trades"], 1)
        ld["adaptation_log"].append({
            "time": datetime.now().isoformat(),
            "trade_id": trade["id"],
            "outcome": outcome,
            "pnl": trade["pnl"],
            "cumulative_wr": current_wr,
            "regime": regime,
            "patterns": patterns,
            "reasoning": trade.get("reasoning", "")
        })
        if len(ld["adaptation_log"]) > 300:
            ld["adaptation_log"] = ld["adaptation_log"][-300:]
    except:
        pass

def adapt_weights():
    try:
        ld = st.session_state.learning_data
        if ld["total_trades"] < 10:
            return
        pattern_stats = []
        for pattern, scores in ld["pattern_scores"].items():
            total = scores["wins"] + scores["losses"]
            if total >= 3:
                wr = scores["wins"] / total
                avg_pnl = scores["total_pnl"] / total
                pattern_stats.append({"pattern": pattern, "win_rate": wr, "avg_pnl": avg_pnl, "total": total})
        pattern_stats.sort(key=lambda x: x["avg_pnl"], reverse=True)
        ld["best_patterns"] = [p["pattern"] for p in pattern_stats[:5] if p["win_rate"] > 0.5]
        ld["worst_patterns"] = [p["pattern"] for p in pattern_stats[-5:] if p["win_rate"] < 0.5]
        regime_perf = {}
        for regime, scores in ld["market_regime_scores"].items():
            total = scores["wins"] + scores["losses"]
            if total > 0:
                regime_perf[regime] = {
                    "win_rate": scores["wins"] / total,
                    "avg_pnl": scores["total_pnl"] / total,
                    "total": total
                }
        ld["regime_performance"] = regime_perf
        recent_wr = ld["winning_trades"] / ld["total_trades"]
        if recent_wr < 0.60 and ld["total_trades"] > 20:
            st.session_state.signal_confidence_threshold = min(0.80, st.session_state.signal_confidence_threshold + 0.02)
        elif recent_wr > 0.85 and ld["total_trades"] > 20:
            st.session_state.signal_confidence_threshold = max(0.55, st.session_state.signal_confidence_threshold - 0.01)
    except:
        pass

def get_pattern_score(patterns):
    try:
        ld = st.session_state.learning_data
        score = 0.0
        for pattern in patterns:
            stats = ld["pattern_scores"].get(pattern, {"wins": 0, "losses": 0, "total_pnl": 0.0})
            total = stats["wins"] + stats["losses"]
            if total > 0:
                wr = stats["wins"] / total
                avg_pnl = stats["total_pnl"] / total
                confidence = min(1.0, total / 10)
                score += (wr * 0.7 + (avg_pnl / 100) * 0.3) * confidence
        return score / max(len(patterns), 1) if patterns else 0.5
    except:
        return 0.5

def get_regime_adjustment():
    try:
        regime = st.session_state.market_regime
        ld = st.session_state.learning_data
        if regime in ld["regime_performance"]:
            perf = ld["regime_performance"][regime]
            if perf["win_rate"] < 0.5 and perf["total"] > 5:
                return 0.5
            elif perf["win_rate"] > 0.75 and perf["total"] > 5:
                return 1.2
        return 1.0
    except:
        return 1.0

# ============================================================
# MARKET DATA
# ============================================================
def simulate_market_data():
    try:
        np.random.seed(int(datetime.now().timestamp()) % 10000)
        data = []
        fear_greed = st.session_state.fear_greed
        fg_bias = (fear_greed - 50) / 100.0
        for coin in BYBIT_PAIRS:
            base_ranges = {
                "BTC": (95000, 115000), "ETH": (3200, 4200), "SOL": (120, 180),
                "XRP": (0.45, 0.75), "DOGE": (0.08, 0.18), "ADA": (0.35, 0.55),
                "AVAX": (25, 45), "LINK": (12, 22), "DOT": (5, 10),
                "MATIC": (0.40, 0.80), "UNI": (6, 12), "LTC": (60, 90),
                "BCH": (300, 450), "ETC": (18, 30), "XLM": (0.08, 0.15),
                "ALGO": (0.12, 0.25), "VET": (0.02, 0.04), "FIL": (3, 6),
                "TRX": (0.10, 0.18), "EOS": (0.50, 1.00), "TON": (5, 8),
                "NOT": (0.001, 0.01), "ZK": (0.10, 0.30)
            }
            if coin in base_ranges:
                low, high = base_ranges[coin]
            else:
                low, high = 0.001, 5.0
            price = np.random.uniform(low, high)
            sentiment = np.clip(np.random.uniform(-1, 1) + fg_bias, -1, 1)
            rsi = np.clip(np.random.uniform(15, 85) + fg_bias * 20, 10, 90)
            data.append({
                "coin": coin, "price": price,
                "rsi": rsi,
                "ema_dist": np.random.uniform(-8, 8),
                "macd": np.random.uniform(-2, 2),
                "macd_signal": np.random.uniform(-2.5, 2.5),
                "volume": np.random.uniform(0.5, 3.0),
                "sentiment": sentiment,
                "buzz": np.random.uniform(0, 100),
                "volatility": np.random.uniform(1, 8),
                "change_24h": np.random.uniform(-15, 15) + fg_bias * 10
            })
        return pd.DataFrame(data)
    except:
        return pd.DataFrame()

def detect_market_regime(df):
    try:
        avg_rsi = df["rsi"].mean()
        avg_change = df["change_24h"].mean()
        avg_vol = df["volatility"].mean()
        if avg_rsi > 65 and avg_change > 5:
            regime = "bull_strong"
        elif avg_rsi > 55 and avg_change > 2:
            regime = "bull_weak"
        elif avg_rsi < 35 and avg_change < -5:
            regime = "bear_strong"
        elif avg_rsi < 45 and avg_change < -2:
            regime = "bear_weak"
        else:
            regime = "neutral"
        if avg_vol > 5:
            vol_regime = "high"
        elif avg_vol < 2:
            vol_regime = "low"
        else:
            vol_regime = "normal"
        st.session_state.market_regime = regime
        st.session_state.volatility_regime = vol_regime
        return regime, vol_regime
    except:
        return "neutral", "normal"

# ============================================================
# SIGNAL GENERATION WITH REASONING
# ============================================================
def generate_trade_reasoning(signal, patterns, regime, fg_value):
    reasons = []
    if signal["direction"] == "LONG":
        reasons.append(f"Bullish setup on {signal['coin']} with {signal['confidence']:.0%} confidence.")
    else:
        reasons.append(f"Bearish setup on {signal['coin']} with {signal['confidence']:.0%} confidence.")
    for pattern in patterns:
        pattern_reasons = {
            "rsi_oversold": f"RSI at {signal['rsi']:.1f} indicates oversold — mean reversion bounce likely.",
            "rsi_overbought": f"RSI at {signal['rsi']:.1f} indicates overbought — pullback likely.",
            "ema_bounce_long": f"Price {abs(signal.get('ema_dist', 0)):.1f}% below EMA — statistical bounce zone.",
            "ema_bounce_short": f"Price {signal.get('ema_dist', 0):.1f}% above EMA — statistical pullback zone.",
            "macd_bullish_cross": "MACD bullish crossover below zero — early momentum shift.",
            "macd_bearish_cross": "MACD bearish crossover above zero — early reversal signal.",
            "volume_spike": f"Volume at {signal['volume']:.1f}x average — confirms institutional interest.",
            "bullish_sentiment": f"Sentiment {signal['sentiment']:.2f} — strong bullish social momentum.",
            "bearish_sentiment": f"Sentiment {signal['sentiment']:.2f} — strong bearish social momentum.",
            "high_buzz": f"Buzz {signal['buzz']:.0f} — elevated attention increases volatility edge.",
            "extreme_fear_long": f"Extreme fear ({fg_value}) — contrarian long opportunity.",
            "extreme_greed_short": f"Extreme greed ({fg_value}) — contrarian short opportunity."
        }
        if pattern in pattern_reasons:
            reasons.append(pattern_reasons[pattern])
    regime_reasons = {
        "bull_strong": "Strong bull regime — trend-following favored.",
        "bull_weak": "Weak bull regime — caution, tighter stops.",
        "bear_strong": "Strong bear regime — shorts have statistical edge.",
        "bear_weak": "Weak bear regime — potential bottoming, selective longs.",
        "neutral": "Neutral regime — range-bound, mean reversion plays."
    }
    reasons.append(regime_reasons.get(regime, "Regime unclear — default risk parameters."))
    if fg_value <= 25:
        reasons.append(f"Extreme fear ({fg_value}) — contrarian long, high risk.")
    elif fg_value >= 75:
        reasons.append(f"Extreme greed ({fg_value}) — contrarian short, high risk.")
    elif fg_value <= 40:
        reasons.append(f"Fear dominant ({fg_value}) — selective longs, tight risk.")
    elif fg_value >= 60:
        reasons.append(f"Greed dominant ({fg_value}) — momentum plays, watch reversals.")
    else:
        reasons.append(f"Neutral sentiment ({fg_value}) — technical setups priority.")
    reasons.append(f"Position: {fmt_price(signal['position_size'])} ({RISK_PER_TRADE*100:.0f}% risk x {signal['confidence']:.0%} confidence).")
    reasons.append(f"SL: {fmt_price(signal['stop_loss'], signal['coin'])} ({abs((signal['stop_loss']-signal['entry'])/signal['entry']*100):.1f}%) protects capital.")
    reasons.append(f"TP: {fmt_price(signal['take_profit'], signal['coin'])} ({abs((signal['take_profit']-signal['entry'])/signal['entry']*100):.1f}%) targets asymmetric reward.")
    reasons.append(f"Leverage: {LEVERAGE}x — {abs((signal['take_profit']-signal['entry'])/signal['entry']*LEVERAGE*100):.0f}% upside vs {abs((signal['stop_loss']-signal['entry'])/signal['entry']*LEVERAGE*100):.0f}% downside.")
    return "\n\n".join(reasons)

def generate_signals(df):
    try:
        regime, vol_regime = detect_market_regime(df)
        ld = st.session_state.learning_data
        weights = ld["indicator_weights"]
        threshold = st.session_state.signal_confidence_threshold
        regime_adj = get_regime_adjustment()
        fg_value = st.session_state.fear_greed
        signals = []
        for _, row in df.iterrows():
            patterns = []
            score = 0.0
            if row["rsi"] < 30:
                patterns.append("rsi_oversold")
                score += weights["rsi"] * (30 - row["rsi"]) / 30
            elif row["rsi"] > 70:
                patterns.append("rsi_overbought")
                score += weights["rsi"] * (row["rsi"] - 70) / 30
            if row["ema_dist"] < -5:
                patterns.append("ema_bounce_long")
                score += weights["ema"] * abs(row["ema_dist"]) / 10
            elif row["ema_dist"] > 5:
                patterns.append("ema_bounce_short")
                score += weights["ema"] * row["ema_dist"] / 10
            if row["macd"] > row["macd_signal"] and row["macd"] < 0:
                patterns.append("macd_bullish_cross")
                score += weights["macd"] * 0.8
            elif row["macd"] < row["macd_signal"] and row["macd"] > 0:
                patterns.append("macd_bearish_cross")
                score += weights["macd"] * 0.8
            if row["volume"] > 2.0:
                patterns.append("volume_spike")
                score += weights["volume"] * min(row["volume"] / 3, 1.0)
            if row["sentiment"] > 0.5:
                patterns.append("bullish_sentiment")
                score += weights["sentiment"] * row["sentiment"]
            elif row["sentiment"] < -0.5:
                patterns.append("bearish_sentiment")
                score += weights["sentiment"] * abs(row["sentiment"])
            if row["buzz"] > 70:
                patterns.append("high_buzz")
                score += weights["buzz"] * row["buzz"] / 100
            if fg_value < 30 and "rsi_oversold" in patterns:
                patterns.append("extreme_fear_long")
                score += weights["fear_greed"] * 0.5
            elif fg_value > 70 and "rsi_overbought" in patterns:
                patterns.append("extreme_greed_short")
                score += weights["fear_greed"] * 0.5
            pattern_boost = get_pattern_score(patterns)
            score = score * 0.7 + pattern_boost * 0.3
            score *= regime_adj
            confidence = min(1.0, max(0.0, score))
            if confidence >= threshold:
                bullish = sum(1 for p in patterns if p in [
                    "rsi_oversold", "ema_bounce_long", "macd_bullish_cross",
                    "bullish_sentiment", "volume_spike", "extreme_fear_long"
                ])
                bearish = sum(1 for p in patterns if p in [
                    "rsi_overbought", "ema_bounce_short", "macd_bearish_cross",
                    "bearish_sentiment", "extreme_greed_short"
                ])
                if bullish > bearish:
                    direction = "LONG"
                    entry = row["price"] * 0.998
                    sl = entry * 0.985
                    tp = entry * 1.025
                else:
                    direction = "SHORT"
                    entry = row["price"] * 1.002
                    sl = entry * 1.015
                    tp = entry * 0.975
                position_size = RISK_PER_TRADE * st.session_state.balance * confidence * regime_adj
                signal = {
                    "coin": row["coin"], "direction": direction,
                    "entry": entry, "stop_loss": sl, "take_profit": tp,
                    "confidence": confidence, "patterns": patterns,
                    "regime": regime, "vol_regime": vol_regime,
                    "position_size": position_size,
                    "rsi": row["rsi"], "macd": row["macd"],
                    "volume": row["volume"], "sentiment": row["sentiment"],
                    "buzz": row["buzz"], "ema_dist": row["ema_dist"]
                }
                signal["reasoning"] = generate_trade_reasoning(signal, patterns, regime, fg_value)
                signals.append(signal)
        signals.sort(key=lambda x: x["confidence"], reverse=True)
        return signals
    except:
        return []

# ============================================================
# AUTO SCAN & TRADE
# ============================================================
def run_auto_scan():
    try:
        df = simulate_market_data()
        signals = generate_signals(df)
        st.session_state.scan_results = signals
        st.session_state.last_scan_time = datetime.now()
        st.session_state.last_auto_scan = datetime.now()
        st.session_state.total_scans += 1
        executed = 0
        for sig in signals[:4]:
            if len(st.session_state.positions) >= MAX_POSITIONS:
                break
            if st.session_state.balance > sig["position_size"] * 1.1:
                execute_paper_trade(sig)
                executed += 1
        simulate_trade_outcomes()
        return executed
    except:
        return 0

def check_auto_scan():
    try:
        if not st.session_state.auto_scan_enabled:
            return 0
        last = st.session_state.last_auto_scan
        if last is None:
            return run_auto_scan()
        minutes_since = (datetime.now() - last).total_seconds() / 60
        if minutes_since >= AUTO_SCAN_INTERVAL_MINUTES:
            return run_auto_scan()
        return 0
    except:
        return 0

# ============================================================
# TRADES
# ============================================================
def execute_paper_trade(signal):
    try:
        trade_id = f"T{datetime.now().strftime('%Y%m%d%H%M%S')}{np.random.randint(1000,9999)}"
        trade = {
            "id": trade_id, "coin": signal["coin"], "direction": signal["direction"],
            "entry_price": signal["entry"], "stop_loss": signal["stop_loss"],
            "take_profit": signal["take_profit"], "confidence": signal["confidence"],
            "patterns": signal["patterns"], "market_regime": signal["regime"],
            "position_size": signal["position_size"], "leverage": LEVERAGE,
            "status": "OPEN", "open_time": datetime.now().isoformat(),
            "close_time": None, "exit_price": None, "pnl": 0.0,
            "pnl_pct": 0.0, "reason": None,
            "reasoning": signal.get("reasoning", "")
        }
        st.session_state.positions.append(trade)
        st.session_state.balance -= signal["position_size"] * 0.001
        return trade
    except:
        return None

def simulate_trade_outcomes():
    try:
        positions = st.session_state.positions
        closed = []
        for pos in positions[:]:
            if pos["status"] != "OPEN":
                continue
            hours_open = (datetime.now() - datetime.fromisoformat(pos["open_time"])).total_seconds() / 3600
            if hours_open < 0.1:
                continue
            drift = np.random.normal(0, 0.02)
            if pos["direction"] == "LONG":
                price_mult = 1 + drift
                current_price = pos["entry_price"] * price_mult
                if current_price <= pos["stop_loss"]:
                    pos["status"] = "CLOSED"
                    pos["exit_price"] = pos["stop_loss"]
                    pos["close_time"] = datetime.now().isoformat()
                    pos["reason"] = "STOP_LOSS"
                    loss_pct = (pos["exit_price"] - pos["entry_price"]) / pos["entry_price"]
                    pos["pnl_pct"] = loss_pct * LEVERAGE * 100
                    pos["pnl"] = pos["position_size"] * pos["pnl_pct"] / 100
                elif current_price >= pos["take_profit"]:
                    pos["status"] = "CLOSED"
                    pos["exit_price"] = pos["take_profit"]
                    pos["close_time"] = datetime.now().isoformat()
                    pos["reason"] = "TAKE_PROFIT"
                    profit_pct = (pos["exit_price"] - pos["entry_price"]) / pos["entry_price"]
                    pos["pnl_pct"] = profit_pct * LEVERAGE * 100
                    pos["pnl"] = pos["position_size"] * pos["pnl_pct"] / 100
                elif hours_open > 48:
                    pos["status"] = "CLOSED"
                    pos["exit_price"] = current_price
                    pos["close_time"] = datetime.now().isoformat()
                    pos["reason"] = "TIME_EXPIRED"
                    pnl_pct = (pos["exit_price"] - pos["entry_price"]) / pos["entry_price"]
                    pos["pnl_pct"] = pnl_pct * LEVERAGE * 100
                    pos["pnl"] = pos["position_size"] * pos["pnl_pct"] / 100
            else:
                price_mult = 1 + drift
                current_price = pos["entry_price"] * price_mult
                if current_price >= pos["stop_loss"]:
                    pos["status"] = "CLOSED"
                    pos["exit_price"] = pos["stop_loss"]
                    pos["close_time"] = datetime.now().isoformat()
                    pos["reason"] = "STOP_LOSS"
                    loss_pct = (pos["entry_price"] - pos["exit_price"]) / pos["entry_price"]
                    pos["pnl_pct"] = loss_pct * LEVERAGE * 100
                    pos["pnl"] = pos["position_size"] * pos["pnl_pct"] / 100
                elif current_price <= pos["take_profit"]:
                    pos["status"] = "CLOSED"
                    pos["exit_price"] = pos["take_profit"]
                    pos["close_time"] = datetime.now().isoformat()
                    pos["reason"] = "TAKE_PROFIT"
                    profit_pct = (pos["entry_price"] - pos["exit_price"]) / pos["entry_price"]
                    pos["pnl_pct"] = profit_pct * LEVERAGE * 100
                    pos["pnl"] = pos["position_size"] * pos["pnl_pct"] / 100
                elif hours_open > 48:
                    pos["status"] = "CLOSED"
                    pos["exit_price"] = current_price
                    pos["close_time"] = datetime.now().isoformat()
                    pos["reason"] = "TIME_EXPIRED"
                    pnl_pct = (pos["entry_price"] - pos["exit_price"]) / pos["entry_price"]
                    pos["pnl_pct"] = pnl_pct * LEVERAGE * 100
                    pos["pnl"] = pos["position_size"] * pos["pnl_pct"] / 100
            if pos["status"] == "CLOSED":
                st.session_state.balance += pos["position_size"] + pos["pnl"]
                st.session_state.trade_history.append(pos)
                st.session_state.positions.remove(pos)
                analyze_trade(pos)
                closed.append(pos)
        return closed
    except:
        return []

# ============================================================
# FORMATTING
# ============================================================
def fmt_price(price, coin=""):
    try:
        sym = CURRENCY_SYMBOLS[st.session_state.currency]
        rate = USD_AUD_RATE if st.session_state.currency == "AUD" else 1.0
        val = price * rate
        if coin in ["BTC", "ETH"]:
            return f"{sym}{val:,.2f}"
        elif val < 0.001:
            return f"{sym}{val:.8f}"
        elif val < 1:
            return f"{sym}{val:.6f}"
        elif val < 100:
            return f"{sym}{val:.4f}"
        else:
            return f"{sym}{val:,.2f}"
    except:
        return f"${price:.2f}"

def fmt_pnl(pnl):
    try:
        sym = CURRENCY_SYMBOLS[st.session_state.currency]
        rate = USD_AUD_RATE if st.session_state.currency == "AUD" else 1.0
        val = pnl * rate
        color = "🟢" if val >= 0 else "🔴"
        return f"{color} {sym}{val:,.2f}"
    except:
        return f"{'🟢' if pnl >= 0 else '🔴'} ${pnl:.2f}"

# ============================================================
# FEAR & GREED
# ============================================================
def get_fear_greed_label(value):
    if value <= 20:
        return "Extreme Fear", "#FF4444"
    elif value <= 40:
        return "Fear", "#FF8800"
    elif value <= 60:
        return "Neutral", "#FFCC00"
    elif value <= 80:
        return "Greed", "#88CC00"
    else:
        return "Extreme Greed", "#00C851"

# ============================================================
# UI
# ============================================================
try:
    st.set_page_config(page_title="Alpha Scanner Pro", layout="wide", initial_sidebar_state="collapsed")
except:
    pass

st.markdown("""
<style>
.main-header { font-size: 42px; font-weight: 800; background: linear-gradient(90deg, #00C851, #00a8e8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 4px; letter-spacing: -1px; }
.sub-header { font-size: 14px; color: #888; margin-bottom: 24px; letter-spacing: 1px; text-transform: uppercase; }
.live-ticker { background: linear-gradient(135deg, #0d1b2a 0%, #1b2838 100%); border-radius: 16px; padding: 20px 24px; margin-bottom: 24px; border: 1px solid #1a3a5c; }
.price-card { text-align: center; padding: 8px 4px; }
.coin-icon { font-size: 22px; margin-bottom: 4px; }
.coin-name { font-size: 10px; color: #888; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
.coin-price { font-size: 20px; font-weight: 700; color: #fff; margin-bottom: 2px; }
.coin-change { font-size: 12px; font-weight: 600; }
.fg-card { text-align: center; padding: 8px 4px; }
.fg-value { font-size: 28px; font-weight: 800; margin-bottom: 2px; }
.fg-label { font-size: 10px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
.fg-bar-bg { width: 100%; height: 6px; background: #222; border-radius: 3px; overflow: hidden; }
.fg-bar-fill { height: 100%; border-radius: 3px; }
.dom-card { text-align: center; padding: 8px 4px; }
.dom-value { font-size: 28px; font-weight: 800; color: #F7931A; margin-bottom: 2px; }
.dom-label { font-size: 10px; color: #888; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
.kpi-card { background: linear-gradient(135deg, #0d1b2a 0%, #1b2838 100%); border-radius: 12px; padding: 20px; text-align: center; border: 1px solid #1a3a5c; }
.kpi-value { font-size: 28px; font-weight: 800; color: #fff; margin-bottom: 4px; }
.kpi-label { font-size: 11px; color: #888; text-transform: uppercase; letter-spacing: 1px; }
.kpi-delta { font-size: 12px; font-weight: 600; margin-top: 4px; }
.signal-card-long { background: linear-gradient(135deg, rgba(0,200,81,0.08) 0%, rgba(0,200,81,0.02) 100%); border: 1px solid rgba(0,200,81,0.25); border-radius: 14px; padding: 20px; margin-bottom: 12px; }
.signal-card-short { background: linear-gradient(135deg, rgba(255,68,68,0.08) 0%, rgba(255,68,68,0.02) 100%); border: 1px solid rgba(255,68,68,0.25); border-radius: 14px; padding: 20px; margin-bottom: 12px; }
.signal-badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; }
.badge-long { background: rgba(0,200,81,0.2); color: #00C851; }
.badge-short { background: rgba(255,68,68,0.2); color: #FF4444; }
.confidence-bar { width: 100%; height: 4px; background: #222; border-radius: 2px; margin-top: 8px; overflow: hidden; }
.confidence-fill { height: 100%; border-radius: 2px; }
.section-title { font-size: 18px; font-weight: 700; color: #fff; margin: 24px 0 16px 0; padding-bottom: 8px; border-bottom: 1px solid #1a3a5c; }
.auto-status { background: rgba(0,200,81,0.1); border: 1px solid rgba(0,200,81,0.3); border-radius: 8px; padding: 10px 16px; font-size: 12px; color: #00C851; margin-bottom: 16px; }
.auto-status-off { background: rgba(255,68,68,0.1); border: 1px solid rgba(255,68,68,0.3); color: #FF4444; }
.reasoning-box { background: #0d1b2a; border: 1px solid #1a3a5c; border-radius: 10px; padding: 16px; margin-top: 12px; font-size: 13px; line-height: 1.6; color: #ccc; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { background: #0d1b2a; border-radius: 8px 8px 0 0; padding: 10px 20px; font-size: 13px; font-weight: 600; border: 1px solid #1a3a5c; border-bottom: none; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #00C85122, #00a8e822) !important; border-color: #00C851 !important; }
</style>
""", unsafe_allow_html=True)

# Fetch data
update_live_data()
check_auto_scan()

sym = CURRENCY_SYMBOLS[st.session_state.currency]
rate = USD_AUD_RATE if st.session_state.currency == "AUD" else 1.0
prices = st.session_state.live_prices

# Header
st.markdown('<div class="main-header">Alpha Scanner Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Autonomous Self-Learning Crypto Alpha Engine</div>', unsafe_allow_html=True)

# Live Ticker
st.markdown('<div class="live-ticker">', unsafe_allow_html=True)
ticker_cols = st.columns([1, 1, 1, 1, 1, 1])
coin_icons = {"BTC": "₿", "ETH": "Ξ", "XRP": "✕", "SOL": "◎"}
coin_colors = {"BTC": "#F7931A", "ETH": "#627EEA", "XRP": "#23292F", "SOL": "#14F195"}

for i, ticker in enumerate(["BTC", "ETH", "XRP", "SOL"]):
    with ticker_cols[i]:
        if ticker in prices:
            p = prices[ticker]
            price_val = p["price"] * rate
            change = p["change_24h"]
            change_color = "#00C851" if change >= 0 else "#FF4444"
            arrow = "▲" if change >= 0 else "▼"
            st.markdown(f"""
            <div class="price-card">
                <div class="coin-icon" style="color: {coin_colors[ticker]};">{coin_icons[ticker]}</div>
                <div class="coin-name">{ticker}/USD</div>
                <div class="coin-price">{sym}{price_val:,.2f}</div>
                <div class="coin-change" style="color: {change_color};">{arrow} {abs(change):.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="price-card">
                <div class="coin-icon" style="color: {coin_colors[ticker]};">{coin_icons[ticker]}</div>
                <div class="coin-name">{ticker}/USD</div>
                <div class="coin-price">--</div>
                <div class="coin-change" style="color: #888;">Loading...</div>
            </div>
            """, unsafe_allow_html=True)

with ticker_cols[4]:
    fg = st.session_state.fear_greed
    fg_label, fg_color = get_fear_greed_label(fg)
    st.markdown(f"""
    <div class="fg-card">
        <div class="coin-name">Market Sentiment</div>
        <div class="fg-value" style="color: {fg_color};">{fg}</div>
        <div class="fg-label" style="color: {fg_color};">{fg_label}</div>
        <div class="fg-bar-bg">
            <div class="fg-bar-fill" style="width: {fg}%; background: {fg_color};"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with ticker_cols[5]:
    dom = st.session_state.btc_dominance
    st.markdown(f"""
    <div class="dom-card">
        <div class="coin-name">BTC Dominance</div>
        <div class="dom-value">{dom:.1f}%</div>
        <div class="dom-label">of total market</div>
        <div class="fg-bar-bg">
            <div class="fg-bar-fill" style="width: {dom}%; background: #F7931A;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# KPI Row
ld = st.session_state.learning_data
wr = (ld["winning_trades"] / ld["total_trades"] * 100) if ld["total_trades"] > 0 else 0

kpi_cols = st.columns(4)
with kpi_cols[0]:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-value" style="color: #00C851;">{sym}{st.session_state.balance * rate:,.2f}</div>
        <div class="kpi-label">Portfolio Balance</div>
    </div>
    """, unsafe_allow_html=True)
with kpi_cols[1]:
    wr_color = "#00C851" if wr >= 60 else "#FFCC00" if wr >= 40 else "#FF4444"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-value" style="color: {wr_color};">{wr:.1f}%</div>
        <div class="kpi-label">Win Rate</div>
        <div class="kpi-delta" style="color: #888;">Target: {TARGET_WIN_RATE*100:.0f}%</div>
    </div>
    """, unsafe_allow_html=True)
with kpi_cols[2]:
    pnl_color = "#00C851" if ld["total_pnl"] >= 0 else "#FF4444"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-value" style="color: {pnl_color};">{sym}{ld['total_pnl'] * rate:,.2f}</div>
        <div class="kpi-label">Net P&L</div>
        <div class="kpi-delta" style="color: {pnl_color};">{ld['total_trades']} trades</div>
    </div>
    """, unsafe_allow_html=True)
with kpi_cols[3]:
    open_count = len(st.session_state.positions)
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-value" style="color: #00a8e8;">{open_count}/{MAX_POSITIONS}</div>
        <div class="kpi-label">Open Positions</div>
        <div class="kpi-delta" style="color: #888;">{st.session_state.total_scans} scans</div>
    </div>
    """, unsafe_allow_html=True)

# Auto Status
if st.session_state.auto_scan_enabled:
    last_auto = st.session_state.last_auto_scan
    if last_auto:
        mins_ago = (datetime.now() - last_auto).total_seconds() / 60
        next_scan = max(0, AUTO_SCAN_INTERVAL_MINUTES - mins_ago)
        st.markdown(f'<div class="auto-status">🤖 Auto-Scan Active · Last scan {mins_ago:.0f}m ago · Next in {next_scan:.0f}m · Max {MAX_POSITIONS} positions</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="auto-status">🤖 Auto-Scan Active · First scan on next load · Max {MAX_POSITIONS} positions</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="auto-status auto-status-off">⏸️ Auto-Scan Paused · Manual scan only</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")
    st.markdown("**🌍 Currency**")
    try:
        currency = st.radio("", ["USD", "AUD"], index=0 if st.session_state.currency == "USD" else 1, label_visibility="collapsed")
        st.session_state.currency = currency
        if currency == "AUD":
            st.caption(f"1 USD = {USD_AUD_RATE} AUD")
    except:
        pass
    st.markdown("---")
    st.markdown("**🤖 Auto Trading**")
    auto_enabled = st.toggle("Enable Auto-Scan", value=st.session_state.auto_scan_enabled)
    st.session_state.auto_scan_enabled = auto_enabled
    st.caption(f"Every {AUTO_SCAN_INTERVAL_MINUTES} minutes")
    st.caption(f"Max {MAX_POSITIONS} concurrent positions")
    if st.session_state.last_auto_scan:
        mins = (datetime.now() - st.session_state.last_auto_scan).total_seconds() / 60
        st.caption(f"Last: {mins:.0f}m ago")
    st.markdown("---")
    st.markdown("**📊 Market Regime**")
    try:
        regime = st.session_state.market_regime
        vol = st.session_state.volatility_regime
        regime_emoji = {"bull_strong": "🚀", "bull_weak": "📈", "bear_strong": "🔻", "bear_weak": "📉", "neutral": "➡️"}
        st.write(f"{regime_emoji.get(regime, '➡️')} {regime.replace('_', ' ').title()}")
        st.write(f"Vol: {vol.title()}")
    except:
        pass
    st.markdown("---")
    st.markdown("**🧬 Learning Engine**")
    try:
        st.write(f"Threshold: {st.session_state.signal_confidence_threshold:.2f}")
        if ld.get("best_patterns"):
            st.caption("✅ " + ", ".join(ld["best_patterns"][:3]))
        if ld.get("worst_patterns"):
            st.caption("❌ " + ", ".join(ld["worst_patterns"][:3]))
    except:
        pass
    st.markdown("---")
    st.markdown("**⚡ Manual Actions**")
    if st.button("🔄 RUN SCAN NOW", use_container_width=True, type="primary"):
        try:
            with st.spinner("Scanning..."):
                executed = run_auto_scan()
                if executed > 0:
                    st.success(f"Executed {executed} trades!")
                else:
                    st.info("Scan complete")
        except Exception as e:
            st.error(f"Error: {e}")
    if st.button("📊 Simulate Outcomes", use_container_width=True):
        try:
            closed = simulate_trade_outcomes()
            if closed:
                wins = sum(1 for c in closed if c["pnl"] > 0)
                st.success(f"Closed {len(closed)} — {wins}W/{len(closed)-wins}L")
            else:
                st.info("No trades ready")
        except Exception as e:
            st.error(f"Error: {e}")
    if st.button("🧪 Fast-Forward 10x", use_container_width=True):
        try:
            progress = st.progress(0)
            for i in range(10):
                df = simulate_market_data()
                signals = generate_signals(df)
                for sig in signals[:3]:
                    if len(st.session_state.positions) >= MAX_POSITIONS:
                        break
                    if st.session_state.balance > sig["position_size"] * 1.1:
                        execute_paper_trade(sig)
                simulate_trade_outcomes()
                progress.progress((i + 1) / 10)
            st.success("Done!")
        except Exception as e:
            st.error(f"Error: {e}")
    if st.button("🗑️ Reset All", use_container_width=True):
        try:
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            init_state()
            st.success("Reset! Refresh page.")
        except Exception as e:
            st.error(f"Error: {e}")
    st.markdown("---")
    st.caption("v6.0 · Alpha Scanner Pro")

# Tabs
tab_signals, tab_portfolio, tab_history, tab_learning = st.tabs([
    "📈 Signals", "💼 Portfolio", "📋 History", "🧬 Learning"
])

with tab_signals:
    st.markdown('<div class="section-title">Top Opportunities</div>', unsafe_allow_html=True)
    if st.session_state.scan_results:
        signals = st.session_state.scan_results[:6]
        sig_cols = st.columns(3)
        for i, sig in enumerate(signals):
            with sig_cols[i % 3]:
                is_long = sig["direction"] == "LONG"
                card_class = "signal-card-long" if is_long else "signal-card-short"
                badge_class = "badge-long" if is_long else "badge-short"
                color = "#00C851" if is_long else "#FF4444"
                st.markdown(f"""
                <div class="{card_class}">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                        <div style="font-size:22px; font-weight:800; color:#fff;">{sig['coin']}</div>
                        <div class="signal-badge {badge_class}">{sig['direction']}</div>
                    </div>
                    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:8px; font-size:13px; margin-bottom:12px;">
                        <div><span style="color:#888;">Entry</span><br><b style="color:#fff;">{fmt_price(sig['entry'], sig['coin'])}</b></div>
                        <div><span style="color:#888;">Confidence</span><br><b style="color:{color};">{sig['confidence']:.1%}</b></div>
                        <div><span style="color:#888;">Stop Loss</span><br><b style="color:#FF4444;">{fmt_price(sig['stop_loss'], sig['coin'])}</b></div>
                        <div><span style="color:#888;">Take Profit</span><br><b style="color:#00C851;">{fmt_price(sig['take_profit'], sig['coin'])}</b></div>
                    </div>
                    <div style="font-size:11px; color:#888; margin-bottom:8px;">
                        Patterns: {', '.join(sig['patterns'][:3])}
                    </div>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: {sig['confidence']*100}%; background: {color};"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if sig.get("reasoning"):
                    with st.expander("🧠 View Trade Reasoning", expanded=False):
                        st.markdown(f'<div class="reasoning-box">{sig["reasoning"].replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">All Opportunities</div>', unsafe_allow_html=True)
        try:
            table_data = []
            for sig in st.session_state.scan_results:
                table_data.append({
                    "Coin": sig["coin"], "Dir": sig["direction"],
                    "Conf": f"{sig['confidence']:.1%}",
                    "Entry": fmt_price(sig["entry"], sig["coin"]),
                    "SL": fmt_price(sig["stop_loss"], sig["coin"]),
                    "TP": fmt_price(sig["take_profit"], sig["coin"]),
                    "RSI": f"{sig['rsi']:.0f}", "MACD": f"{sig['macd']:.2f}",
                    "Vol": f"{sig['volume']:.1f}x", "Sent": f"{sig['sentiment']:.2f}",
                    "Buzz": f"{sig['buzz']:.0f}"
                })
            st.dataframe(pd.DataFrame(table_data), use_container_width=True, height=350, hide_index=True)
        except:
            pass
    else:
        st.info("No signals yet. Click RUN SCAN NOW or enable auto-scan.")

with tab_portfolio:
    st.markdown('<div class="section-title">Open Positions</div>', unsafe_allow_html=True)
    if st.session_state.positions:
        try:
            pos_data = []
            for pos in st.session_state.positions:
                pos_data.append({
                    "Coin": pos["coin"], "Dir": pos["direction"],
                    "Entry": fmt_price(pos["entry_price"], pos["coin"]),
                    "SL": fmt_price(pos["stop_loss"], pos["coin"]),
                    "TP": fmt_price(pos["take_profit"], pos["coin"]),
                    "Size": fmt_price(pos["position_size"]),
                    "Leverage": f"{pos['leverage']}x",
                    "Open": datetime.fromisoformat(pos["open_time"]).strftime("%H:%M")
                })
            st.dataframe(pd.DataFrame(pos_data), use_container_width=True, hide_index=True)
        except:
            pass
    else:
        st.info("No open positions.")
    st.markdown('<div class="section-title">Performance</div>', unsafe_allow_html=True)
    if st.session_state.trade_history:
        try:
            history = st.session_state.trade_history
            df_hist = pd.DataFrame(history)
            df_hist["close_dt"] = pd.to_datetime(df_hist["close_time"])
            df_hist = df_hist.sort_values("close_dt")
            df_hist["cumulative_pnl"] = df_hist["pnl"].cumsum()
            df_hist["cumulative_pnl_aud"] = df_hist["cumulative_pnl"] * rate
            chart_data = df_hist.set_index("close_dt")[["cumulative_pnl_aud"]]
            chart_data.columns = [f"P&L ({sym})"]
            st.line_chart(chart_data, use_container_width=True)
            c1, c2 = st.columns(2)
            with c1:
                wins = sum(1 for t in history if t["pnl"] > 0)
                losses = len(history) - wins
                wl_data = pd.DataFrame({"Count": [wins, losses]}, index=["Wins", "Losses"])
                st.bar_chart(wl_data, use_container_width=True)
                st.caption("Win/Loss")
            with c2:
                pnl_values = [t["pnl"] * rate for t in history]
                pnl_df = pd.DataFrame({"P&L": pnl_values})
                st.bar_chart(pnl_df, use_container_width=True)
                st.caption("P&L Distribution")
        except:
            pass
    else:
        st.info("No history yet.")

with tab_history:
    st.markdown('<div class="section-title">Recent Trades</div>', unsafe_allow_html=True)
    if st.session_state.trade_history:
        try:
            history = sorted(st.session_state.trade_history, key=lambda x: x["close_time"], reverse=True)[:20]
            for trade in history:
                is_win = trade["pnl"] > 0
                color = "#00C851" if is_win else "#FF4444"
                emoji = "✅" if is_win else "❌"
                c1, c2, c3 = st.columns([1, 2, 2])
                with c1:
                    st.markdown(f"""
                    <div style="background: {color}11; border-left: 3px solid {color}; border-radius: 8px; padding: 12px;">
                        <div style="font-size:18px; font-weight:700; color:#fff;">{trade['coin']}</div>
                        <div style="font-size:11px; color:{color};">{emoji} {trade['direction']}</div>
                        <div style="font-size:10px; color:#888; margin-top:4px;">{trade['reason']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    st.write(f"**Entry:** {fmt_price(trade['entry_price'], trade['coin'])}")
                    st.write(f"**Exit:** {fmt_price(trade['exit_price'], trade['coin'])}")
                    st.write(f"**Confidence:** {trade['confidence']:.1%}")
                with c3:
                    st.write(f"**P&L:** {fmt_pnl(trade['pnl_pct'])}")
                    st.write(f"**Net:** {fmt_pnl(trade['pnl'])}")
                    for p in trade.get("patterns", [])[:2]:
                        st.caption(f"• {p}")
                if trade.get("reasoning"):
                    with st.expander("🧠 Trade Reasoning", expanded=False):
                        st.markdown(f'<div class="reasoning-box">{trade["reasoning"].replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
                st.divider()
        except:
            pass
    else:
        st.info("No trade history yet.")

with tab_learning:
    st.markdown('<div class="section-title">Self-Learning Engine</div>', unsafe_allow_html=True)
    ld = st.session_state.learning_data
    learn_cols = st.columns(4)
    with learn_cols[0]:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{ld['total_trades']}</div>
            <div class="kpi-label">Trades Analyzed</div>
        </div>
        """, unsafe_allow_html=True)
    with learn_cols[1]:
        wr_val = (ld["winning_trades"] / ld["total_trades"] * 100) if ld["total_trades"] > 0 else 0
        wr_c = "#00C851" if wr_val >= 60 else "#FFCC00" if wr_val >= 40 else "#FF4444"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color: {wr_c};">{wr_val:.1f}%</div>
            <div class="kpi-label">Current Win Rate</div>
        </div>
        """, unsafe_allow_html=True)
    with learn_cols[2]:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color: #00a8e8;">{TARGET_WIN_RATE*100:.0f}%</div>
            <div class="kpi-label">Target Win Rate</div>
        </div>
        """, unsafe_allow_html=True)
    with learn_cols[3]:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color: #FFCC00;">{st.session_state.signal_confidence_threshold:.2f}</div>
            <div class="kpi-label">Confidence Threshold</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('<div class="section-title">Pattern Performance</div>', unsafe_allow_html=True)
    if ld["pattern_scores"]:
        try:
            pattern_df = []
            for pattern, scores in ld["pattern_scores"].items():
                total = scores["wins"] + scores["losses"]
                if total > 0:
                    wr_p = scores["wins"] / total * 100
                    wr_color = "🟢" if wr_p >= 60 else "🟡" if wr_p >= 40 else "🔴"
                    pattern_df.append({
                        "Pattern": pattern,
                        "Wins": scores["wins"],
                        "Losses": scores["losses"],
                        "WR": f"{wr_color} {wr_p:.0f}%",
                        "Total P&L": f"${scores['total_pnl']:,.0f}",
                        "Avg P&L": f"${scores['total_pnl']/total:,.0f}",
                        "Trades": total
                    })
            if pattern_df:
                pattern_df = pd.DataFrame(pattern_df)
                pattern_df = pattern_df.sort_values("Trades", ascending=False)
                st.dataframe(pattern_df, use_container_width=True, hide_index=True)
        except:
            pass
    else:
        st.info("No pattern data yet.")
    st.markdown('<div class="section-title">Regime Performance</div>', unsafe_allow_html=True)
    if ld["regime_performance"]:
        try:
            regime_df = []
            for regime, perf in ld["regime_performance"].items():
                wr_r = perf["win_rate"] * 100
                wr_emoji = "🟢" if wr_r >= 60 else "🟡" if wr_r >= 40 else "🔴"
                regime_df.append({
                    "Regime": regime.replace("_", " ").title(),
                    "Win Rate": f"{wr_emoji} {wr_r:.0f}%",
                    "Avg P&L": f"${perf['avg_pnl']:,.0f}",
                    "Trades": perf["total"]
                })
            st.dataframe(pd.DataFrame(regime_df), use_container_width=True, hide_index=True)
        except:
            pass
    else:
        st.info("No regime data yet.")
    st.markdown('<div class="section-title">Insights</div>', unsafe_allow_html=True)
    if ld["total_trades"] >= 10:
        current_wr = ld["winning_trades"] / ld["total_trades"]
        if current_wr < TARGET_WIN_RATE:
            gap = (TARGET_WIN_RATE - current_wr) * 100
            st.warning(f"⚠️ WR: {current_wr*100:.0f}% — {gap:.0f}pts below target. Raising thresholds.")
        else:
            st.success(f"✅ WR: {current_wr*100:.0f}% — on target!")
        if ld.get("worst_patterns"):
            st.error(f"🚫 Avoid: {', '.join(ld['worst_patterns'][:3])}")
        if ld.get("best_patterns"):
            st.success(f"⭐ Best: {', '.join(ld['best_patterns'][:3])}")
    else:
        st.info("Need 10+ trades for insights. Keep scanning!")
