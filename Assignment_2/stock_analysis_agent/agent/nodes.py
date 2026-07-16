"""
Node functions for the Stock Analysis Agent graph.

Each node takes the AgentState dict and returns a dict of fields to merge
back into state. Nodes never raise -- failures are captured into
state["error"] / state["status"] so the graph can route to the error
handler instead of crashing.
"""

import re
import datetime as dt
from typing import Dict, Any

import pandas as pd
import yfinance as yf

from .state import AgentState
from .indicators import compute_all_indicators, latest_indicator_snapshot

TICKER_PATTERN = re.compile(r"^[A-Z\.\-]{1,10}$")


# ---------------------------------------------------------------------
# 1. Validate input
# ---------------------------------------------------------------------
def validate_input_node(state: AgentState) -> Dict[str, Any]:
    ticker = (state.get("ticker") or "").strip().upper()

    if not ticker:
        return {"status": "error", "error": "No ticker symbol was provided.",
                "error_stage": "validate_input"}

    if not TICKER_PATTERN.match(ticker):
        return {
            "status": "error",
            "error": f"'{ticker}' doesn't look like a valid ticker symbol "
                     f"(expected 1-10 letters, e.g. AAPL, MSFT, BRK-B).",
            "error_stage": "validate_input",
        }

    return {"ticker": ticker, "status": "ok"}


# ---------------------------------------------------------------------
# 2. Fetch data
# ---------------------------------------------------------------------
def fetch_data_node(state: AgentState) -> Dict[str, Any]:
    ticker = state["ticker"]
    period_days = state.get("period_days", 60)

    try:
        stock = yf.Ticker(ticker)

        # Pull extra calendar days so ~60 *trading* days survive weekends/holidays
        end = dt.datetime.now()
        start = end - dt.timedelta(days=int(period_days * 1.6) + 10)
        hist = stock.history(start=start.date(), end=end.date(), interval="1d")

        if hist is None or hist.empty:
            return {
                "status": "error",
                "error": f"No price data found for ticker '{ticker}'. "
                         f"It may be delisted, invalid, or unsupported.",
                "error_stage": "fetch_data",
            }

        hist = hist.tail(period_days).copy()

        if len(hist) < 20:
            return {
                "status": "error",
                "error": f"Only {len(hist)} trading days of data were returned for "
                         f"'{ticker}', which isn't enough to compute a 20-day SMA / "
                         f"14-day RSI reliably.",
                "error_stage": "fetch_data",
            }

        # Best-effort company name lookup; never fatal if it fails
        company_name = ticker
        try:
            info = stock.info
            company_name = info.get("shortName") or info.get("longName") or ticker
        except Exception:
            pass

        return {
            "price_data": hist,
            "company_name": company_name,
            "status": "ok",
        }

    except Exception as exc:
        msg = str(exc)
        if "Connection" in msg or "timed out" in msg.lower() or "network" in msg.lower():
            friendly = (f"Network error while fetching data for '{ticker}'. "
                        f"Check your internet connection and try again.")
        else:
            friendly = f"Failed to fetch data for '{ticker}': {msg}"
        return {"status": "error", "error": friendly, "error_stage": "fetch_data"}


# ---------------------------------------------------------------------
# 3. Calculate technical indicators
# ---------------------------------------------------------------------
def calculate_indicators_node(state: AgentState) -> Dict[str, Any]:
    try:
        df = state["price_data"]
        df = compute_all_indicators(df)
        snapshot = latest_indicator_snapshot(df)

        if snapshot["sma_20"] is None or snapshot["rsi_14"] is None:
            return {
                "status": "error",
                "error": "Not enough history to finalize indicators (SMA_20/RSI_14 "
                         "came back empty). Try a ticker with a longer trading history.",
                "error_stage": "calculate_indicators",
            }

        return {"price_data": df, "indicators": snapshot, "status": "ok"}

    except Exception as exc:
        return {
            "status": "error",
            "error": f"Failed while calculating indicators: {exc}",
            "error_stage": "calculate_indicators",
        }


# ---------------------------------------------------------------------
# 4. Generate recommendation
# ---------------------------------------------------------------------
def generate_recommendation_node(state: AgentState) -> Dict[str, Any]:
    """
    Simple, transparent scoring model combining trend (SMA crossover) and
    momentum (RSI):

      Trend signal (SMA10 vs SMA20):
        +1  SMA10 > SMA20                 (short-term uptrend / bullish)
        -1  SMA10 < SMA20                 (short-term downtrend / bearish)

      Crossover signal (change since previous day):
        +1  SMA10 just crossed ABOVE SMA20  (golden cross forming)
        -1  SMA10 just crossed BELOW SMA20  (death cross forming)

      Momentum signal (RSI14):
        +1  RSI < 30   (oversold -> potential rebound / buy opportunity)
        -1  RSI > 70   (overbought -> potential pullback / sell signal)
         0  30 <= RSI <= 70 (neutral)

    Final score -> action:
        score >= 2   -> BUY
        score <= -2  -> SELL
        otherwise    -> HOLD
    """
    try:
        ind = state["indicators"]
        score = 0
        reasons = []

        sma10, sma20 = ind["sma_10"], ind["sma_20"]
        prev_sma10, prev_sma20 = ind["prev_sma_10"], ind["prev_sma_20"]
        rsi = ind["rsi_14"]

        # Trend
        if sma10 > sma20:
            score += 1
            reasons.append(f"SMA10 ({sma10}) is above SMA20 ({sma20}) -> short-term uptrend.")
        elif sma10 < sma20:
            score -= 1
            reasons.append(f"SMA10 ({sma10}) is below SMA20 ({sma20}) -> short-term downtrend.")
        else:
            reasons.append("SMA10 equals SMA20 -> no clear trend.")

        # Crossover (only if we have valid previous values)
        if prev_sma10 is not None and prev_sma20 is not None:
            crossed_up = prev_sma10 <= prev_sma20 and sma10 > sma20
            crossed_down = prev_sma10 >= prev_sma20 and sma10 < sma20
            if crossed_up:
                score += 1
                reasons.append("Golden cross detected: SMA10 just crossed above SMA20.")
            elif crossed_down:
                score -= 1
                reasons.append("Death cross detected: SMA10 just crossed below SMA20.")

        # Momentum (RSI)
        if rsi < 30:
            score += 1
            reasons.append(f"RSI14 ({rsi}) is below 30 -> oversold, potential rebound.")
        elif rsi > 70:
            score -= 1
            reasons.append(f"RSI14 ({rsi}) is above 70 -> overbought, potential pullback.")
        else:
            reasons.append(f"RSI14 ({rsi}) is in the neutral 30-70 range.")

        if score >= 2:
            action = "BUY"
        elif score <= -2:
            action = "SELL"
        else:
            action = "HOLD"

        return {
            "recommendation": {"action": action, "score": score, "reasons": reasons},
            "status": "ok",
        }

    except Exception as exc:
        return {
            "status": "error",
            "error": f"Failed while generating recommendation: {exc}",
            "error_stage": "generate_recommendation",
        }


# ---------------------------------------------------------------------
# 5. Format report
# ---------------------------------------------------------------------
def format_report_node(state: AgentState) -> Dict[str, Any]:
    ticker = state["ticker"]
    name = state.get("company_name", ticker)
    ind = state["indicators"]
    rec = state["recommendation"]

    bar = "=" * 60
    lines = [
        bar,
        f"STOCK ANALYSIS REPORT — {ticker} ({name})".center(60),
        f"As of {ind['date']}".center(60),
        bar,
        "",
        f"  Latest Close:      ${ind['close']}",
        f"  SMA (10-day):      ${ind['sma_10']}",
        f"  SMA (20-day):      ${ind['sma_20']}",
        f"  RSI (14-day):      {ind['rsi_14']}",
        "",
        "-" * 60,
        f"  RECOMMENDATION: {rec['action']}   (signal score: {rec['score']:+d})",
        "-" * 60,
        "  Reasoning:",
    ]
    for r in rec["reasons"]:
        lines.append(f"    - {r}")
    lines += ["", bar]

    report = "\n".join(lines)
    return {"report": report, "status": "ok"}


# ---------------------------------------------------------------------
# 6. Error handler
# ---------------------------------------------------------------------
def error_handler_node(state: AgentState) -> Dict[str, Any]:
    ticker = state.get("ticker", "?")
    stage = state.get("error_stage", "unknown")
    error = state.get("error", "Unknown error.")

    report = (
        "=" * 60 + "\n"
        f"STOCK ANALYSIS FAILED — {ticker}\n"
        + "=" * 60 + "\n\n"
        f"  Stage:   {stage}\n"
        f"  Reason:  {error}\n\n"
        "  Suggestions:\n"
        "    - Double check the ticker symbol is correct (e.g. AAPL, MSFT, TSLA).\n"
        "    - Confirm you have an active internet connection.\n"
        "    - If the market just listed the stock, there may not be 60 days "
        "of history yet.\n"
        + "=" * 60
    )
    return {"report": report}
