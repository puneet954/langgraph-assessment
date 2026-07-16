"""
State schema for the Stock Analysis LangGraph agent.

LangGraph agents pass a single shared state object between nodes.
Each node reads what it needs from the state and returns a dict of
updates that get merged back in.
"""

from typing import TypedDict, Optional, List, Dict, Any
import pandas as pd


class AgentState(TypedDict, total=False):
    # ---- input ----
    ticker: str                       # raw ticker as supplied by the user
    period_days: int                  # how many calendar days of history to pull

    # ---- working data (populated by nodes) ----
    price_data: Optional[pd.DataFrame]   # OHLCV history with indicator columns added
    company_name: Optional[str]

    indicators: Optional[Dict[str, Any]]     # latest indicator snapshot (sma10, sma20, rsi14, ...)
    recommendation: Optional[Dict[str, Any]] # {"action": "BUY"/"HOLD"/"SELL", "score": int, "reasons": [...]}

    report: Optional[str]             # final formatted text report

    # ---- control flow / error handling ----
    status: str                       # "ok" | "error" | "pending"
    error: Optional[str]              # human-readable error message, if any
    error_stage: Optional[str]        # which node raised the error, for debugging
