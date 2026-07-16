"""
Technical indicator calculations used by the agent.

Kept as pure functions (DataFrame in -> DataFrame/Series out) so they're
independently testable without spinning up the graph or hitting the network.
"""

import pandas as pd
import numpy as np


def add_sma(df: pd.DataFrame, window: int, price_col: str = "Close") -> pd.DataFrame:
    """Add a Simple Moving Average column, e.g. SMA_10."""
    out = df.copy()
    out[f"SMA_{window}"] = out[price_col].rolling(window=window, min_periods=window).mean()
    return out


def add_rsi(df: pd.DataFrame, window: int = 14, price_col: str = "Close") -> pd.DataFrame:
    """
    Add a Relative Strength Index column (RSI_<window>) using Wilder's
    smoothing method (the standard/original RSI formulation).

    RSI = 100 - (100 / (1 + RS)), RS = avg_gain / avg_loss over `window` periods.
    """
    out = df.copy()
    delta = out[price_col].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's smoothing is an EMA with alpha = 1/window
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # When avg_loss is 0 (all gains), RSI should be 100
    rsi = rsi.where(avg_loss != 0, 100.0)

    out[f"RSI_{window}"] = rsi
    return out


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience wrapper: adds SMA_10, SMA_20, RSI_14 to a price DataFrame."""
    out = add_sma(df, 10)
    out = add_sma(out, 20)
    out = add_rsi(out, 14)
    return out


def latest_indicator_snapshot(df: pd.DataFrame) -> dict:
    """Pull the most recent row's indicator values into a plain dict."""
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    return {
        "date": str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1]),
        "close": round(float(last["Close"]), 2),
        "sma_10": round(float(last["SMA_10"]), 2) if pd.notna(last["SMA_10"]) else None,
        "sma_20": round(float(last["SMA_20"]), 2) if pd.notna(last["SMA_20"]) else None,
        "rsi_14": round(float(last["RSI_14"]), 2) if pd.notna(last["RSI_14"]) else None,
        "prev_sma_10": round(float(prev["SMA_10"]), 2) if pd.notna(prev["SMA_10"]) else None,
        "prev_sma_20": round(float(prev["SMA_20"]), 2) if pd.notna(prev["SMA_20"]) else None,
    }
