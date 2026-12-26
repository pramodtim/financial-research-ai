from __future__ import annotations
import numpy as np
import pandas as pd

def calculate_indicators(history: pd.DataFrame) -> pd.DataFrame:
    if history is None or history.empty or "close" not in history:
        return pd.DataFrame()
    df = history.copy().sort_index()
    close = pd.to_numeric(df["close"], errors="coerce")
    df["close"] = close
    df["return_1d"] = close.pct_change()
    df["sma_50"] = close.rolling(50).mean()
    df["sma_200"] = close.rolling(200).mean()
    df["ema_20"] = close.ewm(span=20, adjust=False).mean()
    df["ema_50"] = close.ewm(span=50, adjust=False).mean()
    df["ema_200"] = close.ewm(span=200, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    df["bb_upper"], df["bb_lower"] = mid + 2*std, mid - 2*std
    df["volatility_30d"] = df["return_1d"].rolling(30).std() * np.sqrt(365) * 100
    df["drawdown"] = close / close.cummax() - 1
    return df

def summarize_technicals(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "Technical data unavailable."
    row = df.iloc[-1]
    close = row.get("close", np.nan)
    rsi = row.get("rsi_14", np.nan)
    trend = "above" if pd.notna(row.get("ema_50")) and close > row["ema_50"] else "below"
    macd = "positive" if pd.notna(row.get("macd_hist")) and row["macd_hist"] > 0 else "negative"
    rsi_text = f"{rsi:.1f}" if pd.notna(rsi) else "not available"
    return (f"Latest close: ${close:,.6g}. Price is {trend} EMA50. RSI(14): {rsi_text}. "
            f"MACD histogram is {macd}. 30-day annualized volatility: "
            f"{row.get('volatility_30d', np.nan):.1f}% where available. "
            "These indicators describe historical conditions; they do not predict outcomes with certainty.")
