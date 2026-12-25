from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

VALID_PERIODS = ("1mo", "3mo", "6mo", "1y", "2y", "5y")


def normalize_symbol(symbol: str) -> str:
    return (symbol or "").strip().upper()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    sym = normalize_symbol(symbol)
    if not sym or len(sym) > 20:
        return pd.DataFrame()
    if period not in VALID_PERIODS:
        period = "1y"

    try:
        df = yf.Ticker(sym).history(period=period, interval="1d", auto_adjust=True)
        if df is None or df.empty or "Close" not in df.columns:
            return pd.DataFrame()
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        clean = df[cols].dropna(how="all").copy()
        clean.index = pd.to_datetime(clean.index).tz_localize(None)
        return clean
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_asset_snapshot(symbol: str) -> dict:
    sym = normalize_symbol(symbol)
    if not sym or len(sym) > 20:
        return {"symbol": sym, "error": "Invalid ticker symbol."}

    try:
        ticker = yf.Ticker(sym)
        info = ticker.info or {}
        currency = "USD"
        try:
            currency = ticker.fast_info.get("currency") or info.get("currency") or "USD"
        except Exception:
            currency = info.get("currency") or "USD"

        return {
            "symbol": sym,
            "name": info.get("shortName") or info.get("longName") or sym,
            "quote_type": info.get("quoteType") or "UNKNOWN",
            "sector": info.get("sector") or "N/A",
            "currency": currency,
            "market_cap": info.get("marketCap"),
            "trailing_pe": info.get("trailingPE"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
        }
    except Exception as exc:
        return {"symbol": sym, "error": f"Snapshot unavailable: {type(exc).__name__}"}


def compute_metrics(df: pd.DataFrame, symbol: str, period: str) -> dict:
    if df.empty or "Close" not in df.columns:
        return {"symbol": symbol, "period": period, "error": "No price history available."}

    close = df["Close"].dropna()
    if len(close) < 2:
        return {"symbol": symbol, "period": period, "error": "Insufficient history."}

    daily_ret = close.pct_change().dropna()
    total_return = (close.iloc[-1] / close.iloc[0]) - 1.0
    ann_vol = daily_ret.std() * np.sqrt(252) if len(daily_ret) > 1 else np.nan
    sharpe_rf0 = (
        (daily_ret.mean() / daily_ret.std()) * np.sqrt(252)
        if len(daily_ret) > 1 and daily_ret.std() > 0
        else np.nan
    )

    rolling_max = close.cummax()
    drawdown = (close / rolling_max) - 1.0
    max_drawdown = drawdown.min()

    sma_50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else np.nan
    sma_200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else np.nan

    return {
        "symbol": symbol,
        "period": period,
        "start_date": str(close.index[0].date()),
        "end_date": str(close.index[-1].date()),
        "latest_close": round(float(close.iloc[-1]), 6),
        "total_return_pct": round(float(total_return * 100), 2),
        "ann_volatility_pct": None if pd.isna(ann_vol) else round(float(ann_vol * 100), 2),
        "sharpe_approx_rf0": None if pd.isna(sharpe_rf0) else round(float(sharpe_rf0), 2),
        "max_drawdown_pct": round(float(max_drawdown * 100), 2),
        "sma_50": None if pd.isna(sma_50) else round(float(sma_50), 6),
        "sma_200": None if pd.isna(sma_200) else round(float(sma_200), 6),
    }


def build_normalized_frame(symbols: list[str], period: str) -> pd.DataFrame:
    series_map = {}
    for raw in symbols:
        sym = normalize_symbol(raw)
        df = fetch_history(sym, period=period)
        if not df.empty:
            close = df["Close"].dropna()
            if len(close) >= 2 and close.iloc[0] != 0:
                series_map[sym] = (close / close.iloc[0]) * 100.0
    if not series_map:
        return pd.DataFrame()
    return pd.DataFrame(series_map).ffill().dropna(how="all")


def compute_correlation_matrix(symbols: list[str], period: str) -> pd.DataFrame:
    ret_map = {}
    for raw in symbols:
        sym = normalize_symbol(raw)
        df = fetch_history(sym, period=period)
        if not df.empty:
            r = df["Close"].dropna().pct_change().dropna()
            if len(r) >= 5:
                ret_map[sym] = r
    if len(ret_map) < 2:
        return pd.DataFrame()
    return pd.DataFrame(ret_map).corr()