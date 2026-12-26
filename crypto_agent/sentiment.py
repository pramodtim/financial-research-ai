from __future__ import annotations
import pandas as pd

def build_market_sentiment(fear_greed, market_df: pd.DataFrame) -> dict:
    evidence = []
    score_parts = []
    if fear_greed:
        value = fear_greed["value"]
        evidence.append(f"Fear & Greed index is {value}/100 ({fear_greed['classification']}).")
        score_parts.append(value)
    else:
        evidence.append("Fear & Greed index unavailable.")
    if market_df is not None and not market_df.empty and "price_change_percentage_24h" in market_df:
        moves = pd.to_numeric(market_df["price_change_percentage_24h"], errors="coerce").dropna()
        if not moves.empty:
            breadth = float((moves > 0).mean() * 100)
            avg = float(moves.mean())
            evidence.append(f"{breadth:.0f}% of tracked coins are positive over 24h; mean move is {avg:+.2f}%.")
            score_parts.append(max(0, min(100, 50 + avg*3)))
        else:
            evidence.append("24-hour breadth unavailable.")
    else:
        evidence.append("Tracked-coin breadth unavailable.")
    if score_parts:
        score = sum(score_parts)/len(score_parts)
        label = "Bullish" if score >= 60 else "Bearish" if score <= 40 else "Mixed / neutral"
        summary = f"Composite indicative sentiment: {label} ({score:.0f}/100). This combines only the available indicators and is not a validated predictive score."
    else:
        summary = "Insufficient current evidence to estimate market sentiment."
    return {"summary":summary, "evidence":evidence}
