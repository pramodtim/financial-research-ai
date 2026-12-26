from __future__ import annotations
import streamlit as st
from .data import fetch_coin_history, fetch_fear_greed, fetch_market_overview, fetch_coin_news
from .indicators import calculate_indicators, summarize_technicals
from .forecasting import build_forecast
from .sentiment import build_market_sentiment

def answer_market_question(prompt: str, coin_id: str, days: int) -> str:
    api_key = st.secrets.get("GROQ_API_KEY", "")
    if not api_key:
        return "Add GROQ_API_KEY to Streamlit secrets to enable the AI research chat."
    try:
        from groq import Groq
        history, source, err = fetch_coin_history(coin_id, days=max(days, 365))
        tech = summarize_technicals(calculate_indicators(history)) if not history.empty else "Unavailable"
        fg, _, _ = fetch_fear_greed()
        overview, _, _ = fetch_market_overview([coin_id])
        sentiment = build_market_sentiment(fg, overview)
        forecast = build_forecast(history) if not history.empty else {"error":"Unavailable"}
        news, _, _ = fetch_coin_news()
        headlines = news.head(5)["title"].tolist() if not news.empty else []
        context = {
            "asset_id":coin_id, "history_source":source, "history_error":err,
            "technical_summary":tech, "sentiment":sentiment,
            "experimental_forecast":forecast, "recent_headlines":headlines,
        }
        model = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-20b")
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role":"system","content":(
                    "You are a cryptocurrency market research assistant. Answer using only the supplied context. "
                    "Never invent live prices, statistics, news, probabilities or technical levels. Explicitly say "
                    "when data is missing or stale. Explain uncertainty. Do not give personalized investment advice "
                    "or tell users to buy/sell. Forecasts are experimental, not guarantees."
                )},
                {"role":"user","content":f"Question: {prompt}\nAvailable evidence: {context}"}
            ],
            max_completion_tokens=1200,
        )
        return response.choices[0].message.content or "No answer generated."
    except Exception as exc:
        return f"AI research request failed ({type(exc).__name__}). Check the Groq key, model and service limits."
