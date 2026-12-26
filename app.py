from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px

from crypto_agent.data import (
    TOP_COINS, fetch_market_overview, fetch_coin_history, fetch_coin_news,
    fetch_fear_greed, fetch_derivatives_snapshot,
)
from crypto_agent.indicators import calculate_indicators, summarize_technicals
from crypto_agent.forecasting import build_forecast
from crypto_agent.sentiment import build_market_sentiment
from crypto_agent.content import generate_social_pack
from crypto_agent.agent import answer_market_question

st.set_page_config(page_title="Crypto Market Intelligence", page_icon="₿", layout="wide")

st.title("₿ Crypto Market Intelligence")
st.caption("Market data, technical analysis, sentiment, scenario forecasts and social content. Research tool only; not investment advice.")

with st.sidebar:
    st.header("Market controls")
    coin_options = {f'{c["name"]} ({c["symbol"].upper()})': c["id"] for c in TOP_COINS}
    default_labels = list(coin_options)[:10]
    selected_labels = st.multiselect(
        "Watchlist (up to 10)",
        options=list(coin_options),
        default=default_labels,
        max_selections=10,
    )
    selected_ids = [coin_options[x] for x in selected_labels]
    selected_coin = st.selectbox(
        "Coin for detailed analysis",
        options=selected_ids or [TOP_COINS[0]["id"]],
        format_func=lambda cid: next((f'{c["name"]} ({c["symbol"].upper()})' for c in TOP_COINS if c["id"] == cid), cid),
    )
    lookback = st.selectbox("History", ["90 days", "180 days", "1 year", "2 years"], index=2)
    days = {"90 days": 90, "180 days": 180, "1 year": 365, "2 years": 730}[lookback]
    st.caption("Free public endpoints may throttle requests. Data timestamps and source labels are shown where available.")

tabs = st.tabs(["Overview", "Coin analysis", "Sentiment & news", "Forecast", "Social studio", "AI research chat"])

with tabs[0]:
    st.subheader("Crypto market overview")
    with st.spinner("Loading market data..."):
        overview, source, error = fetch_market_overview(selected_ids or [c["id"] for c in TOP_COINS[:10]])
    if error:
        st.warning(error)
    st.caption(f"Market data source: {source}")
    if overview.empty:
        st.info("Market data is unavailable right now. Try again later or check your connection.")
    else:
        cols = st.columns(4)
        for col, (label, key, fmt) in zip(cols, [
            ("Tracked assets", "name", None),
            ("Total tracked market cap", "market_cap", "money"),
            ("24h volume", "total_volume", "money"),
            ("Average 24h move", "price_change_percentage_24h", "pct"),
        ]):
            if key == "name":
                col.metric(label, len(overview))
            elif fmt == "money":
                val = pd.to_numeric(overview[key], errors="coerce").sum()
                col.metric(label, f"${val:,.0f}" if pd.notna(val) else "—")
            else:
                val = pd.to_numeric(overview[key], errors="coerce").mean()
                col.metric(label, f"{val:+.2f}%" if pd.notna(val) else "—")
        display = overview.copy()
        if "current_price" in display:
            display["current_price"] = display["current_price"].map(lambda x: f"${x:,.6g}" if pd.notna(x) else "—")
        if "market_cap" in display:
            display["market_cap"] = display["market_cap"].map(lambda x: f"${x:,.0f}" if pd.notna(x) else "—")
        st.dataframe(display, use_container_width=True, hide_index=True)
        if "price_change_percentage_24h" in overview:
            chart = overview[["symbol", "price_change_percentage_24h"]].dropna().sort_values("price_change_percentage_24h")
            if not chart.empty:
                fig = px.bar(chart, x="symbol", y="price_change_percentage_24h",
                             title="24-hour price change (%)", labels={"symbol":"Asset","price_change_percentage_24h":"Change (%)"})
                st.plotly_chart(fig, use_container_width=True)

with tabs[1]:
    st.subheader("Coin technical analysis")
    history, source, err = fetch_coin_history(selected_coin, days)
    st.caption(f"Historical data source: {source}")
    if err:
        st.warning(err)
    if history.empty:
        st.info("No historical candles available for this coin.")
    else:
        enriched = calculate_indicators(history)
        latest = enriched.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Latest close", f"${latest['close']:,.6g}")
        c2.metric("RSI (14)", f"{latest['rsi_14']:.1f}" if pd.notna(latest["rsi_14"]) else "—")
        c3.metric("MACD", f"{latest['macd']:.5g}" if pd.notna(latest["macd"]) else "—")
        c4.metric("Volume", f"{latest['volume']:,.4g}" if pd.notna(latest["volume"]) else "—")
        fig = px.line(enriched.reset_index(), x="date", y="close", title=f"{selected_coin.upper()} price history (USD)")
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.line(enriched.reset_index(), x="date", y=["ema_20", "ema_50", "ema_200"],
                       title="Exponential moving averages")
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("**Technical summary**")
        st.write(summarize_technicals(enriched))
        with st.expander("Indicator data"):
            st.dataframe(enriched.tail(30), use_container_width=True)

with tabs[2]:
    st.subheader("Market sentiment")
    fg, fg_source, fg_error = fetch_fear_greed()
    sentiment = build_market_sentiment(fg, overview if "overview" in locals() else pd.DataFrame())
    if fg_error:
        st.warning(fg_error)
    st.caption(f"Fear & Greed source: {fg_source}")
    if fg:
        a, b = st.columns(2)
        a.metric("Fear & Greed", f'{fg["value"]}/100')
        b.metric("Classification", fg["classification"])
    st.write(sentiment["summary"])
    st.write("**Evidence and limitations**")
    for item in sentiment["evidence"]:
        st.write(f"- {item}")
    st.info("A single sentiment index is not a complete measure of market positioning. Social sentiment and derivatives data may be incomplete.")
    from crypto_agent.data import fetch_derivatives_snapshot
    derivatives, derivatives_source, derivatives_error = fetch_derivatives_snapshot("BTCUSDT")
    st.markdown("### Bitcoin derivatives snapshot")
    st.caption(f"Source: {derivatives_source}")
    if derivatives:
        d1, d2 = st.columns(2)
        rate = derivatives.get("funding_rate")
        oi = derivatives.get("open_interest_contracts")
        d1.metric("Latest funding rate", f"{rate * 100:.5f}%" if rate is not None else "—")
        d2.metric("Open interest (contracts)", f"{oi:,.0f}" if oi is not None else "—")
    elif derivatives_error:
        st.caption(derivatives_error)
    news, news_source, news_error = fetch_coin_news()
    st.markdown("### Crypto headlines")
    st.caption(f"News source: {news_source}")
    if news_error:
        st.warning(news_error)
    if news.empty:
        st.info("No headlines returned.")
    else:
        for _, item in news.head(12).iterrows():
            st.markdown(f"**[{item['title']}]({item['link']})**")
            st.caption(f"{item.get('published', '')} · {item.get('source', '')}")

with tabs[3]:
    st.subheader("Forecasting laboratory")
    st.caption("Forecasts are uncertain scenarios, not guarantees. Model outputs are experimental and must be backtested before use.")
    f_history, f_source, f_err = fetch_coin_history(selected_coin, days=max(days, 365))
    if f_err:
        st.warning(f_err)
    if f_history.empty:
        st.info("Historical data is required to build a forecast.")
    else:
        forecast = build_forecast(f_history)
        st.caption(f"Input source: {f_source}")
        if forecast.get("error"):
            st.warning(forecast["error"])
        else:
            x, y, z = st.columns(3)
            x.metric("Technical bias", forecast["technical_bias"])
            y.metric("ML direction", forecast["ml_direction"])
            z.metric("Model test accuracy", forecast["test_accuracy"])
            st.markdown("**Scenario probabilities (model estimates, not calibrated guarantees)**")
            st.dataframe(pd.DataFrame(forecast["scenarios"]), hide_index=True, use_container_width=True)
            st.write(forecast["explanation"])
            st.caption(f"Forecast horizon: {forecast['horizon']} trading days. Last observation: {forecast['as_of']}.")

with tabs[4]:
    st.subheader("Social media content studio")
    st.write("Generate platform-adapted drafts from the current market evidence. Review before publishing.")
    topic = st.text_input("Topic / asset", value=selected_coin.upper())
    tone = st.selectbox("Tone", ["Analytical", "Educational", "Conversational", "Cautious"])
    if st.button("Generate social content", type="primary"):
        with st.spinner("Preparing platform drafts..."):
            social_history, _, _ = fetch_coin_history(selected_coin, max(days, 90))
            tech = summarize_technicals(calculate_indicators(social_history)) if not social_history.empty else "Technical data unavailable."
            fg_now, _, _ = fetch_fear_greed()
            news_now, _, _ = fetch_coin_news()
            headlines = news_now.head(5)["title"].tolist() if not news_now.empty else []
            pack = generate_social_pack(topic, tone, tech, fg_now, headlines)
        for platform, content in pack.items():
            with st.expander(platform, expanded=True):
                st.text_area(f"{platform} draft", content, height=150, key=f"draft_{platform}")

with tabs[5]:
    st.subheader("Ask the crypto research agent")
    st.caption("The assistant can explain available market observations. It does not execute trades.")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("Ask about BTC, sentiment, indicators, risks or market scenarios...")
    if prompt:
        st.session_state.messages.append({"role":"user", "content":prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Reviewing available market evidence..."):
                answer = answer_market_question(prompt, selected_coin, days)
            st.markdown(answer)
        st.session_state.messages.append({"role":"assistant", "content":answer})

st.divider()
st.caption("Sources can be delayed, incomplete or unavailable. Forecasts and AI commentary are informational only, not financial advice.")
