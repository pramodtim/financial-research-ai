import json
import pandas as pd
import plotly.express as px
import streamlit as st
from groq import Groq

from analytics import (
    VALID_PERIODS,
    build_normalized_frame,
    compute_correlation_matrix,
    compute_metrics,
    fetch_asset_snapshot,
    fetch_history,
    normalize_symbol,
)

st.set_page_config(page_title="Financial Research AI", page_icon="📊", layout="wide")
st.title("📊 Financial Research AI")
st.caption(
    "Free-tier analytical research assistant for stocks & crypto. "
    "Data via Yahoo Finance may be delayed; not investment advice."
)

api_key = st.secrets.get("GROQ_API_KEY", "")
if not api_key:
    st.error("Add GROQ_API_KEY in Streamlit Community Cloud → App settings → Secrets.")
    st.stop()

MODEL = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-20b")
client = Groq(api_key=api_key)

# Sidebar controls
with st.sidebar:
    st.header("Analysis Controls")
    tickers_raw = st.text_input("Tickers (comma-separated)", value="BTC-USD, AAPL, NVDA")
    period = st.selectbox("Lookback period", list(VALID_PERIODS), index=3)
    if st.button("Clear chat memory"):
        st.session_state.pop("chat_history", None)
        st.rerun()
    st.caption(f"Model: {MODEL}")

tickers = [normalize_symbol(t) for t in tickers_raw.split(",") if normalize_symbol(t)][:6]

# Deterministic quant dashboard (works even if Groq is rate-limited)
if tickers:
    rows = []
    for sym in tickers:
        hist = fetch_history(sym, period=period)
        metrics = compute_metrics(hist, sym, period=period)
        snap = fetch_asset_snapshot(sym)
        if "error" not in metrics:
            rows.append(
                {
                    "Ticker": sym,
                    "Currency": snap.get("currency", "USD"),
                    "Type": snap.get("quote_type", "N/A"),
                    "Close": metrics["latest_close"],
                    f"{period} Return %": metrics["total_return_pct"],
                    "Ann. Vol %": metrics["ann_volatility_pct"],
                    "Max DD %": metrics["max_drawdown_pct"],
                    "Sharpe (Rf=0)": metrics["sharpe_approx_rf0"],
                    "End Date": metrics["end_date"],
                }
            )
    if rows:
        st.subheader("Quantitative Snapshot")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        norm_df = build_normalized_frame(tickers, period=period)
        if not norm_df.empty:
            fig = px.line(
                norm_df,
                title=f"Normalized Performance (Base = 100, {period})",
                labels={"value": "Indexed Value", "index": "Date", "variable": "Ticker"},
            )
            st.plotly_chart(fig, use_container_width=True)

        corr_df = compute_correlation_matrix(tickers, period=period)
        if not corr_df.empty:
            with st.expander("Daily Return Correlation Matrix"):
                st.dataframe(corr_df.round(2), use_container_width=True)

# Tool definitions for Groq
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_asset_analytics",
            "description": "Retrieve cached historical metrics (return, volatility, max drawdown, SMAs) and basic asset snapshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Ticker e.g. BTC-USD, AAPL"},
                    "period": {"type": "string", "enum": list(VALID_PERIODS), "default": "1y"},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_pair_correlation",
            "description": "Retrieve daily return correlation matrix across 2 to 6 tickers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {"type": "array", "items": {"type": "string"}},
                    "period": {"type": "string", "enum": list(VALID_PERIODS), "default": "1y"},
                },
                "required": ["symbols"],
            },
        },
    },
]


def execute_tool(name: str, args: dict) -> dict:
    if name == "get_asset_analytics":
        sym = normalize_symbol(str(args.get("symbol", "")))
        per = str(args.get("period", period))
        hist = fetch_history(sym, period=per)
        metrics = compute_metrics(hist, sym, period=per)
        snap = fetch_asset_snapshot(sym)
        return {"metrics": metrics, "snapshot": snap}
    if name == "get_pair_correlation":
        syms = [normalize_symbol(str(s)) for s in (args.get("symbols") or [])][:6]
        per = str(args.get("period", period))
        corr = compute_correlation_matrix(syms, period=per)
        if corr.empty:
            return {"error": "Not enough overlapping return history."}
        return {"period": per, "correlation": corr.round(3).to_dict()}
    return {"error": f"Unknown tool: {name}"}


def run_agent(user_prompt: str, prior_turns: list[dict], max_iterations: int = 5) -> str:
    system_msg = {
        "role": "system",
        "content": (
            "You are Financial Research AI. Use tools for all metrics and comparisons. "
            "Never invent prices, returns, or ratios. Explicitly mention currencies, "
            "lookback periods, end dates, and asset-class differences (e.g., 24/7 crypto vs equities). "
            "Keep educational tone; no personalized financial advice."
        ),
    }
    # Keep last 6 messages to stay inside free-tier token budgets
    messages = [system_msg] + prior_turns[-6:] + [{"role": "user", "content": user_prompt}]

    for _ in range(max_iterations):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_completion_tokens=1600,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or "Empty response."

        messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = execute_tool(tc.function.name, args)
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}
            )
    return "Tool-call limit reached. Try a narrower question."


st.session_state.setdefault("chat_history", [])

for turn in st.session_state["chat_history"]:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

prompt = st.chat_input("Ask for risk, drawdown, correlation, or comparison analysis…")
if prompt:
    st.session_state["chat_history"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running quantitative tools & drafting report…"):
            try:
                answer = run_agent(prompt, st.session_state["chat_history"][:-1])
            except Exception as exc:
                answer = (
                    f"LLM call failed (`{type(exc).__name__}`). "
                    "The quantitative table and chart above remain valid; retry in a moment."
                )
        st.markdown(answer)
    st.session_state["chat_history"].append({"role": "assistant", "content": answer})

if st.session_state["chat_history"]:
    md_export = "\n\n".join(
        f"**{t['role'].title()}:** {t['content']}" for t in st.session_state["chat_history"]
    )
    st.download_button(
        "Download conversation as Markdown",
        data=f"# Financial Research AI Session\n\n{md_export}\n",
        file_name="financial_research_session.md",
        mime="text/markdown",
    )