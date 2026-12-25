import json
import streamlit as st
import yfinance as yf
from groq import Groq

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Financial Research AI",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Financial Research AI")
st.caption(
    "An AI-powered research assistant for stocks and cryptocurrency. "
    "Market data may be delayed and is not investment advice."
)

# -----------------------------
# Secrets / API client
# -----------------------------
api_key = st.secrets.get("GROQ_API_KEY", "")

if not api_key:
    st.error(
        "Groq API key is not configured. Add GROQ_API_KEY in "
        "Streamlit Community Cloud → App settings → Secrets."
    )
    st.stop()

client = Groq(api_key=api_key)
MODEL = "openai/gpt-oss-20b"


# -----------------------------
# Market-data tool
# -----------------------------
def get_market_price(symbol: str) -> dict:
    """Return the latest available daily closing price for a Yahoo Finance ticker."""
    symbol = symbol.strip().upper()

    if not symbol or len(symbol) > 20:
        return {"error": "Invalid ticker symbol."}

    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="5d", interval="1d")

        if data.empty or "Close" not in data.columns:
            return {"symbol": symbol, "error": "No market data available."}

        latest = data.iloc[-1]
        close_price = float(latest["Close"])

        if close_price != close_price:  # NaN check
            return {"symbol": symbol, "error": "Price data was unavailable."}

        date_value = data.index[-1]
        date_text = str(date_value.date())

        # Yahoo ticker metadata can be incomplete. This is a display hint only.
        currency = "USD"
        try:
            currency = ticker.fast_info.get("currency") or "USD"
        except Exception:
            pass

        return {
            "symbol": symbol,
            "price": round(close_price, 6),
            "date": date_text,
            "currency": currency,
            "price_type": "latest available daily close",
            "source": "Yahoo Finance via yfinance",
        }

    except Exception as exc:
        return {
            "symbol": symbol,
            "error": f"Could not retrieve market data: {type(exc).__name__}",
        }


market_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_market_price",
            "description": (
                "Retrieve the latest available daily closing price for a stock "
                "or cryptocurrency using its Yahoo Finance ticker symbol. "
                "Examples: BTC-USD, ETH-USD, AAPL, NVDA, MSFT."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Yahoo Finance ticker symbol, such as BTC-USD or AAPL.",
                    }
                },
                "required": ["symbol"],
            },
        },
    }
]


# -----------------------------
# Tool-using agent loop
# -----------------------------
def run_financial_agent(question: str, max_iterations: int = 5) -> str:
    messages = [
        {
            "role": "system",
            "content": """
You are Financial Research AI, a careful financial research assistant.

You can retrieve market prices with the get_market_price tool.

Rules:
- Use the tool for questions requiring stock or crypto prices.
- Never invent or guess market prices.
- Clearly state ticker symbols, currencies, and the data dates.
- The tool returns the latest available daily close, not necessarily a live price.
- If a tool returns an error, explain that the data could not be retrieved.
- Compare assets when asked, but do not compare nominal prices as if they
  indicate which asset is more valuable.
- Explain relevant uncertainty and risks.
- Do not promise returns or present personalized financial advice.
- Use clear, beginner-friendly language.
"""
        },
        {"role": "user", "content": question},
    ]

    for _ in range(max_iterations):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=market_tools,
            tool_choice="auto",
            max_completion_tokens=1800,
        )

        message = response.choices[0].message

        if not message.tool_calls:
            return message.content or "The model returned an empty answer."

        messages.append(message.model_dump(exclude_none=True))

        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name

            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}

            if tool_name == "get_market_price":
                symbol = str(arguments.get("symbol", "")).upper()
                result = get_market_price(symbol)
            else:
                result = {"error": f"Unknown tool: {tool_name}"}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result),
                }
            )

    return (
        "The agent reached its tool-call limit before completing the answer. "
        "Please simplify the question and try again."
    )


# -----------------------------
# User interface
# -----------------------------
with st.sidebar:
    st.header("About")
    st.write(
        "Ask for market-price research on cryptocurrencies, stocks, "
        "or comparisons between assets."
    )
    st.info(
        "Data source: Yahoo Finance via yfinance. "
        "Prices are the latest available daily close and may be delayed."
    )
    st.caption(f"AI model: {MODEL}")
    st.caption("This tool is for educational research, not financial advice.")

examples = [
    "What is the latest available Bitcoin price in USD?",
    "Compare the latest available prices of Bitcoin and Apple stock.",
    "Compare Ethereum, Bitcoin, and NVIDIA using their latest available daily closes.",
    "Explain the difference between a stock and a cryptocurrency.",
]

st.subheader("Ask your research question")
selected_example = st.selectbox("Example questions", ["Choose an example…"] + examples)

question = st.text_area(
    "Your question",
    value="" if selected_example == "Choose an example…" else selected_example,
    placeholder="For example: Compare BTC-USD and AAPL using their latest available daily closing prices.",
    height=110,
)

generate = st.button("Generate research report", type="primary", use_container_width=True)

if generate:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Researching market data and preparing your report…"):
            try:
                report = run_financial_agent(question.strip())
                st.subheader("Research report")
                st.markdown(report)

                st.download_button(
                    label="Download report as Markdown",
                    data=f"# Financial Research AI Report\n\nQuestion: {question.strip()}\n\n{report}\n",
                    file_name="financial_research_report.md",
                    mime="text/markdown",
                )
            except Exception as exc:
                st.error(
                    "The report could not be generated. "
                    "Please try again. Error type: "
                    f"{type(exc).__name__}"
                )
                st.caption(
                    "Check the app logs in Streamlit Community Cloud for details. "
                    "Do not share your API key."
                )
