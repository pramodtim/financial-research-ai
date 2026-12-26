# Crypto Market Intelligence AI

A modular Streamlit cryptocurrency research dashboard built from the original Financial Research AI project.

## Features
- Crypto watchlist covering a configured top-30 universe
- Market overview and 24-hour movement
- Historical prices and technical indicators (RSI, MACD, EMA, Bollinger Bands, volatility and drawdown)
- Fear & Greed sentiment and market breadth
- Public crypto news RSS headlines
- Optional public Binance futures funding-rate/open-interest helper
- Experimental technical and machine-learning direction forecast
- Platform-specific social content drafts
- Groq-powered research chat

## Data sources and free-tier caveats
- CoinGecko public API: market and historical data. Public access is rate-limited and availability can vary.
- Yahoo Finance via yfinance: fallback historical/daily quote source; may be delayed or unavailable.
- Alternative.me: Fear & Greed index.
- Public RSS feeds: CoinDesk, Cointelegraph and Decrypt.
- Binance public futures endpoints: optional derivatives snapshot helper.

No API key is required for the public market data endpoints. Groq API key is required for AI chat and social post generation. Free tiers and model availability can change.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-20b"
```

Run:
```bash
streamlit run app.py
```

## Project structure
```text
crypto_market_intelligence/
├── app.py
├── crypto_agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── content.py
│   ├── data.py
│   ├── forecasting.py
│   ├── indicators.py
│   └── sentiment.py
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    └── secrets.toml.example
```

## Forecasting caveats
The current model is a baseline Random Forest trained on lagged price-derived features with a chronological holdout. Its reported accuracy is a simple directional metric, not a trading-performance measure. Probabilities are not calibrated. The model does not account for fees, slippage, liquidity, survivorship bias, regime shifts or external events. Do not use it as an automated trading signal.

Before relying on forecasts, add walk-forward validation, benchmark comparisons, probability calibration, leakage checks, transaction costs and paper-trading evaluation.

## Security
- Never commit `.streamlit/secrets.toml`, `.env` or API keys.
- Do not put credentials in Python source files.
- Review generated social posts before publishing.

## Disclaimer
For educational research only. Not financial advice. Crypto assets are volatile and can lose substantial value.
