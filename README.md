# Financial Research AI

A small Streamlit web app that uses Groq tool calling and Yahoo Finance data to answer basic stock and cryptocurrency market-price research questions.

## Features
- Ask financial research questions in a web interface
- Retrieves latest available daily closing prices using `yfinance`
- Groq AI tool-calling agent can retrieve multiple tickers
- Download generated reports as Markdown

## Important limitations
- Yahoo Finance data through `yfinance` may be delayed, incomplete, or unavailable.
- This app uses daily close data, not guaranteed live prices.
- Groq API usage is subject to the provider's rate limits and plan terms.
- This is an educational research tool, not financial advice.
- Do not add API keys to source files or commit secrets to GitHub.

## Run locally (optional)
```bash
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your_groq_api_key"
```

Then run:
```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
4. In app settings → **Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```
5. Deploy the app.

Never commit `.streamlit/secrets.toml`.
