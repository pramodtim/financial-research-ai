from __future__ import annotations
import time
import requests
import pandas as pd
import yfinance as yf
import feedparser
import streamlit as st

COINGECKO = "https://api.coingecko.com/api/v3"
TOP_COINS = [
    {"id":"bitcoin","symbol":"btc","name":"Bitcoin"},
    {"id":"ethereum","symbol":"eth","name":"Ethereum"},
    {"id":"tether","symbol":"usdt","name":"Tether"},
    {"id":"binancecoin","symbol":"bnb","name":"BNB"},
    {"id":"solana","symbol":"sol","name":"Solana"},
    {"id":"ripple","symbol":"xrp","name":"XRP"},
    {"id":"usd-coin","symbol":"usdc","name":"USDC"},
    {"id":"dogecoin","symbol":"doge","name":"Dogecoin"},
    {"id":"tron","symbol":"trx","name":"TRON"},
    {"id":"the-open-network","symbol":"ton","name":"Toncoin"},
    {"id":"cardano","symbol":"ada","name":"Cardano"},
    {"id":"avalanche-2","symbol":"avax","name":"Avalanche"},
    {"id":"shiba-inu","symbol":"shib","name":"Shiba Inu"},
    {"id":"chainlink","symbol":"link","name":"Chainlink"},
    {"id":"bitcoin-cash","symbol":"bch","name":"Bitcoin Cash"},
    {"id":"polkadot","symbol":"dot","name":"Polkadot"},
    {"id":"near","symbol":"near","name":"NEAR Protocol"},
    {"id":"uniswap","symbol":"uni","name":"Uniswap"},
    {"id":"litecoin","symbol":"ltc","name":"Litecoin"},
    {"id":"stellar","symbol":"xlm","name":"Stellar"},
    {"id":"internet-computer","symbol":"icp","name":"Internet Computer"},
    {"id":"ethereum-classic","symbol":"etc","name":"Ethereum Classic"},
    {"id":"monero","symbol":"xmr","name":"Monero"},
    {"id":"aptos","symbol":"apt","name":"Aptos"},
    {"id":"filecoin","symbol":"fil","name":"Filecoin"},
    {"id":"hedera-hashgraph","symbol":"hbar","name":"Hedera"},
    {"id":"arbitrum","symbol":"arb","name":"Arbitrum"},
    {"id":"optimism","symbol":"op","name":"Optimism"},
    {"id":"cosmos","symbol":"atom","name":"Cosmos"},
    {"id":"aave","symbol":"aave","name":"Aave"},
]

def _get(url, params=None, timeout=15):
    response = requests.get(url, params=params, timeout=timeout, headers={"User-Agent":"CryptoMarketIntelligence/1.0"})
    response.raise_for_status()
    return response.json()

@st.cache_data(ttl=120, show_spinner=False)
def fetch_market_overview(ids: list[str]):
    ids = ids or [c["id"] for c in TOP_COINS[:10]]
    try:
        data = _get(f"{COINGECKO}/coins/markets", {
            "vs_currency":"usd", "ids":",".join(ids), "order":"market_cap_desc",
            "per_page":50, "page":1, "sparkline":"false", "price_change_percentage":"24h,7d"
        })
        df = pd.DataFrame(data)
        if df.empty:
            return df, "CoinGecko", "CoinGecko returned no market rows."
        keep = [c for c in ["name","symbol","current_price","market_cap","total_volume",
                "price_change_percentage_24h","price_change_percentage_7d_in_currency",
                "market_cap_rank","last_updated"] if c in df.columns]
        return df[keep], "CoinGecko public API", None
    except Exception as exc:
        # Public Yahoo Finance quote fallback for a small watchlist
        rows = []
        mapping = {c["id"]: c for c in TOP_COINS}
        for cid in ids[:10]:
            coin = mapping.get(cid)
            if not coin: continue
            try:
                t = yf.Ticker(f'{coin["symbol"].upper()}-USD')
                hist = t.history(period="5d", interval="1d")
                if not hist.empty:
                    last = float(hist["Close"].iloc[-1])
                    prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else last
                    rows.append({"name":coin["name"],"symbol":coin["symbol"],"current_price":last,
                                 "market_cap":None,"total_volume":float(hist["Volume"].iloc[-1]),
                                 "price_change_percentage_24h":((last/prev)-1)*100 if prev else None})
            except Exception:
                pass
        if rows:
            return pd.DataFrame(rows), "Yahoo Finance fallback (daily candles)", f"CoinGecko unavailable: {type(exc).__name__}. Fallback data may be delayed."
        return pd.DataFrame(), "Unavailable", f"Market data could not be loaded ({type(exc).__name__})."

@st.cache_data(ttl=300, show_spinner=False)
def fetch_coin_history(coin_id: str, days: int = 365):
    coin = next((c for c in TOP_COINS if c["id"] == coin_id), None)
    if not coin:
        return pd.DataFrame(), "Unavailable", "Coin is not in the configured top-30 universe."
    try:
        data = _get(f"{COINGECKO}/coins/{coin_id}/market_chart", {"vs_currency":"usd","days":str(days)})
        prices = pd.DataFrame(data.get("prices", []), columns=["timestamp","close"])
        volumes = pd.DataFrame(data.get("total_volumes", []), columns=["timestamp","volume"])
        if prices.empty:
            raise ValueError("No price history returned")
        df = prices.merge(volumes, on="timestamp", how="left")
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert(None)
        df = df.drop(columns=["timestamp"]).set_index("date").sort_index()
        # CoinGecko market_chart can return intraday points; resample consistently to daily.
        df = df.resample("1D").agg({"close":"last","volume":"mean"}).dropna(subset=["close"])
        return df, "CoinGecko market_chart", None
    except Exception as exc:
        try:
            hist = yf.Ticker(f'{coin["symbol"].upper()}-USD').history(period="2y", interval="1d", auto_adjust=True)
            if not hist.empty:
                out = hist.rename(columns={"Close":"close","Volume":"volume"})[["close","volume"]].tail(days)
                out.index = pd.to_datetime(out.index).tz_localize(None)
                out.index.name = "date"
                return out, "Yahoo Finance fallback (daily)", f"CoinGecko unavailable: {type(exc).__name__}."
        except Exception:
            pass
        return pd.DataFrame(), "Unavailable", f"Historical data unavailable ({type(exc).__name__})."

@st.cache_data(ttl=900, show_spinner=False)
def fetch_fear_greed():
    try:
        data = _get("https://api.alternative.me/fng/", {"limit":1,"format":"json"})
        item = data["data"][0]
        return {"value":int(item["value"]), "classification":item["value_classification"],
                "timestamp":item.get("timestamp")}, "Alternative.me Fear & Greed", None
    except Exception as exc:
        return None, "Unavailable", f"Fear & Greed unavailable ({type(exc).__name__})."

@st.cache_data(ttl=600, show_spinner=False)
def fetch_coin_news():
    feeds = [
        ("CoinDesk","https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("Cointelegraph","https://cointelegraph.com/rss"),
        ("Decrypt","https://decrypt.co/feed"),
    ]
    rows, errors = [], []
    for source, url in feeds:
        try:
            parsed = feedparser.parse(url)
            for entry in parsed.entries[:10]:
                rows.append({"title":entry.get("title","Untitled"),"link":entry.get("link","#"),
                             "published":entry.get("published",""),"source":source})
        except Exception as exc:
            errors.append(type(exc).__name__)
    df = pd.DataFrame(rows).drop_duplicates(subset=["link"]) if rows else pd.DataFrame()
    if not df.empty:
        return df, "Public RSS feeds", None
    return df, "Unavailable", "News feeds could not be loaded."

@st.cache_data(ttl=180, show_spinner=False)
def fetch_derivatives_snapshot(symbol: str = "BTCUSDT"):
    try:
        data = _get("https://fapi.binance.com/fapi/v1/fundingRate", {"symbol":symbol,"limit":1})
        oi = _get("https://fapi.binance.com/fapi/v1/openInterest", {"symbol":symbol})
        return {"funding_rate":float(data[-1]["fundingRate"]) if data else None,
                "open_interest_contracts":float(oi.get("openInterest"))}, "Binance public futures API", None
    except Exception as exc:
        return None, "Unavailable", f"Derivatives snapshot unavailable ({type(exc).__name__})."
