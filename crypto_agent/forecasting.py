from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

FEATURES = ["ret_1","ret_3","ret_7","vol_7","vol_21","rsi","ema_gap","macd_gap"]

def _features(history):
    from .indicators import calculate_indicators
    df = calculate_indicators(history).copy()
    c = df["close"]
    df["ret_1"] = c.pct_change()
    df["ret_3"] = c.pct_change(3)
    df["ret_7"] = c.pct_change(7)
    df["vol_7"] = df["ret_1"].rolling(7).std()
    df["vol_21"] = df["ret_1"].rolling(21).std()
    df["rsi"] = df["rsi_14"]
    df["ema_gap"] = c / df["ema_50"] - 1
    df["macd_gap"] = df["macd_hist"] / c
    # Target: direction over next 7 daily observations.
    df["target"] = ((c.shift(-7) / c - 1) > 0).astype(int)
    # The final seven rows have no known forward outcome; exclude them, not label them as down.
    df = df.iloc[:-7]
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["target"])

def build_forecast(history: pd.DataFrame) -> dict:
    if history is None or len(history) < 100:
        return {"error":"At least 100 daily observations are required for this experimental forecast."}
    from .indicators import calculate_indicators
    tech = calculate_indicators(history)
    last = tech.iloc[-1]
    price = float(last["close"])
    score = 0
    if pd.notna(last["ema_20"]) and pd.notna(last["ema_50"]) and last["ema_20"] > last["ema_50"]: score += 1
    if pd.notna(last["ema_50"]) and pd.notna(last["ema_200"]) and last["ema_50"] > last["ema_200"]: score += 1
    if pd.notna(last["macd_hist"]) and last["macd_hist"] > 0: score += 1
    if pd.notna(last["rsi_14"]) and 45 <= last["rsi_14"] <= 70: score += 1
    tech_bias = "Bullish" if score >= 3 else "Bearish" if score <= 1 else "Mixed"

    data = _features(history)
    if len(data) < 80:
        return {"error":"Not enough clean feature rows to train and test the experimental model."}
    split = int(len(data)*0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    model = RandomForestClassifier(n_estimators=160, max_depth=5, min_samples_leaf=5,
                                   class_weight="balanced", random_state=42)
    model.fit(train[FEATURES], train["target"])
    pred = model.predict(test[FEATURES])
    accuracy = accuracy_score(test["target"], pred)
    latest_features = data[FEATURES].iloc[[-1]]
    probs = model.predict_proba(latest_features)[0]
    classes = list(model.classes_)
    prob_up = float(probs[classes.index(1)]) if 1 in classes else 0.0
    prob_down = 1-prob_up
    ml_direction = "Bullish" if prob_up >= 0.55 else "Bearish" if prob_up <= 0.45 else "Unclear"
    scenarios = [
        {"Scenario":"Positive 7-day direction","Model estimate":f"{prob_up*100:.1f}%"},
        {"Scenario":"Negative / flat 7-day direction","Model estimate":f"{prob_down*100:.1f}%"},
    ]
    return {
        "technical_bias":tech_bias, "ml_direction":ml_direction,
        "test_accuracy":f"{accuracy*100:.1f}% (chronological holdout; direction only)",
        "scenarios":scenarios, "horizon":7,
        "as_of":str(pd.to_datetime(history.index[-1]).date()),
        "explanation":(
            f"Technical rule score: {score}/4. The Random Forest estimates the historical frequency of a positive "
            f"7-day direction from price-derived features. Holdout accuracy is {accuracy*100:.1f}%; this is not "
            "evidence of profitability, and the model is not probability-calibrated. It excludes fees, slippage, "
            "regime changes and external news. Treat disagreement between technical and ML outputs as uncertainty."
        )
    }
