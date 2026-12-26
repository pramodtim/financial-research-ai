from __future__ import annotations
import streamlit as st

PLATFORMS = {
    "X (Twitter)": "Write a concise X post, within typical post length. Include a clear hook and a few relevant hashtags.",
    "Telegram": "Write a readable Telegram market update with a short headline, bullets and risk caveat.",
    "LinkedIn": "Write a professional educational market commentary suitable for LinkedIn.",
    "Reddit": "Write a neutral Reddit discussion post that invites thoughtful discussion and avoids promotional hype.",
    "Instagram": "Write an accessible caption with a strong opening, short paragraphs and relevant hashtags.",
    "Facebook": "Write an informative community update in a friendly tone.",
    "YouTube community": "Write a concise YouTube Community market update and a question for viewers.",
}

def generate_social_pack(topic: str, tone: str, technical_summary: str, fear_greed, headlines: list[str]) -> dict:
    api_key = st.secrets.get("GROQ_API_KEY", "")
    model = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-20b")
    if not api_key:
        return {p:"Add GROQ_API_KEY in Streamlit secrets to generate drafts." for p in PLATFORMS}
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        evidence = {
            "topic":topic, "tone":tone, "technical_observations":technical_summary,
            "fear_greed":fear_greed or "Unavailable", "headlines":headlines
        }
        result = {}
        for platform, instruction in PLATFORMS.items():
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role":"system","content":"You write responsible cryptocurrency market content. Use only supplied evidence. Never invent prices, returns, dates, catalysts or certainty. Distinguish facts from interpretation. Include a brief not-financial-advice/risk note where appropriate. If evidence is missing, say so."},
                    {"role":"user","content":f"{instruction}\nTone: {tone}\nEvidence (JSON): {evidence}"}
                ],
                max_completion_tokens=500,
            )
            result[platform] = response.choices[0].message.content or "No draft generated."
        return result
    except Exception as exc:
        return {p:f"Generation failed ({type(exc).__name__}). Check Groq key, model and rate limits." for p in PLATFORMS}
