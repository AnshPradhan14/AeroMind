from groq import Groq
import os
import streamlit as st

def get_groq_client() -> Groq:
    api_key = None
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass
    
    if not api_key:
        api_key = os.environ.get("GROQ_API_KEY")
        
    return Groq(api_key=api_key)

def build_maintenance_prompt(engine_id: int, predicted_rul: float,
                              health_score: float, risk_level: str,
                              top_features: list[dict],
                              anomaly_count: int) -> str:
    features_str = "\n".join(
        [f"  - {f['feature']}: impact={f['importance']:.3f}" for f in top_features]
    )
    return f"""
You are an aerospace maintenance expert AI. Analyze the following engine data and provide:
1. Root Cause Analysis (2–3 sentences)
2. Immediate Maintenance Recommendations (3–5 bullet points)
3. Executive Summary (1 paragraph for management)

Engine Data:
- Engine ID: {engine_id}
- Predicted RUL: {predicted_rul:.0f} cycles
- Health Score: {health_score}/100
- Risk Level: {risk_level}
- Anomaly Count (last 10 cycles): {anomaly_count}
- Top Contributing Sensors (SHAP):
{features_str}

Be specific, actionable, and concise. Use aerospace maintenance terminology.
""".strip()

def call_llm(client: Groq, prompt: str, model: str = "llama3-70b-8192") -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=800,
        temperature=0.3
    )
    return response.choices[0].message.content

def stream_llm(client: Groq, messages: list, model: str = "llama3-70b-8192"):
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=800,
        temperature=0.3,
        stream=True
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
