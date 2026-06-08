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

from utils.rag import get_manual_context

def build_maintenance_prompt(engine_id: int, predicted_rul: float,
                              health_score: float, risk_level: str,
                              top_features: list[dict],
                              anomaly_count: int) -> str:
    features_str = "\n".join(
        [f"  - {f['feature']}: impact={f['importance']:.3f}" for f in top_features]
    )
    
    # RAG search query based on top sensors
    query = " ".join([f['feature'] for f in top_features])
    manual_context = get_manual_context(query)
    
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

MAINTENANCE MANUAL CONTEXT:
{manual_context}

Be specific, actionable, and concise. Use aerospace maintenance terminology.
""".strip()

def build_fleet_batch_prompt(critical_engines_data: list[dict]) -> str:
    engines_str = ""
    for ed in critical_engines_data:
        engines_str += f"\n- Engine {ed['engine_id']}: RUL={ed['predicted_rul']:.0f}, Health={ed['health_score']}, Top Sensor: {ed['top_sensor']}"
    
    return f"""
You are an aerospace maintenance expert AI. Analyze the following batch of CRITICAL engines and provide a fleet-wide triage plan:

Critical Engines:{engines_str}

Provide:
1. Fleet Risk Summary
2. Prioritized Maintenance Schedule (which engine to fix first and why)
3. Common Failure Modes across these engines
""".strip()

def build_structured_prompt(engine_id: int, predicted_rul: float,
                              health_score: float, risk_level: str,
                              top_features: list[dict],
                              anomaly_count: int) -> str:
    base_prompt = build_maintenance_prompt(engine_id, predicted_rul, health_score, risk_level, top_features, anomaly_count)
    return base_prompt + """

IMPORTANT: You must respond ONLY with a raw JSON object and nothing else. Do not use markdown blocks.
The JSON must strictly follow this schema:
{
  "root_cause_analysis": "string",
  "executive_summary": "string",
  "action_items": [
    {
      "action": "string",
      "priority": "High|Medium|Low",
      "urgency_days": int
    }
  ]
}"""

import json
def parse_llm_json(text: str) -> dict:
    try:
        # Strip markdown formatting if the LLM adds it anyway
        if text.startswith("```json"):
            text = text[7:]
        if text.endswith("```"):
            text = text[:-3]
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return {"error": "Failed to parse JSON", "raw_text": text}

def call_llm(client: Groq, prompt: str, model: str = "llama-3.3-70b-versatile") -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=800,
        temperature=0.3
    )
    return response.choices[0].message.content

def stream_llm(client: Groq, messages: list, model: str = "llama-3.3-70b-versatile"):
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

def save_chat_history(history: list, filepath: str = "chat_history.json"):
    with open(filepath, "w") as f:
        json.dump(history, f)

def load_chat_history(filepath: str = "chat_history.json") -> list:
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                return json.load(f)
        except:
            return []
    return []
