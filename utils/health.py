import pandas as pd

def compute_health_score(predicted_rul: float, anomaly_count: int,
                          sensor_stability: float,
                          max_rul: int = 125) -> float:
    """
    - rul_score: 0-70 (proportional to remaining life)
    - stability_score: 0-20 (inverse of sensor variance)
    - anomaly_penalty: 0-10 (deducted per anomaly)
    """
    rul_score = min(predicted_rul / max_rul, 1.0) * 70
    stability_score = max(0, (1 - sensor_stability)) * 20
    anomaly_penalty = min(anomaly_count * 2, 10)
    score = rul_score + stability_score - anomaly_penalty
    return round(max(0, min(score, 100)), 1)

def get_risk_level(health_score: float) -> str:
    if health_score >= 70:
        return 'Healthy'
    elif health_score >= 40:
        return 'Warning'
    else:
        return 'Critical'

def get_risk_color(risk_level: str) -> str:
    return {'Healthy': '#2ecc71', 'Warning': '#f39c12', 'Critical': '#e74c3c'}[risk_level]

def build_fleet_summary(df: pd.DataFrame) -> pd.DataFrame:
    latest = df.groupby('engine_id').last().reset_index()
    latest['health_score'] = latest.apply(
        lambda r: compute_health_score(
            r.get('predicted_rul', 0), 
            r.get('anomaly_count', 0),
            r.get('sensor_std', 0)
        ),
        axis=1
    )
    latest['risk_level'] = latest['health_score'].apply(get_risk_level)
    return latest[['engine_id', 'predicted_rul', 'health_score', 'risk_level', 'cycle']]
