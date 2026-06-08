import pytest
from utils.health import compute_health_score, get_risk_level

def test_health_score_perfect_engine():
    """An engine with max RUL and zero anomalies/instability should score 100"""
    score = compute_health_score(125, 0, 0.0)
    assert score == 100.0

def test_health_score_zero_rul():
    """An engine with 0 RUL should have a score <= 30"""
    score = compute_health_score(0, 0, 0.0)
    assert score == 20.0 # 0 (rul) + 20 (stability) - 0 (anomaly)

def test_health_score_anomalies_penalty():
    """Anomalies should reduce the score by 2 points each up to max 10"""
    score_0 = compute_health_score(125, 0, 0.0)
    score_3 = compute_health_score(125, 3, 0.0)
    score_6 = compute_health_score(125, 6, 0.0)
    assert score_0 == 100.0
    assert score_3 == 94.0 # 100 - 6
    assert score_6 == 90.0 # 100 - 10 (max penalty is 10)

def test_risk_level_healthy():
    """Score >= 70 is Healthy"""
    assert get_risk_level(70) == 'Healthy'
    assert get_risk_level(100) == 'Healthy'

def test_risk_level_warning():
    """Score between 40 and 69.9 is Warning"""
    assert get_risk_level(40) == 'Warning'
    assert get_risk_level(69) == 'Warning'

def test_risk_level_critical_below_40():
    """Score below 40 is Critical"""
    assert get_risk_level(39) == 'Critical'
    assert get_risk_level(0) == 'Critical'
