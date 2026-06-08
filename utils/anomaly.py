import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest

def detect_anomalies_zscore(df: pd.DataFrame, sensors: list[str],
                             threshold: float = 3.0) -> pd.DataFrame:
    df = df.copy()
    for sensor in sensors:
        z = np.abs(stats.zscore(df[sensor].fillna(df[sensor].mean())))
        df[f'{sensor}_anomaly'] = (z > threshold).astype(int)
    df['anomaly_count'] = df[[f'{s}_anomaly' for s in sensors]].sum(axis=1)
    return df

def detect_anomalies_iforest(df: pd.DataFrame, sensors: list[str],
                              contamination: float = 0.05) -> pd.DataFrame:
    df = df.copy()
    X = df[sensors].fillna(0)
    clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    df['if_anomaly'] = (clf.fit_predict(X) == -1).astype(int)
    df['if_score'] = clf.decision_function(X)  # Confidence proxy
    return df

def combine_anomaly_signals(df: pd.DataFrame) -> pd.DataFrame:
    df['anomaly_flag'] = ((df['anomaly_count'] > 0) | (df['if_anomaly'] == 1)).astype(int)
    return df

def engine_anomaly_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby('engine_id').agg(
        total_anomalies=('anomaly_flag', 'sum'),
        anomaly_rate=('anomaly_flag', 'mean'),
        latest_if_score=('if_score', 'last')
    ).reset_index()
