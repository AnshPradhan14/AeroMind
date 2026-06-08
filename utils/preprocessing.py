import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

COLUMN_NAMES = [
    'engine_id', 'cycle',
    'op_setting_1', 'op_setting_2', 'op_setting_3',
    *[f'sensor_{i}' for i in range(1, 22)]
]

def load_cmapss(filepath: str) -> pd.DataFrame:
    # Use raw string for regex separator to avoid escape sequence warnings
    df = pd.read_csv(filepath, sep=r'\s+', header=None, names=COLUMN_NAMES)
    return df

def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    max_cycles = df.groupby('engine_id')['cycle'].max().reset_index()
    max_cycles.columns = ['engine_id', 'max_cycle']
    df = df.merge(max_cycles, on='engine_id')
    df['RUL'] = df['max_cycle'] - df['cycle']
    df.drop(columns=['max_cycle'], inplace=True)
    return df

RUL_MAX = 125  # Standard C-MAPSS practice

def clip_rul(df: pd.DataFrame, max_rul: int = RUL_MAX) -> pd.DataFrame:
    df['RUL'] = df['RUL'].clip(upper=max_rul)
    return df

LOW_VARIANCE_SENSORS = ['sensor_1', 'sensor_5', 'sensor_10',
                         'sensor_16', 'sensor_18', 'sensor_19']

def drop_low_variance(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=LOW_VARIANCE_SENSORS, errors='ignore')

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    # Forward-fill within each engine, then backfill
    res = df.groupby('engine_id').apply(lambda g: g.ffill().bfill(), include_groups=False)
    res = res.reset_index(level=0) # Brings engine_id back from MultiIndex
    res = res.reset_index(drop=True)
    return res

REQUIRED_COLS_MIN = ['engine_id', 'cycle']

def validate_upload(df: pd.DataFrame) -> tuple[bool, str]:
    missing = [c for c in REQUIRED_COLS_MIN if c not in df.columns]
    if missing:
        return False, f"Missing required columns: {missing}"
    if df.isnull().mean().max() > 0.5:
        return False, "Too many missing values (>50% in a column)"
    return True, "Valid"

def load_user_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith('.xlsx'):
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Use CSV or XLSX.")

WINDOW_SIZE = 10

def add_rolling_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    for sensor in sensors:
        df[f'{sensor}_roll_mean'] = (
            df.groupby('engine_id')[sensor]
              .transform(lambda x: x.rolling(WINDOW_SIZE, min_periods=1).mean())
        )
        df[f'{sensor}_roll_std'] = (
            df.groupby('engine_id')[sensor]
              .transform(lambda x: x.rolling(WINDOW_SIZE, min_periods=1).std().fillna(0))
        )
    return df

def add_drift_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    for sensor in sensors:
        df[f'{sensor}_drift'] = df.groupby('engine_id')[sensor].diff().fillna(0)
    return df

def add_age_features(df: pd.DataFrame) -> pd.DataFrame:
    df['engine_age'] = df.groupby('engine_id')['cycle'].transform('max')
    df['cycle_norm'] = df['cycle'] / df['engine_age']  # Normalized position
    return df

def encode_op_conditions(df: pd.DataFrame) -> pd.DataFrame:
    df['op_cluster'] = (
        df[['op_setting_1', 'op_setting_2', 'op_setting_3']]
        .apply(lambda r: f"{round(r.iloc[0],0)}_{round(r.iloc[1],0)}_{round(r.iloc[2],0)}", axis=1)
    )
    df['op_cluster_code'] = pd.Categorical(df['op_cluster']).codes
    return df

def scale_features(X_train, X_test):
    scaler = MinMaxScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    return X_train_sc, X_test_sc, scaler

def run_pipeline(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = compute_rul(raw_df)
    df = clip_rul(df)
    df = drop_low_variance(df)
    df = handle_missing(df)
    active_sensors = [c for c in df.columns if c.startswith('sensor_')]
    df = add_rolling_features(df, active_sensors)
    df = add_drift_features(df, active_sensors)
    df = add_age_features(df)
    df = encode_op_conditions(df)
    import os
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/train_processed.csv', index=False)
    return df

active_sensors_list = [f'sensor_{i}' for i in range(1, 22) if f'sensor_{i}' not in LOW_VARIANCE_SENSORS]

FEATURE_COLS = [
    *active_sensors_list,
    *[f'{s}_roll_mean' for s in active_sensors_list],
    *[f'{s}_roll_std' for s in active_sensors_list],
    *[f'{s}_drift' for s in active_sensors_list],
    'cycle', 'cycle_norm', 'engine_age', 'op_cluster_code',
    'op_setting_1', 'op_setting_2', 'op_setting_3'
]
TARGET_COL = 'RUL'
