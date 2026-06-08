import pandas as pd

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
    df = df.groupby('engine_id').apply(lambda g: g.ffill().bfill(), include_groups=False)
    df = df.reset_index(drop=True)
    return df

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
