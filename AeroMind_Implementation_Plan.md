# AeroMind — Detailed Project Implementation Plan
> AI-Powered Aircraft Engine Predictive Maintenance & Health Intelligence Platform  
> **Role:** Senior Python Developer + PM  
> **Status:** Active Development  
> **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Dataset

---

## 📋 Table of Contents

1. [Project Setup & Environment](#phase-0-project-setup--environment)
2. [Data Ingestion & Preprocessing](#phase-1-data-ingestion--preprocessing)
3. [Feature Engineering](#phase-2-feature-engineering)
4. [ML Model Development](#phase-3-ml-model-development)
5. [Anomaly Detection](#phase-4-anomaly-detection)
6. [Explainability (SHAP)](#phase-5-explainability-shap)
7. [Engine Health Scoring](#phase-6-engine-health-scoring)
8. [AI Maintenance Advisor (LLM)](#phase-7-ai-maintenance-advisor-llm)
9. [Streamlit App — Page-by-Page](#phase-8-streamlit-application)
10. [Testing & Validation](#phase-9-testing--validation)
11. [Deployment](#phase-10-deployment)
12. [Documentation & Portfolio](#phase-11-documentation--portfolio)
13. [Task Checklist (Master)](#master-task-checklist)

---

## PHASE 0 — Project Setup & Environment

> **Goal:** Establish a clean, reproducible project scaffold before writing any ML code.

### TASK-001 — Create GitHub Repository
- Create a new public GitHub repository named `aeromind`
- Initialize with a `README.md` (use the tagline from PRD §13)
- Add `.gitignore` for Python (include `*.pkl`, `__pycache__`, `.env`, `data/raw/`)
- Create `main` and `dev` branches; protect `main`

### TASK-002 — Create Folder Structure
Create the following directory layout exactly as specified in PRD §10:

```
aeromind/
├── app.py
├── pages/
│   ├── dashboard.py
│   ├── engine_analysis.py
│   ├── sensor_analytics.py
│   ├── explainability.py
│   └── maintenance_advisor.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── xgboost.pkl
│   └── scaler.pkl
├── notebooks/
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── prediction.py
│   ├── anomaly.py
│   └── shap_utils.py
├── assets/
├── .env.example
├── requirements.txt
└── README.md
```

### TASK-003 — Create `requirements.txt`

Pin all dependencies with specific versions:

```
streamlit==1.35.0
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.0
xgboost==2.0.3
lightgbm==4.3.0
shap==0.45.0
plotly==5.22.0
matplotlib==3.9.0
groq==0.9.0
python-dotenv==1.0.1
openpyxl==3.1.2
```

### TASK-004 — Set Up Virtual Environment

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### TASK-005 — Configure `.env` File

```env
GROQ_API_KEY=your_groq_api_key_here
```
- Create `.env.example` with placeholder values
- Add `.env` to `.gitignore`
- Load in app using `python-dotenv`

### TASK-006 — Download NASA C-MAPSS Dataset
- Download from: https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data
- Extract files: `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`
- Place in `data/raw/`
- Understand the 26-column structure:
  - Column 1: `engine_id`
  - Column 2: `cycle`
  - Columns 3–5: `op_setting_1`, `op_setting_2`, `op_setting_3`
  - Columns 6–26: `sensor_1` through `sensor_21`

---

## PHASE 1 — Data Ingestion & Preprocessing

> **Goal:** Build a robust data pipeline that handles both the NASA dataset and user uploads.

### TASK-101 — Assign Column Names to Raw NASA Data

In `utils/preprocessing.py`:

```python
COLUMN_NAMES = [
    'engine_id', 'cycle',
    'op_setting_1', 'op_setting_2', 'op_setting_3',
    *[f'sensor_{i}' for i in range(1, 22)]
]

def load_cmapss(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep='\s+', header=None, names=COLUMN_NAMES)
    return df
```

### TASK-102 — Compute RUL Labels for Training Data

```python
def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    max_cycles = df.groupby('engine_id')['cycle'].max().reset_index()
    max_cycles.columns = ['engine_id', 'max_cycle']
    df = df.merge(max_cycles, on='engine_id')
    df['RUL'] = df['max_cycle'] - df['cycle']
    df.drop(columns=['max_cycle'], inplace=True)
    return df
```

### TASK-103 — Clip RUL to Realistic Maximum (Piecewise Linear)

```python
RUL_MAX = 125  # Standard C-MAPSS practice

def clip_rul(df: pd.DataFrame, max_rul: int = RUL_MAX) -> pd.DataFrame:
    df['RUL'] = df['RUL'].clip(upper=max_rul)
    return df
```

### TASK-104 — Drop Low-Variance / Constant Sensors

Sensors 1, 5, 10, 16, 18, 19 are known to carry no useful signal in FD001:

```python
LOW_VARIANCE_SENSORS = ['sensor_1', 'sensor_5', 'sensor_10',
                         'sensor_16', 'sensor_18', 'sensor_19']

def drop_low_variance(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=LOW_VARIANCE_SENSORS, errors='ignore')
```

### TASK-105 — Handle Missing Values

```python
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    # Forward-fill within each engine, then backfill
    df = df.groupby('engine_id').apply(lambda g: g.ffill().bfill())
    df = df.reset_index(drop=True)
    return df
```

### TASK-106 — Build `validate_upload()` for User-Uploaded Files

```python
REQUIRED_COLS_MIN = ['engine_id', 'cycle']

def validate_upload(df: pd.DataFrame) -> tuple[bool, str]:
    missing = [c for c in REQUIRED_COLS_MIN if c not in df.columns]
    if missing:
        return False, f"Missing required columns: {missing}"
    if df.isnull().mean().max() > 0.5:
        return False, "Too many missing values (>50% in a column)"
    return True, "Valid"
```

### TASK-107 — Build Data Upload UI Component (Feature 1)

In `utils/preprocessing.py` add `load_user_file()`:

```python
def load_user_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith('.xlsx'):
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Use CSV or XLSX.")
```

- Add `st.file_uploader()` in `app.py` sidebar
- Store uploaded dataframe in `st.session_state['df']`
- Show success/error feedback using `st.success()` / `st.error()`

---

## PHASE 2 — Feature Engineering

> **Goal:** Transform raw sensor readings into informative model features.

### TASK-201 — Rolling Window Statistics

```python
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
```

### TASK-202 — Sensor Drift Features (Rate of Change)

```python
def add_drift_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    for sensor in sensors:
        df[f'{sensor}_drift'] = df.groupby('engine_id')[sensor].diff().fillna(0)
    return df
```

### TASK-203 — Engine Age & Cycle Count

```python
def add_age_features(df: pd.DataFrame) -> pd.DataFrame:
    df['engine_age'] = df.groupby('engine_id')['cycle'].transform('max')
    df['cycle_norm'] = df['cycle'] / df['engine_age']  # Normalized position
    return df
```

### TASK-204 — Operating Condition Encoding

```python
def encode_op_conditions(df: pd.DataFrame) -> pd.DataFrame:
    df['op_cluster'] = (
        df[['op_setting_1', 'op_setting_2', 'op_setting_3']]
        .apply(lambda r: f"{round(r[0],0)}_{round(r[1],0)}_{round(r[2],0)}", axis=1)
    )
    df['op_cluster_code'] = pd.Categorical(df['op_cluster']).codes
    return df
```

### TASK-205 — Min-Max Scaling

```python
from sklearn.preprocessing import MinMaxScaler

def scale_features(X_train, X_test):
    scaler = MinMaxScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    return X_train_sc, X_test_sc, scaler
```

### TASK-206 — Build Full `run_pipeline()` Function

Tie all steps together in `utils/preprocessing.py`:

```python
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
    df.to_csv('data/processed/train_processed.csv', index=False)
    return df
```

### TASK-207 — Build Feature List

Define `FEATURE_COLS` constant used by all models:

```python
FEATURE_COLS = [
    *active_sensors,
    *[f'{s}_roll_mean' for s in active_sensors],
    *[f'{s}_roll_std' for s in active_sensors],
    *[f'{s}_drift' for s in active_sensors],
    'cycle', 'cycle_norm', 'engine_age', 'op_cluster_code',
    'op_setting_1', 'op_setting_2', 'op_setting_3'
]
TARGET_COL = 'RUL'
```

---

## PHASE 3 — ML Model Development

> **Goal:** Train, evaluate, and persist RUL prediction models.

### TASK-301 — Train/Test Split

```python
from sklearn.model_selection import GroupShuffleSplit

def train_test_split_by_engine(df):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df['engine_id']))
    return df.iloc[train_idx], df.iloc[test_idx]
```

⚠️ **Never split by row index** — engine data is sequential, groups must not leak.

### TASK-302 — Train XGBoost Model (Primary)

```python
import xgboost as xgb

def train_xgboost(X_train, y_train):
    model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train,
              eval_set=[(X_train, y_train)],
              verbose=False)
    return model
```

### TASK-303 — Train LightGBM Model (Alternative)

```python
import lightgbm as lgb

def train_lightgbm(X_train, y_train):
    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model
```

### TASK-304 — Evaluate Models

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_pred = np.clip(y_pred, 0, None)  # RUL cannot be negative
    return {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE':  mean_absolute_error(y_test, y_pred),
        'R2':   r2_score(y_test, y_pred)
    }
```

**Target metrics (from PRD §12):**
- RMSE < 15
- MAE < 10
- R² > 0.90

### TASK-305 — Persist Models

```python
import pickle, os

def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)

def load_model(path: str):
    with open(path, 'rb') as f:
        return pickle.load(f)
```

Save to:
- `models/xgboost.pkl`
- `models/lightgbm.pkl`
- `models/scaler.pkl`

### TASK-306 — Build `predict_rul()` Inference Function

In `utils/prediction.py`:

```python
def predict_rul(df: pd.DataFrame, model, scaler, feature_cols: list) -> pd.DataFrame:
    X = df[feature_cols]
    X_scaled = scaler.transform(X)
    df = df.copy()
    df['predicted_rul'] = model.predict(X_scaled).clip(0)
    return df
```

### TASK-307 — (Optional) LSTM Model

> Implement only after XGBoost and LightGBM are stable.

- Reshape data into sequences of length 30 per engine
- Use `tensorflow.keras` Sequential API with 2 LSTM layers
- Save as `models/lstm.h5`
- Wrap prediction in `predict_rul_lstm()` in `utils/prediction.py`

### TASK-308 — Notebook: `notebooks/01_model_training.ipynb`

Create a Jupyter notebook that:
- Loads processed data
- Trains all models
- Displays evaluation metrics in a DataFrame
- Saves all models and the scaler

---

## PHASE 4 — Anomaly Detection

> **Goal:** Detect abnormal sensor readings that may indicate impending failure.

### TASK-401 — Z-Score Anomaly Detection

In `utils/anomaly.py`:

```python
from scipy import stats

def detect_anomalies_zscore(df: pd.DataFrame, sensors: list[str],
                             threshold: float = 3.0) -> pd.DataFrame:
    df = df.copy()
    for sensor in sensors:
        z = np.abs(stats.zscore(df[sensor].fillna(df[sensor].mean())))
        df[f'{sensor}_anomaly'] = (z > threshold).astype(int)
    df['anomaly_count'] = df[[f'{s}_anomaly' for s in sensors]].sum(axis=1)
    return df
```

### TASK-402 — Isolation Forest Anomaly Detection

```python
from sklearn.ensemble import IsolationForest

def detect_anomalies_iforest(df: pd.DataFrame, sensors: list[str],
                              contamination: float = 0.05) -> pd.DataFrame:
    df = df.copy()
    X = df[sensors].fillna(0)
    clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    df['if_anomaly'] = (clf.fit_predict(X) == -1).astype(int)
    df['if_score'] = clf.decision_function(X)  # Confidence proxy
    return df
```

### TASK-403 — Combine Anomaly Signals

```python
def combine_anomaly_signals(df: pd.DataFrame) -> pd.DataFrame:
    df['anomaly_flag'] = ((df['anomaly_count'] > 0) | (df['if_anomaly'] == 1)).astype(int)
    return df
```

### TASK-404 — Per-Engine Anomaly Summary

```python
def engine_anomaly_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby('engine_id').agg(
        total_anomalies=('anomaly_flag', 'sum'),
        anomaly_rate=('anomaly_flag', 'mean'),
        latest_if_score=('if_score', 'last')
    ).reset_index()
```

---

## PHASE 5 — Explainability (SHAP)

> **Goal:** Make model predictions transparent and interpretable for engineers.

### TASK-501 — Compute SHAP Values

In `utils/shap_utils.py`:

```python
import shap

def compute_shap_values(model, X_sample: pd.DataFrame):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)
    return explainer, shap_values
```

### TASK-502 — SHAP Summary Plot (Global)

```python
def plot_shap_summary(shap_values, X_sample, max_display=15):
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    return fig
```

### TASK-503 — SHAP Waterfall Plot (Per Engine)

```python
def plot_shap_waterfall(shap_values, engine_idx: int = 0):
    fig, ax = plt.subplots()
    shap.plots.waterfall(shap_values[engine_idx], show=False)
    return fig
```

### TASK-504 — SHAP Force Plot

```python
def get_shap_force_html(explainer, shap_values, X_sample, engine_idx: int = 0) -> str:
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values.values[engine_idx],
        X_sample.iloc[engine_idx],
        matplotlib=False
    )
    return shap.getjs() + force_plot.html()
```

### TASK-505 — Extract Top Features for LLM

```python
def get_top_features(shap_values, feature_names: list, n: int = 5) -> list[dict]:
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:n]
    return [{'feature': feature_names[i], 'importance': mean_abs[i]} for i in top_idx]
```

---

## PHASE 6 — Engine Health Scoring

> **Goal:** Convert ML outputs into a human-readable 0–100 health score.

### TASK-601 — Health Score Formula

```python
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
```

### TASK-602 — Risk Level Classification

```python
def get_risk_level(health_score: float) -> str:
    if health_score >= 70:
        return 'Healthy'
    elif health_score >= 40:
        return 'Warning'
    else:
        return 'Critical'

def get_risk_color(risk_level: str) -> str:
    return {'Healthy': '#2ecc71', 'Warning': '#f39c12', 'Critical': '#e74c3c'}[risk_level]
```

### TASK-603 — Per-Engine Health Summary DataFrame

```python
def build_fleet_summary(df: pd.DataFrame) -> pd.DataFrame:
    latest = df.groupby('engine_id').last().reset_index()
    latest['health_score'] = latest.apply(
        lambda r: compute_health_score(r['predicted_rul'], r['anomaly_count'],
                                        r.get('sensor_std', 0)),
        axis=1
    )
    latest['risk_level'] = latest['health_score'].apply(get_risk_level)
    return latest[['engine_id', 'predicted_rul', 'health_score', 'risk_level', 'cycle']]
```

---

## PHASE 7 — AI Maintenance Advisor (LLM)

> **Goal:** Convert ML outputs into natural-language maintenance recommendations via Groq.

### TASK-701 — Initialize Groq Client

```python
from groq import Groq
import os

def get_groq_client() -> Groq:
    return Groq(api_key=os.environ.get("GROQ_API_KEY"))
```

### TASK-702 — Build Structured Prompt

```python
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
```

### TASK-703 — Call Groq API

```python
def call_llm(client: Groq, prompt: str, model: str = "llama3-70b-8192") -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=800,
        temperature=0.3
    )
    return response.choices[0].message.content
```

### TASK-704 — Streaming Response for Chat UI

```python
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
```

### TASK-705 — Chat History State Management

In `pages/maintenance_advisor.py`:

```python
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []

# Each message: {"role": "user"/"assistant", "content": "..."}
```

---

## PHASE 8 — Streamlit Application

> **Goal:** Build each page of the multi-page Streamlit app.

### TASK-801 — `app.py` — Entry Point & Sidebar

- Set page config: title, icon, layout `"wide"`
- Sidebar: file uploader, model selector dropdown, engine ID selector
- Load NASA default data if no file uploaded
- Store shared state in `st.session_state`: `df`, `fleet_summary`, `model`, `scaler`
- Display app logo and name in sidebar header

```python
st.set_page_config(
    page_title="AeroMind",
    page_icon="✈️",
    layout="wide"
)
```

### TASK-802 — `pages/dashboard.py` — Executive Dashboard (Page 1)

**Widgets and layout:**

```
Row 1: KPI Cards (4 columns)
  ├── Total Engines
  ├── Average Health Score
  ├── High-Risk Engines (Critical count)
  └── Average Predicted RUL

Row 2: Charts (2 columns)
  ├── Pie Chart: Risk Distribution (Healthy / Warning / Critical)
  └── Bar Chart: Health Score Distribution (histogram)

Row 3: Full-width table
  └── Fleet Summary Table (sortable, color-coded by risk)
```

Implementation notes:
- Use `st.metric()` for KPI cards with delta arrows
- Use `plotly.express` for all charts
- Color-code risk levels consistently with TASK-602 colors
- Add `st.dataframe()` with `use_container_width=True`

### TASK-803 — `pages/engine_analysis.py` — Engine Explorer (Page 2)

**Widgets:**
- Engine ID dropdown (from `fleet_summary`)
- Operating condition filter (multi-select)

**Displays:**
- `st.metric()` for Health Score, Predicted RUL, Risk Status
- Line chart: Predicted RUL over cycles for selected engine
- Color-coded risk badge (using `st.markdown()` with HTML)
- Last 10 cycle sensor readings table

### TASK-804 — `pages/sensor_analytics.py` — Sensor Analytics (Page 3)

**Charts:**
- Multi-sensor trend line chart (sensor selection checkboxes)
- Correlation heatmap using `plotly.imshow`
- Degradation curves: overlay multiple engines on single chart
- Anomaly flags overlaid as scatter dots on trend chart

**Filter widgets:**
- Sensor multi-select
- Engine ID selector
- Cycle range slider

### TASK-805 — `pages/explainability.py` — Explainability Center (Page 4)

**Layout:**
- Tab 1: SHAP Summary Plot (global, all engines sample)
- Tab 2: SHAP Waterfall Plot (single engine, cycle selector)
- Tab 3: SHAP Force Plot (rendered as HTML using `st.components.v1.html()`)
- Feature importance bar chart (top 10, using Plotly)

**Implementation notes:**
- Compute SHAP on a sample of max 500 rows for performance
- Cache SHAP values using `@st.cache_data`
- Show spinner during computation

### TASK-806 — `pages/maintenance_advisor.py` — AI Advisor (Page 5)

**Layout:**
- Left panel (1/3): Engine selector + auto-generate report button
- Right panel (2/3): Chat interface

**Chat Interface:**
- Display `st.session_state['chat_history']` as message bubbles
- User input via `st.chat_input()`
- Stream AI response using `st.write_stream()`

**Auto-report flow:**
1. Select engine → pull `fleet_summary` row
2. Compute SHAP top features for that engine
3. Build prompt → call Groq → display formatted report
4. Add "Copy to Clipboard" button (using `st.code()`)

---

## PHASE 9 — Testing & Validation

> **Goal:** Ensure correctness, performance, and robustness before deployment.

### TASK-901 — Unit Tests for Preprocessing

Create `tests/test_preprocessing.py`:

```python
def test_compute_rul_max_is_zero():
    """Last cycle of each engine must have RUL = 0"""
    ...

def test_clip_rul_no_value_above_125():
    ...

def test_validate_upload_missing_engine_id():
    ...
```

### TASK-902 — Unit Tests for Health Scoring

```python
def test_health_score_perfect_engine():
    score = compute_health_score(125, 0, 0.0)
    assert score == 100.0

def test_risk_level_critical_below_40():
    assert get_risk_level(39) == 'Critical'
```

### TASK-903 — Model Performance Validation

- Assert RMSE < 15, MAE < 10, R² > 0.90 on held-out test set
- Log results to `notebooks/02_evaluation.ipynb`
- Compare XGBoost vs LightGBM in a results table

### TASK-904 — Manual UI Testing Checklist

- [ ] Upload valid CSV → see fleet dashboard update
- [ ] Upload invalid file → see error message
- [ ] Select engine with Critical risk → verify red badge
- [ ] Generate AI report → verify Groq response loads
- [ ] SHAP waterfall renders for engine index 0
- [ ] App loads with no uploaded file (uses NASA default)
- [ ] All 5 pages navigate without errors

### TASK-905 — Edge Case Handling

- Engine with only 1 cycle of data → rolling features default to 0
- All sensors normal → health score ≥ 70
- Groq API key missing → show `st.error("GROQ_API_KEY not set")`
- Empty uploaded file → validation catches and shows error

---

## PHASE 10 — Deployment

> **Goal:** Deploy to Streamlit Community Cloud.

### TASK-1001 — Prepare for Deployment

- Ensure `requirements.txt` is complete and tested
- Move `GROQ_API_KEY` to Streamlit Cloud secrets (not `.env`)
- Verify `data/` has the NASA default dataset committed (or auto-downloaded)
- Add `runtime.txt` with Python version: `python-3.11`

### TASK-1002 — Configure Streamlit Secrets

In Streamlit Cloud dashboard → Settings → Secrets:

```toml
GROQ_API_KEY = "your_actual_key_here"
```

Access in code:
```python
groq_key = st.secrets["GROQ_API_KEY"]
```

### TASK-1003 — Deploy to Streamlit Community Cloud

1. Push all code to `main` branch on GitHub
2. Go to https://share.streamlit.io
3. Connect GitHub → Select repo `aeromind` → `app.py`
4. Set Python version to 3.11
5. Add secrets
6. Deploy and verify all 5 pages load

### TASK-1004 — Performance Optimization

- Use `@st.cache_data` on all data loading functions
- Use `@st.cache_resource` for model loading
- Limit SHAP sample to 500 rows
- Limit chart data to 10,000 rows max (use `.sample()` if larger)

---

## PHASE 11 — Documentation & Portfolio

> **Goal:** Document the project for GitHub, resume, and interviews.

### TASK-1101 — Write `README.md`

Structure:
```
# AeroMind ✈️
[Badge: Streamlit App] [Badge: Python 3.11] [Badge: NASA C-MAPSS]

## Overview
## Features
## Tech Stack
## Setup & Installation
## Project Structure
## Screenshots
## Model Performance
## Author
```

### TASK-1102 — Add Screenshots to README

Capture screenshots of:
- Executive Dashboard (Page 1)
- Engine Explorer with Critical engine
- SHAP Waterfall Plot
- AI Maintenance Advisor chat

Add to `assets/screenshots/` and embed in README.

### TASK-1103 — `notebooks/03_eda.ipynb` — EDA Notebook

- Sensor correlation heatmap
- RUL distribution histogram
- Engine lifecycle plots
- Anomaly frequency analysis

### TASK-1104 — GitHub Topics & Description

Set in repository settings:
- Topics: `predictive-maintenance`, `machine-learning`, `streamlit`, `aerospace`, `xgboost`, `shap`, `llm`, `nasa-cmapss`
- Description: Use tagline from PRD §13

---

## Master Task Checklist

### Phase 0 — Setup
- [ ] TASK-001 Create GitHub repository
- [ ] TASK-002 Create folder structure
- [ ] TASK-003 Create `requirements.txt`
- [ ] TASK-004 Set up virtual environment
- [ ] TASK-005 Configure `.env` file
- [ ] TASK-006 Download NASA C-MAPSS dataset

### Phase 1 — Data Ingestion
- [x] TASK-101 Assign column names to raw data
- [x] TASK-102 Compute RUL labels
- [x] TASK-103 Clip RUL (piecewise linear)
- [x] TASK-104 Drop low-variance sensors
- [x] TASK-105 Handle missing values
- [x] TASK-106 Build `validate_upload()`
- [x] TASK-107 Build data upload UI component

### Phase 2 — Feature Engineering
- [x] TASK-201 Rolling window statistics
- [x] TASK-202 Sensor drift features
- [x] TASK-203 Engine age & cycle count
- [x] TASK-204 Operating condition encoding
- [x] TASK-205 Min-Max scaling
- [x] TASK-206 Build `run_pipeline()`
- [x] TASK-207 Define `FEATURE_COLS` constant

### Phase 3 — ML Models
- [ ] TASK-301 Train/test split by engine group
- [ ] TASK-302 Train XGBoost model
- [ ] TASK-303 Train LightGBM model
- [ ] TASK-304 Evaluate models (RMSE, MAE, R²)
- [ ] TASK-305 Persist models to `models/`
- [ ] TASK-306 Build `predict_rul()` inference function
- [ ] TASK-307 (Optional) LSTM model
- [ ] TASK-308 Notebook: model training

### Phase 4 — Anomaly Detection
- [ ] TASK-401 Z-Score anomaly detection
- [ ] TASK-402 Isolation Forest anomaly detection
- [ ] TASK-403 Combine anomaly signals
- [ ] TASK-404 Per-engine anomaly summary

### Phase 5 — SHAP Explainability
- [ ] TASK-501 Compute SHAP values
- [ ] TASK-502 SHAP summary plot
- [ ] TASK-503 SHAP waterfall plot
- [ ] TASK-504 SHAP force plot (HTML)
- [ ] TASK-505 Extract top features for LLM

### Phase 6 — Health Scoring
- [ ] TASK-601 Health score formula
- [ ] TASK-602 Risk level classification
- [ ] TASK-603 Fleet summary DataFrame

### Phase 7 — LLM Integration
- [ ] TASK-701 Initialize Groq client
- [ ] TASK-702 Build structured prompt
- [ ] TASK-703 Call Groq API (single response)
- [ ] TASK-704 Streaming response for chat UI
- [ ] TASK-705 Chat history state management

### Phase 8 — Streamlit App
- [ ] TASK-801 `app.py` entry point & sidebar
- [ ] TASK-802 Page 1: Executive Dashboard
- [ ] TASK-803 Page 2: Engine Explorer
- [ ] TASK-804 Page 3: Sensor Analytics
- [ ] TASK-805 Page 4: Explainability Center
- [ ] TASK-806 Page 5: AI Maintenance Advisor

### Phase 9 — Testing
- [ ] TASK-901 Unit tests: preprocessing
- [ ] TASK-902 Unit tests: health scoring
- [ ] TASK-903 Model performance validation
- [ ] TASK-904 Manual UI testing checklist
- [ ] TASK-905 Edge case handling

### Phase 10 — Deployment
- [ ] TASK-1001 Prepare for deployment
- [ ] TASK-1002 Configure Streamlit secrets
- [ ] TASK-1003 Deploy to Streamlit Community Cloud
- [ ] TASK-1004 Performance optimization

### Phase 11 — Documentation
- [ ] TASK-1101 Write `README.md`
- [ ] TASK-1102 Add screenshots to README
- [ ] TASK-1103 EDA notebook
- [ ] TASK-1104 GitHub topics & description

---

## Key Decisions & Rules (Do Not Forget)

| # | Rule | Reason |
|---|------|--------|
| 1 | Always split train/test **by engine group**, never by row | Prevents data leakage across engine lifecycles |
| 2 | Clip predicted RUL to `max(0, value)` | Negative RUL is physically meaningless |
| 3 | Cap RUL labels at 125 during training | Piecewise linear degradation assumption |
| 4 | Drop sensors 1, 5, 10, 16, 18, 19 for FD001 | Near-zero variance; add noise not signal |
| 5 | Use `@st.cache_data` / `@st.cache_resource` | Prevent re-running pipeline on every UI interaction |
| 6 | SHAP on sample ≤ 500 rows | TreeExplainer is O(n); 500 is fast enough |
| 7 | LLM temperature = 0.3 | Deterministic enough for engineering advice |
| 8 | Store models as `.pkl`, not joblib | Simpler, consistent across the codebase |
| 9 | Health score formula: RUL (70%) + Stability (20%) − Anomaly penalty (10%) | Interpretable weighting for engineers |
| 10 | Keep `FEATURE_COLS` as a single constant | All models and SHAP must use the same columns |

---

*Generated for AeroMind v1.0 — NASA C-MAPSS Predictive Maintenance Platform*
