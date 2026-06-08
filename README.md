# AeroMind ✈️
> AI-Powered Aircraft Engine Predictive Maintenance & Health Intelligence Platform

AeroMind is a comprehensive, AI-driven predictive maintenance platform for aircraft engines. Built on the NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset, it combines advanced machine learning, explainable AI, anomaly detection, and generative AI to predict Remaining Useful Life (RUL), monitor engine health, and generate actionable maintenance recommendations.

---

## ⚙️ How It Works Under the Hood

AeroMind is not just a dashboard; it's a full-stack ML pipeline that processes raw sensor data through multiple layers of intelligence.

### 1. Data Processing & Feature Engineering
Raw engine telemetry data is ingested and processed in real-time. 
- **MinMax Scaling**: All 21 engine sensors and operational settings are normalized using a pre-fitted scaler to ensure model consistency.
- **Sensor Selection**: We filter out constant/flatline sensors and focus on high-variance sensors that directly correlate with engine degradation (e.g., Temperature at LPT, Pressure at HPC).
- **RUL Calculation**: During training, we compute the Remaining Useful Life by reversing the cycle count and clipping it at an upper bound (e.g., 125 cycles) to prevent the model from overestimating the life of brand-new engines.

### 2. Machine Learning Pipeline (RUL Prediction)
AeroMind uses gradient boosting algorithms to accurately predict how many flight cycles an engine has left before failure.
- **Primary Model**: A highly tuned **LightGBM** (or XGBoost) regressor predicts the exact RUL value based on the multi-variate sensor signature.
- **Uncertainty Bounds**: We utilize **Quantile Regression** (LightGBM trained specifically on the 10th and 90th percentiles) to provide a confidence interval (e.g., "RUL is 45 cycles, with a 90% confidence it falls between 38 and 52 cycles").

### 3. Unsupervised Anomaly Detection
To catch sudden, catastrophic failures that long-term RUL degradation models might miss, we run parallel anomaly detection on the live sensor streams:
- **Z-Score Outlier Detection**: Flags sensors that deviate significantly from their historical rolling averages.
- **Isolation Forest**: An unsupervised machine learning model that isolates multidimensional anomalies across the entire sensor array simultaneously.
- These signals are mathematically combined to create a robust, noise-resistant anomaly trigger.

### 4. Health Scoring Engine
A proprietary heuristic algorithm combines RUL predictions, anomaly counts, and sensor standard deviations into a single **Health Score (0-100)**. Engines are then automatically classified into Risk Levels:
- 🟢 **Healthy** (Score > 70)
- 🟡 **Warning** (Score 40-70)
- 🔴 **Critical** (Score < 40)

### 5. Explainable AI (SHAP)
AeroMind leverages **SHapley Additive exPlanations (SHAP)** to crack open the "black box" of the ML model.
- It calculates exactly *which* sensors are contributing to a specific engine's degradation score.
- Generates Waterfall and Force plots so maintenance engineers can visually verify the AI's logic rather than trusting it blindly.

### 6. AI Maintenance Advisor (RAG + LLM)
When an engine goes into Critical status, AeroMind uses a Large Language Model (via **Groq** and Llama-3) to generate a customized maintenance plan.
- **Retrieval-Augmented Generation (RAG)**: The system searches a locally vectorized `maintenance_manual.txt` to find official standard operating procedures relevant to the specific sensors that SHAP identified as failing.
- **Structured Output**: The LLM synthesizes the ML predictions, SHAP explainability, and the official manual into a step-by-step diagnostic and repair checklist.

---

## 🚀 Application Features
- **Fleet Dashboard**: High-level KPIs, 3D Risk distribution mapping, and automated PDF fleet reporting.
- **Engine Explorer**: In-depth health status, RUL degradation curves, and quantile confidence bands for individual engines.
- **Sensor Analytics**: Interactive Plotly visualizations of multi-sensor trends with anomaly overlays.
- **Explainability Center**: Global feature importance and local SHAP force plots for transparent AI.
- **AI Maintenance Advisor**: Interactive chat interface and automated batch reporting for complex maintenance workflows.

---

## 🛠️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd aeromind
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables** (for the Groq LLM AI Advisor):
   - **Local Development**: Copy `.env.example` to `.env` and add your keys.
     ```bash
     cp .env.example .env
     ```
   - **Alternative**: Use Streamlit's native secrets management by creating `.streamlit/secrets.toml`.

5. **Run the application:**
   ```bash
   streamlit run Home.py
   ```

---

## ☁️ Deployment (Streamlit Cloud)
AeroMind is fully optimized for **Streamlit Cloud**:
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create a **New App**.
3. Select your repository and set the Main file path to `Home.py`.
4. Under **Advanced Settings**, paste your `GROQ_API_KEY` into the Secrets configuration.
5. Click **Deploy**.
