# AeroMind ✈️
> AI-Powered Aircraft Engine Predictive Maintenance & Health Intelligence Platform

AeroMind is an AI-powered predictive maintenance platform for aircraft engines that combines machine learning, explainable AI, anomaly detection, and generative AI to predict Remaining Useful Life (RUL), monitor engine health, and generate intelligent maintenance recommendations using the NASA C-MAPSS dataset.

## Features
- **Fleet Dashboard**: High-level KPIs and risk distribution mapping.
- **Engine Explorer**: In-depth health status and RUL predictions for individual engines.
- **Sensor Analytics**: Interactive visualization of multi-sensor trends and degradation patterns.
- **Explainability Center**: Global and local model predictions explained transparently via SHAP.
- **AI Maintenance Advisor**: LLM-powered assistant translating model outputs into actionable maintenance procedures.

## Setup & Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd aeromind
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables (like your Groq API key for the AI Advisor):
   - **Local Development**: Copy `.env.example` to `.env` and add your keys.
     ```bash
     cp .env.example .env
     ```
   - Alternatively, you can use Streamlit's native secrets management by creating `.streamlit/secrets.toml`.

5. Run the application:
   ```bash
   streamlit run Home.py
   ```

## ☁️ Deployment (Streamlit Cloud)
AeroMind is fully optimized for **Streamlit Cloud**:
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create a **New App**.
3. Select your repository and set the Main file path to `Home.py`.
4. Under **Advanced Settings**, paste your `GROQ_API_KEY` into the Secrets configuration.
5. Click **Deploy**.
