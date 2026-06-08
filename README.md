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

4. Configure environment variables by copy-renaming `.env.example` to `.env` and setting your keys:
   ```bash
   cp .env.example .env
   ```

5. Run the application:
   ```bash
   streamlit run app.py
   ```
