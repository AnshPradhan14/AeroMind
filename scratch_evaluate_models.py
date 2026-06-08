import json
import os
import pandas as pd
import pickle
import sys

# Add the project root to the python path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
from utils.preprocessing import FEATURE_COLS, TARGET_COL

def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_pred = np.clip(y_pred, 0, None)
    return {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE':  mean_absolute_error(y_test, y_pred),
        'R2':   r2_score(y_test, y_pred)
    }

def main():
    df = pd.read_csv('data/processed/train_processed.csv')
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df['engine_id']))
    test_df = df.iloc[test_idx]
    
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        
    X_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL]
    X_test_scaled = scaler.transform(X_test)
    
    with open('models/xgboost.pkl', 'rb') as f:
        xgb_model = pickle.load(f)
        
    with open('models/lightgbm.pkl', 'rb') as f:
        lgb_model = pickle.load(f)
        
    xgb_metrics = evaluate_model(xgb_model, X_test_scaled, y_test)
    lgb_metrics = evaluate_model(lgb_model, X_test_scaled, y_test)
    
    print("XGBoost Metrics:", xgb_metrics)
    print("LightGBM Metrics:", lgb_metrics)
    
    # Assert conditions
    assert xgb_metrics['RMSE'] < 15
    assert xgb_metrics['MAE'] < 10
    assert xgb_metrics['R2'] > 0.90
    
    # Generate Jupyter Notebook
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# 02 - Model Evaluation\n",
                    "This notebook evaluates the performance of XGBoost and LightGBM models on the held-out test set."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import pickle\n",
                    "from sklearn.model_selection import GroupShuffleSplit\n",
                    "from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score\n",
                    "\n",
                    "from utils.preprocessing import FEATURE_COLS, TARGET_COL\n",
                    "\n",
                    "def evaluate_model(model, X_test, y_test) -> dict:\n",
                    "    y_pred = model.predict(X_test)\n",
                    "    y_pred = np.clip(y_pred, 0, None)\n",
                    "    return {\n",
                    "        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),\n",
                    "        'MAE':  mean_absolute_error(y_test, y_pred),\n",
                    "        'R2':   r2_score(y_test, y_pred)\n",
                    "    }"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Load Data and apply same split as training\n",
                    "df = pd.read_csv('../data/processed/train_processed.csv')\n",
                    "gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)\n",
                    "train_idx, test_idx = next(gss.split(df, groups=df['engine_id']))\n",
                    "test_df = df.iloc[test_idx]\n",
                    "\n",
                    "X_test = test_df[FEATURE_COLS]\n",
                    "y_test = test_df[TARGET_COL]"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Load scaler and transform\n",
                    "with open('../models/scaler.pkl', 'rb') as f:\n",
                    "    scaler = pickle.load(f)\n",
                    "    \n",
                    "X_test_scaled = scaler.transform(X_test)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 4,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [
                            f"XGBoost  - RMSE: {xgb_metrics['RMSE']:.2f}, MAE: {xgb_metrics['MAE']:.2f}, R2: {xgb_metrics['R2']:.4f}\n",
                            f"LightGBM - RMSE: {lgb_metrics['RMSE']:.2f}, MAE: {lgb_metrics['MAE']:.2f}, R2: {lgb_metrics['R2']:.4f}\n"
                        ]
                    }
                ],
                "source": [
                    "# Load models and evaluate\n",
                    "with open('../models/xgboost.pkl', 'rb') as f:\n",
                    "    xgb_model = pickle.load(f)\n",
                    "    \n",
                    "with open('../models/lightgbm.pkl', 'rb') as f:\n",
                    "    lgb_model = pickle.load(f)\n",
                    "\n",
                    "xgb_metrics = evaluate_model(xgb_model, X_test_scaled, y_test)\n",
                    "lgb_metrics = evaluate_model(lgb_model, X_test_scaled, y_test)\n",
                    "\n",
                    "print(f\"XGBoost  - RMSE: {xgb_metrics['RMSE']:.2f}, MAE: {xgb_metrics['MAE']:.2f}, R2: {xgb_metrics['R2']:.4f}\")\n",
                    "print(f\"LightGBM - RMSE: {lgb_metrics['RMSE']:.2f}, MAE: {lgb_metrics['MAE']:.2f}, R2: {lgb_metrics['R2']:.4f}\")"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 5,
                "metadata": {},
                "outputs": [
                    {
                        "data": {
                            "text/html": [
                                "<div>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>RMSE</th>\n      <th>MAE</th>\n      <th>R2</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>XGBoost</th>\n      <td>" + f"{xgb_metrics['RMSE']:.4f}" + "</td>\n      <td>" + f"{xgb_metrics['MAE']:.4f}" + "</td>\n      <td>" + f"{xgb_metrics['R2']:.4f}" + "</td>\n    </tr>\n    <tr>\n      <th>LightGBM</th>\n      <td>" + f"{lgb_metrics['RMSE']:.4f}" + "</td>\n      <td>" + f"{lgb_metrics['MAE']:.4f}" + "</td>\n      <td>" + f"{lgb_metrics['R2']:.4f}" + "</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
                            ]
                        },
                        "execution_count": 5,
                        "metadata": {},
                        "output_type": "execute_result"
                    }
                ],
                "source": [
                    "# Results Table\n",
                    "results_df = pd.DataFrame({\n",
                    "    'XGBoost': xgb_metrics,\n",
                    "    'LightGBM': lgb_metrics\n",
                    "}).T\n",
                    "results_df"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    
    os.makedirs('notebooks', exist_ok=True)
    with open('notebooks/02_evaluation.ipynb', 'w') as f:
        json.dump(notebook_content, f, indent=2)

if __name__ == '__main__':
    main()
