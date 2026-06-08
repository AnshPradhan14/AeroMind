import pandas as pd
import sys
import os

from utils.preprocessing import FEATURE_COLS, TARGET_COL, scale_features
from utils.models import train_test_split_by_engine, train_xgboost, train_lightgbm, evaluate_model, save_model

print("Loading processed data...")
df = pd.read_csv('data/processed/train_processed.csv')

print("Splitting data...")
train_df, test_df = train_test_split_by_engine(df)

X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

print("Scaling features...")
X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

print("Training XGBoost...")
xgb_model = train_xgboost(X_train_sc, y_train)

print("Training LightGBM...")
lgb_model = train_lightgbm(X_train_sc, y_train)

print("Saving models...")
save_model(xgb_model, 'models/xgboost.pkl')
save_model(lgb_model, 'models/lightgbm.pkl')
save_model(scaler, 'models/scaler.pkl')
print("Models saved successfully.")
