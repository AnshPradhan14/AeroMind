import pandas as pd

def predict_rul(df: pd.DataFrame, model, scaler, feature_cols: list) -> pd.DataFrame:
    X = df[feature_cols]
    X_scaled = scaler.transform(X)
    df = df.copy()
    df['predicted_rul'] = model.predict(X_scaled).clip(0)
    return df
