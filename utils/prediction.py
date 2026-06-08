import pandas as pd

def predict_rul(df: pd.DataFrame, model, scaler, feature_cols: list, model_lower=None, model_upper=None) -> pd.DataFrame:
    X = df[feature_cols]
    X_scaled = scaler.transform(X)
    df = df.copy()
    df['predicted_rul'] = model.predict(X_scaled).clip(0)
    
    if model_lower is not None:
        df['predicted_rul_lower'] = model_lower.predict(X_scaled).clip(0)
    if model_upper is not None:
        df['predicted_rul_upper'] = model_upper.predict(X_scaled).clip(0)
        
    return df
