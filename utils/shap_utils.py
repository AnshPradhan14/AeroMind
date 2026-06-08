import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def compute_shap_values(model, X_sample: pd.DataFrame):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)
    return explainer, shap_values

def plot_shap_summary(shap_values, X_sample, max_display=15):
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    return fig

def plot_shap_waterfall(shap_values, engine_idx: int = 0):
    fig, ax = plt.subplots()
    shap.plots.waterfall(shap_values[engine_idx], show=False)
    return fig

def get_shap_force_html(explainer, shap_values, X_sample, engine_idx: int = 0) -> str:
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values.values[engine_idx],
        X_sample.iloc[engine_idx],
        matplotlib=False
    )
    return shap.getjs() + force_plot.html()

def get_top_features(shap_values, feature_names: list, n: int = 5) -> list[dict]:
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:n]
    return [{'feature': feature_names[i], 'importance': mean_abs[i]} for i in top_idx]
