import pandas as pd
import sys
import os

from utils.preprocessing import load_cmapss, run_pipeline

print("Loading raw data...")
df = load_cmapss('data/raw/train_FD001.txt')
print("Running pipeline...")
df = run_pipeline(df)
print("Pipeline complete. Processed data saved to data/processed/train_processed.csv")
