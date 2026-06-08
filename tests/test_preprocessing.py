import pytest
import pandas as pd
import numpy as np
from utils.preprocessing import compute_rul, clip_rul, validate_upload, RUL_MAX

def test_compute_rul_max_is_zero(sample_df):
    """Last cycle of each engine must have RUL = 0"""
    res = compute_rul(sample_df)
    last_cycle_1 = res[(res['engine_id'] == 1) & (res['cycle'] == 3)].iloc[0]
    last_cycle_2 = res[(res['engine_id'] == 2) & (res['cycle'] == 2)].iloc[0]
    assert last_cycle_1['RUL'] == 0
    assert last_cycle_2['RUL'] == 0

def test_clip_rul_no_value_above_max():
    """RUL should be clipped to RUL_MAX"""
    df = pd.DataFrame({
        'RUL': [100, 125, 150, 200, 50, 0]
    })
    res = clip_rul(df)
    assert res['RUL'].max() <= RUL_MAX
    assert res.iloc[2]['RUL'] == RUL_MAX

def test_validate_upload_missing_engine_id(missing_col_df):
    """Upload validation must fail if required columns are missing"""
    is_valid, msg = validate_upload(missing_col_df)
    assert not is_valid
    assert "Missing required columns" in msg

def test_validate_upload_too_many_missing_values(missing_val_df):
    """Upload validation must fail if a column has >50% missing values"""
    is_valid, msg = validate_upload(missing_val_df)
    assert not is_valid
    assert "Too many missing values" in msg

def test_validate_upload_valid_data(valid_upload_df):
    """Upload validation must pass for valid data"""
    is_valid, msg = validate_upload(valid_upload_df)
    assert is_valid
    assert msg == "Valid"
