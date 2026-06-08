import pytest
import pandas as pd
import numpy as np

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        'engine_id': [1, 1, 1, 2, 2],
        'cycle': [1, 2, 3, 1, 2]
    })

@pytest.fixture
def valid_upload_df():
    return pd.DataFrame({
        'engine_id': [1, 1],
        'cycle': [1, 2],
        'sensor_1': [10, 20]
    })

@pytest.fixture
def missing_col_df():
    return pd.DataFrame({
        'cycle': [1, 2, 3],
        'sensor_1': [10, 20, 30]
    })

@pytest.fixture
def missing_val_df():
    return pd.DataFrame({
        'engine_id': [1, 1, 1, 1],
        'cycle': [1, 2, 3, 4],
        'sensor_1': [10, np.nan, np.nan, np.nan]
    })
