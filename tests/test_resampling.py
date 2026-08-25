import numpy as np
import pandas as pd
import pytest
from imbreg.stratification import phi_control
from imbreg.resampling import smogn_regress, safe_smogn_regress

@pytest.fixture
def dummy_imbalanced_data():
    np.random.seed(42)
    # Create a small dataset with a rare extreme value group
    n = 100
    f1 = np.random.normal(0, 1, n)
    f2 = np.random.normal(0, 1, n)
    # Majority of y around 10
    y = np.random.normal(10, 1, n)
    # Inject 5 extreme rare cases
    y[-5:] = np.random.normal(30, 2, 5)
    
    df = pd.DataFrame({"f1": f1, "f2": f2, "y": y})
    return df

def test_safe_smogn_regress(dummy_imbalanced_data):
    df = dummy_imbalanced_data
    
    pc = phi_control(df["y"], method="extremes")
    
    # Run safe_smogn_regress
    df_res = safe_smogn_regress(df, "y", pc, thr_rel=0.8)
    
    assert isinstance(df_res, pd.DataFrame)
    assert len(df_res) > 0 
    assert "y" in df_res.columns
    
def test_smogn_regress_core(dummy_imbalanced_data):
    df = dummy_imbalanced_data
    
    # Lower thr_rel so the rare cases are caught properly
    # Check if the core engine runs without crashing
    df_res = smogn_regress(
        df=df, 
        target_col="y", 
        method="extremes", 
        thr_rel=0.8, 
        k=2 # Low k because our rare cluster is only 5 points
    )
    
    assert isinstance(df_res, pd.DataFrame)
    assert "y" in df_res.columns
    # Due to SMOTE/SMOGN upsampling, resulting df is usually larger
    assert len(df_res) > 0

def test_smogn_regress_manual_control_pts_and_c_perc(dummy_imbalanced_data):
    df = dummy_imbalanced_data
    
    # 2D control points
    pts = np.array([
        [float(df["y"].min()), 0.0, 0.0],
        [15.0, 0.0, 0.0],
        [float(df["y"].max()), 1.0, 0.0]
    ])
    
    # Run with manual control_pts and tuple c_perc
    df_res = smogn_regress(
        df=df,
        target_col="y",
        method="range",
        control_pts=pts,
        thr_rel=0.8,
        k=2,
        c_perc="balance",
        seed=42
    )
    assert isinstance(df_res, pd.DataFrame)
    assert len(df_res) > 0
