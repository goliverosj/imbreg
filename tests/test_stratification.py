import os
import tempfile
import numpy as np
import pandas as pd
import pytest
from imbreg.stratification import phi_control, phi, make_folds, random_cv_folds, cv_partitions, _fivenum, _make_numeric_for_smogn

@pytest.fixture
def dummy_y():
    np.random.seed(42)
    # create dummy continuous target variable
    return np.random.normal(loc=10, scale=3, size=100)

def test_fivenum_empty():
    assert np.isnan(_fivenum([])).all()

def test_phi_control_extremes(dummy_y):
    pc = phi_control(dummy_y, method="extremes")
    assert isinstance(pc, dict)
    assert "method" in pc and pc["method"] == "extremes"
    assert "npts" in pc
    assert "control_pts" in pc

def test_phi_control_range():
    # Valid control points
    pts = [[10, 0, 0], [20, 1, 0.5]]
    pc = phi_control([1, 2, 3], method="range", control_pts=pts)
    assert pc["method"] == "range"
    assert pc["npts"] == 2
    
    # Flat array
    pts_flat = [10, 0, 0, 20, 1, 0.5]
    pc2 = phi_control([1, 2], method="range", control_pts=pts_flat)
    assert pc2["npts"] == 2
    
    # Missing points
    with pytest.raises(ValueError):
        phi_control([1], method="range", control_pts=None)
        
    # Invalid length flat array
    with pytest.raises(ValueError):
        phi_control([1], method="range", control_pts=[1, 2])

def test_phi_evaluation(dummy_y):
    pc = phi_control(dummy_y, method="extremes")
    relevance = phi(dummy_y, pc)
    
    assert relevance.ndim == 1
    assert len(relevance) == len(dummy_y)
    assert np.all(relevance >= 0.0) and np.all(relevance <= 1.0)
    
def test_phi_edge_cases():
    # Test for exactly 1 control point
    pts = [[10, 0.5, 0]]
    pc = phi_control([1], method="range", control_pts=pts)
    relevance = phi([5, 10, 15], pc)
    assert np.all(relevance == 0.5)

def test_make_folds_stratified():
    np.random.seed(42)
    df = pd.DataFrame({
        "f1": np.random.rand(100),
        "f2": np.random.rand(100),
        "y": np.random.normal(10, 3, 100)
    })
    
    k = 5
    folds = make_folds(df, folds=k, seed=42)
    
    assert isinstance(folds, list)
    assert len(folds) == k
    
    total_test_len = 0
    for test_idx in folds:
        assert isinstance(test_idx, np.ndarray)
        total_test_len += len(test_idx)
        
    assert total_test_len == len(df)
    
    # Edge case: less than 3 unique values
    df_small = pd.DataFrame({"y": [1, 1, 2, 2]})
    with pytest.raises(ValueError):
        make_folds(df_small, folds=2, strat=True)

def test_random_cv_folds():
    y = np.arange(10)
    folds = random_cv_folds(y, kfold=3, seed=42)
    assert len(folds) == 3
    # Check make_folds dispatcher
    df = pd.DataFrame({"y": y})
    folds2 = make_folds(df, folds=3, strat=False, seed=42)
    assert len(folds2) == 3

def test_make_numeric_for_smogn():
    df = pd.DataFrame({
        "cat": pd.Series(["A", "B", "A"], dtype="object"), 
        "y": [1, 2, 3]
    })
    df_num = _make_numeric_for_smogn(df)
    assert pd.api.types.is_integer_dtype(df_num["cat"])
    assert df_num["cat"].iloc[0] == 1
    assert df_num["cat"].iloc[1] == 2

def test_cv_partitions():
    with tempfile.TemporaryDirectory() as tmpdir:
        ds_name = "test_data.csv"
        # We write dataset to tmpdir and use relative path
        rel_tmp = os.path.relpath(tmpdir, os.getcwd())
        
        df = pd.DataFrame({
            "num1": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            "cat1": ["A", "B", "A", "B", "C", "A", "A", "B", "A", "B", "C", "A"],
            "y":    [10, 12, 10, 15, 20, 25, 10, 12, 10, 15, 20, 25]
        })
        df.to_csv(os.path.join(tmpdir, ds_name), index=False)
        
        cv_partitions(
            ds_name=ds_name,
            ds_location=rel_tmp,
            times=1,
            folds=2,
            strat=True,
            smogn=True,
            impute=True,
            out_dir=rel_tmp,
            out_format="csv"
        )
        
        base = "test_data"
        out_root = os.path.join(tmpdir, base)
        
        # Check files exist
        assert os.path.exists(os.path.join(out_root, f"{base}-1-1tra.csv"))
        assert os.path.exists(os.path.join(out_root, f"{base}-imp-1-1tra.csv"))
