import os
import tempfile
import pandas as pd
import numpy as np
import pytest
from imbreg.data_loader import read_dataset, write_dataset, impute_train, impute_test

@pytest.fixture
def mock_csv_file():
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, 'w') as f:
        f.write("col_numeric,col_text,col_numeric2,target\n")
        f.write("1.5, apple, 10, 100\n")
        f.write("2.5, banana, 20, 200\n")
        f.write("?, orange, 30, 300\n")  # Test missing value
        f.write("4.5, ?, 40, 400\n")       # Test missing categorical
    yield path
    os.remove(path)

@pytest.fixture
def mock_dat_file():
    fd, path = tempfile.mkstemp(suffix=".dat")
    with os.fdopen(fd, 'w') as f:
        f.write("@relation test\n")
        f.write("@attribute col1 real\n")
        f.write("@attribute col2 {apple, banana, orange}\n")
        f.write("@attribute target real\n")
        f.write("@data\n")
        f.write("1.5, apple, 100\n")
        f.write("2.5, banana, 200\n")
        f.write("?, orange, 300\n")
    yield path
    os.remove(path)

def test_read_dataset_csv(mock_csv_file):
    df = read_dataset(os.path.basename(mock_csv_file), os.path.dirname(mock_csv_file))
    
    # Check shape
    assert df.shape == (4, 4)
    # Check target column rename
    assert "y" in df.columns
    assert df.columns[-1] == "y"
    
    # Check NaN handling
    assert pd.isna(df.iloc[2, 0])
    
    # Check string to category conversion (The fix we made)
    assert df.iloc[:, 1].dtype.name == "category"
    
def test_read_dataset_dat(mock_dat_file):
    df = read_dataset(os.path.basename(mock_dat_file), os.path.dirname(mock_dat_file))
    
    # Should rename columns to V1, V2, y
    assert df.shape == (3, 3)
    assert list(df.columns) == ["V1", "V2", "y"]
    assert df["V2"].dtype.name == "category"
    assert pd.isna(df.iloc[2, 0])

def test_write_dataset():
    df = pd.DataFrame({
        "col1": [1.1, 2.2, np.nan],
        "col2": ["A", "B", "C"],
        "y": [10, 20, 30]
    })
    
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "out.csv")
        write_dataset(df, out_path, out_format="csv")
        assert os.path.exists(out_path)
        
        # Read back
        df_read = pd.read_csv(out_path, na_values="<null>")
        assert pd.isna(df_read.iloc[2, 0])

def test_imputation():
    # Attempt scikit-learn iterative imputation testing
    try:
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer  # noqa: F401
    except ImportError:
        pytest.skip("scikit-learn not available")

    # Generate dummy numeric dataset
    np.random.seed(42)
    df_train = pd.DataFrame({
        "f1": np.random.rand(10),
        "f2": np.random.rand(10),
        "y": np.random.rand(10)
    })
    # Introduce NaNs
    df_train.loc[2, "f1"] = np.nan
    df_train.loc[5, "f2"] = np.nan
    
    df_test = pd.DataFrame({
        "f1": np.random.rand(5),
        "f2": np.random.rand(5),
        "y": np.random.rand(5)
    })
    df_test.loc[1, "f1"] = np.nan
    
    res = impute_train(df_train)
    assert "kernel" in res
    assert "train_imp" in res
    assert "dec_map" in res
    
    # Train shouldn't have NaNs now
    assert not res["train_imp"].isna().any().any()
    
    # Impute test
    df_test_imp = impute_test(res["train_imp"], df_test, res["dec_map"], res["range_map"], res["kernel"])
    
    assert not df_test_imp.isna().any().any()
    assert df_test_imp.shape == df_test.shape
