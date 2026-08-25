import numpy as np
import pytest
from imbreg.models import train_random_forest, train_extra_trees, train_xgboost, predict_model

@pytest.fixture
def dummy_data():
    np.random.seed(42)
    X = np.random.rand(100, 5)
    y = np.random.rand(100)
    return X, y

def test_train_rf(dummy_data):
    X, y = dummy_data
    model = train_random_forest(X, y, n_estimators=10)
    assert model is not None
    
    preds = predict_model(model, X)
    assert preds.ndim == 1
    assert preds.shape == (100,)

def test_train_et(dummy_data):
    X, y = dummy_data
    model = train_extra_trees(X, y, n_estimators=10)
    assert model is not None
    
    preds = predict_model(model, X)
    assert preds.ndim == 1
    assert preds.shape == (100,)

def test_train_xgb(dummy_data):
    X, y = dummy_data
    try:
        import xgboost  # noqa: F401
    except ImportError:
        pytest.skip("xgboost not installed")
        
    model = train_xgboost(X, y, n_estimators=10)
    assert model is not None
    
    preds = predict_model(model, X)
    assert preds.ndim == 1
    assert preds.shape == (100,)

def test_imbreg_top_level_exports():
    import imbreg
    assert hasattr(imbreg, "train_random_forest")
    assert hasattr(imbreg, "train_extra_trees")
    assert hasattr(imbreg, "train_xgboost")
    assert hasattr(imbreg, "predict_model")
    assert "train_random_forest" in imbreg.__all__
    assert imbreg.__version__ == "0.1.3"
