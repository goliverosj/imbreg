import numpy as np
import pytest
from imbreg.metrics import utility_f1_score, sera_score
from imbreg.stratification import phi_control, phi

@pytest.fixture
def dummy_predictions():
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([11.0, 19.0, 35.0, 40.0, 45.0])
    return y_true, y_pred

def test_utility_f1_score(dummy_predictions):
    y_true, y_pred = dummy_predictions
    
    # Needs a phi_ctrl
    pc = phi_control(y_true, method="extremes")
    
    res = utility_f1_score(y_true, y_pred, pc, thr_rel=0.5)
    
    assert "f1_score" in res
    assert "precision" in res
    assert "recall" in res
    assert res["f1_score"] >= 0.0 and res["f1_score"] <= 1.0

def test_utility_f1_score_2d_handling(dummy_predictions):
    # Test if metric handles the dimensionalities correctly
    y_true, y_pred = dummy_predictions
    y_pred_2d = y_pred.reshape(-1, 1) # (5, 1)
    
    pc = phi_control(y_true, method="extremes")
    
    # In strict environments, metric should flatten it internally or not crash
    res = utility_f1_score(y_true, y_pred_2d, pc, thr_rel=0.5)
    assert "f1_score" in res
    
def test_sera_score(dummy_predictions):
    y_true, y_pred = dummy_predictions
    
    pc = phi_control(y_true, method="extremes")
    phi_y_true = phi(y_true, pc)
    
    # Test with standard tloss
    sera = sera_score(y_true, y_pred, phi_y_true)
    assert sera >= 0.0
    
    # Test with custom tloss
    sera_custom = sera_score(y_true, y_pred, phi_y_true, tloss=0.01)
    assert sera_custom >= 0.0

def test_utility_precision_recall(dummy_predictions):
    y_true, y_pred = dummy_predictions
    pc = phi_control(y_true, method="extremes")
    
    from imbreg.metrics import utility_f1_score
    
    res = utility_f1_score(y_true, y_pred, pc, thr_rel=0.5)
    
    assert isinstance(res["precision"], float)
    assert isinstance(res["recall"], float)
