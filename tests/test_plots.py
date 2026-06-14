import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch
from imbreg.stratification import phi_control
from imbreg.plots import plot_target_distribution, plot_scatter_2d, plot_scatter_3d, plot_prediction_error

@pytest.fixture
def dummy_plot_data():
    np.random.seed(42)
    n = 50
    df = pd.DataFrame({
        "f1": np.random.normal(0, 1, n),
        "f2": np.random.normal(0, 1, n),
        "y": np.random.normal(10, 2, n)
    })
    return df

@patch("matplotlib.pyplot.show")
def test_plot_target_distribution(mock_show, dummy_plot_data):
    df = dummy_plot_data
    pc = phi_control(df["y"], method="extremes")
    
    # Run the function
    fig = plot_target_distribution(df, "y", pc, thr_rel=0.8, plot_phi=True)
    
    # Assert figure was created and show was called
    assert fig is not None
    # We do not assert mock_show.called because the function returns the figure and expects the user to call show,
    # or sometimes it shows internally depending on the user's setup. 
    # Actually `plot_target_distribution` just returns the figure.
    
@patch("matplotlib.pyplot.show")
def test_plot_scatter_2d(mock_show, dummy_plot_data):
    df = dummy_plot_data
    pc = phi_control(df["y"], method="extremes")
    
    fig = plot_scatter_2d(df, "y", "f1", pc, thr_rel=0.8)
    assert fig is not None

# We can mock plotly's show
@patch("plotly.graph_objs.Figure.show")
def test_plot_scatter_3d(mock_show, dummy_plot_data):
    df = dummy_plot_data
    pc = phi_control(df["y"], method="extremes")
    
    fig = plot_scatter_3d(df, "y", "f1", "f2", pc, thr_rel=0.8)
    assert fig is not None

@patch("matplotlib.pyplot.show")
def test_plot_prediction_error(mock_show):
    # Dummy data for pred error
    np.random.seed(42)
    y_true = np.random.normal(10, 2, 50)
    y_pred = y_true + np.random.normal(0, 1, 50)
    pc = phi_control(y_true, method="extremes")
    
    fig = plot_prediction_error(y_true, y_pred, pc, thr_rel=0.8)
    assert fig is not None
