import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from .stratification import phi


def _prepare_plot_data(df, target_col, phi_ctrl, thr_rel):
    """
    Helper function to copy dataframe and append relevance and class information.
    """
    df_plot = df.copy()
    y_vals = df_plot[target_col].values.astype(float)
    
    # Calculate relevance and boolean mask
    relevance = phi(y_vals, phi_ctrl)
    is_rare = relevance >= thr_rel
    
    # Add temporary columns for plotting
    df_plot['Relevance'] = relevance
    df_plot['Class'] = np.where(is_rare, 'Minority (Rare)', 'Majority (Normal)')
    
    return df_plot


def plot_target_distribution(df, target_col="y", phi_ctrl=None, thr_rel=0.5, plot_phi=True, title=None):
    """
    Plots the distribution of the target variable, distinguishing between 
    the rare (minority) and normal (majority) cases.
    
    Options:
    - plot_phi: Overlay the relevance function curve on a secondary y-axis.
    """
    if phi_ctrl is None:
        raise ValueError("phi_ctrl must be provided to determine relevance.")
        
    df_plot = _prepare_plot_data(df, target_col, phi_ctrl, thr_rel)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Custom palette
    palette = {'Majority (Normal)': 'green', 'Minority (Rare)': 'red'}
    
    # Plot histogram with KDE
    sns.histplot(
        data=df_plot, 
        x=target_col, 
        hue='Class',
        palette=palette,
        multiple="stack", 
        edgecolor=".3", 
        linewidth=.5,
        ax=ax1,
        bins=30
    )
    
    ax1.set_xlabel(target_col)
    ax1.set_ylabel("Count")
    if title:
        ax1.set_title(title)
    else:
        ax1.set_title(f"Target Distribution: '{target_col}' (Threshold = {thr_rel})")
        
    if plot_phi:
        ax2 = ax1.twinx()
        
        # Sort values to plot the continuous line properly
        df_sorted = df_plot.sort_values(by=target_col)
        
        ax2.plot(
            df_sorted[target_col], 
            df_sorted['Relevance'], 
            color='black', 
            linestyle='--', 
            linewidth=2,
            label=r'Relevance $\phi(y)$'
        )
        
        # Add threshold line
        ax2.axhline(y=thr_rel, color='red', linestyle=':', label=f'Threshold ({thr_rel})')
        
        ax2.set_ylabel('Relevance Value')
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(loc='upper right')
        
    plt.tight_layout()
    return fig


def plot_scatter_2d(df, target_col, feature_col, phi_ctrl, thr_rel=0.5, title=None):
    """
    Plots a 2D scatter plot of a predictor variable vs the target variable,
    colored by rare vs normal status.
    """
    if phi_ctrl is None:
        raise ValueError("phi_ctrl must be provided to determine relevance.")
        
    df_plot = _prepare_plot_data(df, target_col, phi_ctrl, thr_rel)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    palette = {'Majority (Normal)': 'green', 'Minority (Rare)': 'red'}
    
    sns.scatterplot(
        data=df_plot,
        x=feature_col,
        y=target_col,
        hue='Class',
        palette=palette,
        edgecolor='w',
        alpha=0.8,
        ax=ax
    )
    
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f"2D Scatter: {feature_col} vs {target_col}")
        
    plt.tight_layout()
    return fig


def plot_scatter_3d(df, target_col, feature1_col, feature2_col, phi_ctrl, thr_rel=0.5, title=None):
    """
    Plots an interactive 3D scatter plot using Plotly Express.
    """
    if phi_ctrl is None:
        raise ValueError("phi_ctrl must be provided to determine relevance.")
        
    df_plot = _prepare_plot_data(df, target_col, phi_ctrl, thr_rel)
    
    color_discrete_map = {
        'Majority (Normal)': 'green',  # Green
        'Minority (Rare)': 'red'     # Red
    }

    fig = px.scatter_3d(
        df_plot, 
        x=feature1_col, 
        y=target_col, 
        z=feature2_col,
        color='Class',
        color_discrete_map=color_discrete_map,
        opacity=0.8,
        title=title or f"3D Scatter: {feature1_col} vs {target_col} vs {feature2_col}"
    )
    
    fig.update_traces(marker=dict(size=5, line=dict(width=1, color='DarkSlateGrey')))
    fig.update_layout(scene=dict(
        xaxis_title=feature1_col,
        yaxis_title=target_col,
        zaxis_title=feature2_col
    ))
    
    return fig


def plot_prediction_error(y_true, y_pred, phi_ctrl, thr_rel=0.8, title=None):
    """
    Plots the Predicted vs Actual (Ground Truth) values, differentiating 
    between rare and normal cases based on the relevance threshold.
    
    Parameters
    ----------
    y_true : array-like
        Ground truth target values.
    y_pred : array-like
        Predicted target values.
    phi_ctrl : dict
        The relevance control structure from phi_control.
    thr_rel : float, default=0.8
        The threshold above which a case is considered rare.
    title : str, optional
        Custom title for the plot.
        
    Returns
    -------
    matplotlib.figure.Figure
        The resulting figure.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    
    # Calculate relevance and class
    relevance = phi(y_true, phi_ctrl)
    is_rare = relevance >= thr_rel
    
    df_plot = pd.DataFrame({
        'Actual': y_true,
        'Predicted': y_pred,
        'Class': np.where(is_rare, 'Minority (Rare)', 'Majority (Normal)')
    })
    
    fig, ax = plt.subplots(figsize=(8, 8))
    palette = {'Majority (Normal)': 'green', 'Minority (Rare)': 'red'}
    
    sns.scatterplot(
        data=df_plot,
        x='Actual',
        y='Predicted',
        hue='Class',
        palette=palette,
        edgecolor='w',
        alpha=0.7,
        ax=ax
    )
    
    # Add perfect prediction diagonal line
    min_val = min(df_plot['Actual'].min(), df_plot['Predicted'].min())
    max_val = max(df_plot['Actual'].max(), df_plot['Predicted'].max())
    
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Perfect Prediction')
    
    ax.set_xlabel("Actual Values (Ground Truth)")
    ax.set_ylabel("Predicted Values")
    if title:
        ax.set_title(title)
    else:
        ax.set_title("Prediction Error Plot (Actual vs Predicted)")
        
    ax.legend(loc='best')
    plt.tight_layout()
    
    return fig
