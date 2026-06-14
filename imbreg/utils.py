"""
utils.py - Internal helper functions.
Not part of the public API.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


# ── Random seed ───────────────────────────────────────────────────────────────

def safe_random_seed(seed=None):
    """Return a numpy Generator."""
    return np.random.default_rng(seed)


# ── DataFrame validation ──────────────────────────────────────────────────────

def validate_dataframe(df, target_col):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        raise TypeError(f"Target column '{target_col}' must be numeric.")


def check_missing_values(df, target_col="y"):
    """Raise if target has NaN; warn if predictors do."""
    if df[target_col].isna().any():
        raise ValueError("Missing values detected in the target variable (y).")
    predictors = df.drop(columns=[target_col])
    if predictors.isna().any().any():
        print("  Missing values detected in predictor variables.")


# ── Category alignment ────────────────────────────────────────────────────────

def align_categories(ref_df, new_df):
    """Align categorical columns in new_df to match categories in ref_df."""
    out = new_df.copy()
    for col in ref_df.columns:
        if col in out.columns and isinstance(ref_df[col].dtype, pd.CategoricalDtype):
            out[col] = pd.Categorical(out[col], categories=ref_df[col].cat.categories)
    return out


# ── Decimal helpers ───────────────────────────────────────────────────────────

def count_decimals(series, max_cap=6):
    """Count maximum decimal places in a numeric Series."""
    vals = series.dropna()
    if len(vals) == 0:
        return 0
    max_dec = 0
    for v in vals:
        s = f"{v:.{max_cap}f}".rstrip("0")
        if "." in s:
            max_dec = max(max_dec, len(s.split(".")[1]))
    return max_dec


def decimal_map_from_reference(df, max_decimals_cap=6):
    """Build per-column decimal count dict from a reference DataFrame."""
    dec_map = {}
    for col in df.columns:
        if (
            pd.api.types.is_numeric_dtype(df[col])
            and not isinstance(df[col].dtype, pd.CategoricalDtype)
        ):
            dec_map[col] = min(
                count_decimals(df[col], max_cap=max_decimals_cap), max_decimals_cap
            )
        else:
            dec_map[col] = None
    return dec_map


def apply_decimal_map(df, dec_map):
    """Round numeric columns according to dec_map."""
    out = df.copy()
    for col, d in dec_map.items():
        if col in out.columns and d is not None:
            if (
                pd.api.types.is_numeric_dtype(out[col])
                and not isinstance(out[col].dtype, pd.CategoricalDtype)
            ):
                out[col] = out[col].round(d)
    return out


# ── Range helpers ─────────────────────────────────────────────────────────────

def range_map_from_reference(df):
    """Build per-column (min, max) dict from a reference DataFrame."""
    rng_map = {}
    for col in df.columns:
        if (
            pd.api.types.is_numeric_dtype(df[col])
            and not isinstance(df[col].dtype, pd.CategoricalDtype)
        ):
            lo = df[col].min()
            hi = df[col].max()
            if np.isfinite(lo) and np.isfinite(hi):
                rng_map[col] = (float(lo), float(hi))
            else:
                rng_map[col] = None
        else:
            rng_map[col] = None
    return rng_map


def apply_range_cap(df, range_map):
    """Clip numeric columns to the ranges in range_map."""
    out = df.copy()
    for col, bounds in range_map.items():
        if col in out.columns and bounds is not None:
            if (
                pd.api.types.is_numeric_dtype(out[col])
                and not isinstance(out[col].dtype, pd.CategoricalDtype)
            ):
                lo, hi = bounds
                out[col] = out[col].clip(lower=lo, upper=hi)
    return out


# ── Distance / neighbour functions ────────────────────────────────────────────

def _resolve_metric(metric):
    mapping = {
        "Euclidean": "euclidean",
        "euclidean": "euclidean",
        "p-norm":    "minkowski",
        "minkowski": "minkowski",
        "Manhattan": "cityblock",
        "manhattan": "cityblock",
    }
    return mapping.get(metric, "euclidean")


def compute_distances(X_features, metric="Euclidean", p=2):
    """Full pairwise n×n distance matrix (target column must already be excluded).

    Diagonal is 0 (self-distance).
    """
    m = _resolve_metric(metric)
    if m == "minkowski":
        return cdist(X_features, X_features, metric=m, p=p)
    return cdist(X_features, X_features, metric=m)


def compute_neighbours(X_features, k, metric="Euclidean", p=2):
    """0-based row indices of k nearest neighbours for every row (self excluded).

    Returns array of shape (n_samples, k).
    """
    n = len(X_features)
    k_actual = min(k, n - 1)
    m = _resolve_metric(metric)
    kwargs = {"metric_params": {"p": p}} if m == "minkowski" else {}
    nn = NearestNeighbors(n_neighbors=k_actual + 1, metric=m, **kwargs)
    nn.fit(X_features)
    indices = nn.kneighbors(X_features, return_distance=False)
    return indices[:, 1 : k_actual + 1]
