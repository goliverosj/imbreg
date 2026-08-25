"""
stratification.py - Phi relevance function and CV partitioning.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicHermiteSpline

from .utils import check_missing_values


# ── Phi relevance ─────────────────────────────────────────────────────────────

def _fivenum(x):
    """Calculates Tukey's hinges to establish distribution boundaries exactly."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0:
        return np.array([np.nan]*5)
    
    # Exact fivenum indices (scaled to 0-based)
    d = np.array([
        1.0, 
        0.5 * np.floor((n + 3) / 2.0), 
        0.5 * (n + 1), 
        n + 1.0 - 0.5 * np.floor((n + 3) / 2.0), 
        float(n)
    ]) - 1.0  
    
    d_f = np.floor(d).astype(int)
    d_c = np.ceil(d).astype(int)
    
    return 0.5 * (x[d_f] + x[d_c])

def phi_control(y, method="extremes", extr_type="both", coef=1.5, control_pts=None):
    """Build the phi relevance control structure.

    Parameters
    ----------
    y           : array-like of target values (used only when method='extremes')
    method      : 'extremes' (auto, boxplot-based) | 'range' (manual control_pts)
    extr_type   : 'both' | 'high' | 'low'  (only for method='extremes')
    coef        : IQR multiplier for fence computation (default 1.5)
    control_pts : array of shape (n, 3) or flat vector with columns
                  [y_value, phi_value, derivative].  Required for method='range'.

    Returns
    -------
    dict with keys:
        method, extr_type, npts, control_pts  (np.ndarray shape (npts, 3))
    """
    if method == "range":
        if control_pts is None:
            raise ValueError("control_pts must be provided for method='range'.")
        ctrl = np.asarray(control_pts, dtype=float)
        if ctrl.ndim == 1:
            if ctrl.size % 3 != 0:
                raise ValueError("Flat control_pts must have length divisible by 3.")
            ctrl = ctrl.reshape(-1, 3)
        return {
            "method": method,
            "extr_type": extr_type,
            "npts": len(ctrl),
            "control_pts": ctrl,
        }

    # method == "extremes" ─────────────────────────────────────────────────────
    y = np.asarray(y, dtype=float)
    stats = _fivenum(y)
    q1 = stats[1]
    med = stats[2]
    q3 = stats[3]
    iqr_val = q3 - q1

    lo_fence = q1 - coef * iqr_val
    hi_fence = q3 + coef * iqr_val

    # Whiskers: actual data points at the fence boundary
    inside_lo = y[y >= lo_fence]
    lower_whisker = float(inside_lo.min()) if len(inside_lo) > 0 else float(y.min())

    inside_hi = y[y <= hi_fence]
    upper_whisker = float(inside_hi.max()) if len(inside_hi) > 0 else float(y.max())

    min_y = float(y.min())
    max_y = float(y.max())
    outliers_lo = y[y < lower_whisker]
    outliers_hi = y[y > upper_whisker]

    pts = []

    # 1. Left side (min or lower whisker)
    if extr_type in ["both", "low"] and len(outliers_lo) > 0:
        pts.append((lower_whisker, 1.0, 0.0))
    else:
        pts.append((min_y, 0.0, 0.0))

    # 2. Median
    if med != min_y:
        pts.append((med, 0.0, 0.0))

    # 3. Right side (max or upper whisker)
    if extr_type in ["both", "high"] and len(outliers_hi) > 0:
        pts.append((upper_whisker, 1.0, 0.0))
    else:
        if med != max_y:
            pts.append((max_y, 0.0, 0.0))

    # Remove duplicate x-values (keep first occurrence), sort by y_value
    seen: dict = {}
    for p in pts:
        if p[0] not in seen:
            seen[p[0]] = p
    ctrl = np.array(sorted(seen.values(), key=lambda r: r[0]))

    return {
        "method":     method,
        "extr_type":  extr_type,
        "npts":       len(ctrl),
        "control_pts": ctrl,
    }


def _get_hermite_spline_points(phi_ctrl):
    """Retrieve x, y, and adjusted monotonic slopes (m_pts) using Fritsch-Carlson."""
    ctrl = np.asarray(phi_ctrl["control_pts"])
    x_pts = ctrl[:, 0]
    y_pts = ctrl[:, 1]
    m_pts = ctrl[:, 2].copy()
    n = len(x_pts)
    
    if n > 1:
        delta = np.zeros(n - 1)
        for i in range(n - 1):
            delta[i] = (y_pts[i+1] - y_pts[i]) / (x_pts[i+1] - x_pts[i])
            
        for k in range(n - 1):
            Sk = delta[k]
            k1 = k + 1
            if Sk == 0.0:
                m_pts[k] = 0.0
                m_pts[k1] = 0.0
            else:
                alpha = m_pts[k] / Sk
                beta = m_pts[k1] / Sk
                
                if m_pts[k] != 0 and alpha < 0:
                    m_pts[k] = -m_pts[k]
                    alpha = m_pts[k] / Sk
                    
                if m_pts[k1] != 0 and beta < 0:
                    m_pts[k1] = -m_pts[k1]
                    beta = m_pts[k1] / Sk
                    
                a2b3 = 2 * alpha + beta - 3
                ab23 = alpha + 2 * beta - 3
                
                if a2b3 > 0 and ab23 > 0 and alpha * (a2b3 + ab23) < (a2b3 * a2b3):
                    tauS = 3 * Sk / np.sqrt(alpha**2 + beta**2)
                    m_pts[k] = tauS * alpha
                    m_pts[k1] = tauS * beta
    return x_pts, y_pts, m_pts

def phi(y, phi_ctrl):
    """Evaluate phi relevance for each value in y.

    Evaluates phi relevance via Fritsch-Carlson
    monotone cubic Hermite spline.
    """
    y = np.asarray(y, dtype=float)
    x_pts, y_pts, m_pts = _get_hermite_spline_points(phi_ctrl)
    n = len(x_pts)
    
    if n > 1:
        spline = CubicHermiteSpline(x_pts, y_pts, dydx=m_pts, extrapolate=False)
        result = spline(y)
        
        # Values outside the control spectrum are extrapolated as constants
        result[np.isnan(result) & (y > x_pts[-1])] = y_pts[-1]
        result[np.isnan(result) & (y < x_pts[0])]  = y_pts[0]
    else:
        result = np.full_like(y, y_pts[0])

    return np.clip(result, 0.0, 1.0)


# ── CV fold generation ────────────────────────────────────────────────────────

def cv_strat(df, folds=5, seed=None):
    """Stratified K-fold: quantile-based strata of the numeric target 'y'.

    Returns a list of `folds` arrays, each containing the integer row positions
    assigned to that fold (0-based positions in df after permutation).
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    y = df.iloc[perm]["y"].values

    n_unique = len(np.unique(y))
    if n_unique <= 2:
        raise ValueError(
            f"Stratified CV requires at least 3 distinct y values; found {n_unique}."
        )

    # Bin y into quantile-based strata
    cuts = int(np.floor(len(y) / folds))
    cuts = max(2, min(cuts, 5))
    probs = np.linspace(0, 1, cuts + 1)
    breaks = np.unique(np.quantile(y, probs))  # unique to avoid degenerate bins
    strata = pd.cut(
        pd.Series(y), bins=breaks, labels=False, include_lowest=True
    ).values.astype(int)

    # Distribute indices across folds, stratum by stratum
    fold_assignments = np.zeros(len(y), dtype=int)
    for stratum_id in np.unique(strata):
        stratum_idx = np.where(strata == stratum_id)[0]
        n_in_stratum = len(stratum_idx)

        if n_in_stratum >= folds:
            min_reps = n_in_stratum // folds
            spares   = n_in_stratum % folds
            seq      = np.tile(np.arange(folds), min_reps)
            if spares > 0:
                seq = np.concatenate([seq, rng.choice(folds, spares, replace=False)])
            fold_assignments[stratum_idx] = rng.permutation(seq)
        else:
            # Fewer samples than folds: assign each to a random fold
            assigned = rng.choice(folds, size=n_in_stratum, replace=False)
            fold_assignments[stratum_idx] = assigned

    # Build list of original-row-position arrays per fold
    result = []
    for f in range(folds):
        positions_in_perm = np.where(fold_assignments == f)[0]
        original_positions = perm[positions_in_perm]
        result.append(original_positions)
    return result


def random_cv_folds(y, kfold=5, seed=None):
    """Non-stratified random K-fold split.

    Returns list of `kfold` arrays with 0-based row positions.
    """
    rng  = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    return [perm[i::kfold] for i in range(kfold)]


def make_folds(df, folds=5, strat=True, seed=None):
    """Return list of test-fold index arrays.  Dispatcher."""
    if strat:
        return cv_strat(df, folds=folds, seed=seed)
    return random_cv_folds(df["y"].values, kfold=folds, seed=seed)


# ── Main CV partitioning orchestrator ─────────────────────────────────────────

def cv_partitions(
    ds_name,
    ds_location,
    times=6,
    folds=5,
    strat=True,
    smogn=False,
    impute=False,
    infer_categoricals=True,
    max_levels=5,
    out_dir="Output",
    out_format="dat",
    na_symbol="<null>",
    max_decimals_cap=6,
    thr_rel=0.8,
    pert=0.01,
    seed=None,
):
    """Generate repeated K-fold CV partitions for a dataset.

    For each repetition × fold:
      - Original train/test files are always written.
      - If impute=True (and predictors actually have NaN): imputed files too.
      - If smogn=True: SMOGN-resampled training files too.

    Output file naming:
      Original  : <base>-<rep>-<fold>tra.<ext> / tst.<ext>
      Imputed   : <base>-imp-<rep>-<fold>tra.<ext> / tst.<ext>
      SMOGN     : <base>-<rep>X-<fold>tra.<ext>          (no imputation)
                  <base>-imp-<rep>X-<fold>tra.<ext>       (with imputation)
    """
    from .data_loader import read_dataset, write_dataset, impute_train, impute_test, encode_categoricals
    from .resampling import safe_smogn_regress

    rng = np.random.default_rng(seed)

    ds = read_dataset(ds_name, ds_location, infer_categoricals=infer_categoricals, max_levels=max_levels, max_decimals=max_decimals_cap)
    check_missing_values(ds, target_col="y")
    
    # ENCODING: One-hot encode all categorical or string predictors (ignore target 'y')
    ds = encode_categoricals(ds, target_col="y", drop_first=True)

    base = Path(ds_name).stem
    out_root = (Path(out_dir) / base) if not Path(out_dir).is_absolute() else (Path(out_dir) / base)
    out_root.mkdir(parents=True, exist_ok=True)
    template_file = (Path(ds_location) / ds_name) if ds_location else Path(ds_name)

    # ── Dataset-level gates ───────────────────────────────────────────────────
    predictors_all = ds.drop(columns=["y"])
    has_missing    = predictors_all.isna().any().any()

    if impute and not has_missing:
        print(
            f"  impute=True but no NaN in predictors -> skipping IterativeImputer (MICE) for: {ds_name}"
        )
        impute = False

    if smogn and not impute and has_missing:
        print(
            f"  smogn=True but predictors have NaN and impute=False -> disabling SMOGN for: {ds_name}"
        )
        smogn = False

    print(
        f"Dataset: {ds_name} | CV: {'stratified' if strat else 'random'} | "
        f"Impute: {'ON' if impute else 'OFF'} | SMOGN: {'ON' if smogn else 'OFF'} | "
        f"Output: {out_root}"
    )

    for rep in range(1, times + 1):
        fold_indices = make_folds(ds, folds=folds, strat=strat, seed=int(rng.integers(0, 2**31)))

        for fold_num, test_idx in enumerate(fold_indices, start=1):
            train_idx = np.setdiff1d(np.arange(len(ds)), test_idx)
            train_dat = ds.iloc[train_idx].reset_index(drop=True)
            test_dat  = ds.iloc[test_idx].reset_index(drop=True)

            # ── Always write originals ────────────────────────────────────────
            write_dataset(
                train_dat,
                out_root / f"{base}-{rep}-{fold_num}tra.{out_format}",
                template_file,
                na_symbol=na_symbol,
                out_format=out_format
            )
            write_dataset(
                test_dat,
                out_root / f"{base}-{rep}-{fold_num}tst.{out_format}",
                template_file,
                na_symbol=na_symbol,
                out_format=out_format
            )

            # ── Imputed versions ──────────────────────────────────────────────
            train_for_smogn = train_dat  # default: original
            imp_result      = None

            if impute:
                imp_result = impute_train(
                    train_dat,
                    target_col="y",
                    max_decimals_cap=max_decimals_cap,
                    random_state=int(rng.integers(0, 2**31)),
                )
                train_imp = imp_result["train_imp"]
                test_imp  = impute_test(
                    train_imp,
                    test_dat,
                    dec_map=imp_result["dec_map"],
                    range_map=imp_result["range_map"],
                    kernel=imp_result["kernel"],
                    target_col="y",
                )
                write_dataset(
                    train_imp,
                    out_root / f"{base}-imp-{rep}-{fold_num}tra.{out_format}",
                    template_file,
                    na_symbol=na_symbol,
                    out_format=out_format
                )
                write_dataset(
                    test_imp,
                    out_root / f"{base}-imp-{rep}-{fold_num}tst.{out_format}",
                    template_file,
                    na_symbol=na_symbol,
                    out_format=out_format
                )
                train_for_smogn = train_imp  # SMOGN uses imputed set when available

            # ── SMOGN resampled training sets ─────────────────────────────────
            if smogn:
                smogn_name = (
                    f"{base}-imp-{rep}X-{fold_num}tra.{out_format}"
                    if impute
                    else f"{base}-{rep}X-{fold_num}tra.{out_format}"
                )
                log_file = str(out_root / "error_log.txt")

                # Build phi_ctrl from THIS fold's training set
                # and convert categoricals to integer codes before calling SMOGN
                from .utils import (
                    decimal_map_from_reference,
                    range_map_from_reference,
                    apply_range_cap,
                    apply_decimal_map,
                )
                train_num    = _make_numeric_for_smogn(train_for_smogn)
                phi_ctrl_fold = phi_control(train_num["y"].values, method="extremes")
                dec_map_s    = decimal_map_from_reference(train_num, max_decimals_cap=max_decimals_cap)
                range_map_s  = range_map_from_reference(train_num)

                result = safe_smogn_regress(
                    df=train_num,
                    target_col="y",
                    phi_ctrl=phi_ctrl_fold,
                    thr_rel=thr_rel,
                    pert=pert,
                    log_file=log_file,
                )

                if result is not None:
                    result = apply_range_cap(result, range_map_s)
                    result = apply_decimal_map(result, dec_map_s)
                    write_dataset(
                        result, 
                        out_root / smogn_name, 
                        template_file, 
                        na_symbol=na_symbol,
                        out_format=out_format
                    )


def _make_numeric_for_smogn(df):
    """Convert categorical columns to integer codes.

    Returns a copy of df where every categorical/object column is replaced by
    its integer code (1-based).
    """
    out = df.copy()
    for col in out.columns:
        if col == "y":
            continue
        if out[col].dtype == object:
            out[col] = pd.Categorical(out[col])
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].cat.codes + 1  # 1-based
    return out
