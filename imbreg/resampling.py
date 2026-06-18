"""
resampling.py - SMOGN strategy for imbalanced regression

SMOGN (Synthetic Minority Over-sampling Technique for Regression with Gaussian Noise) selects between:
  - SmoteR  (interpolation) when two examples are close to each other
  - GaussNoise (Gaussian perturbation) when they are far apart
"""
import traceback

import numpy as np
import pandas as pd

from .stratification import phi_control, phi
from .utils import compute_distances, compute_neighbours


# ── Public entry point ────────────────────────────────────────────────────────

def smogn_regress(
    df,
    target_col="y",
    method="extremes",
    npts=None,
    control_pts=None,
    thr_rel=0.5,
    c_perc="balance",
    k=5,
    repl=False,
    dist="Euclidean",
    p=2,
    pert=0.01,
    phi_ctrl=None,
    seed=None,
):
    """SMOGN resampling for imbalanced regression.

    Parameters
    ----------
    df         : pandas DataFrame; target column must be present and last,
                 or identified by target_col.
    target_col : name of the target column (default 'y').
    method     : relevance method passed to phi_control if phi_ctrl is None.
    npts       : passed through to phi_ctrl construction (unused if phi_ctrl given).
    control_pts: manual control points (unused if phi_ctrl given).
    thr_rel    : relevance threshold separating rare from normal cases.
    c_perc     : 'balance' | 'extreme' | list of per-bump multipliers.
    k          : number of nearest neighbours for SmoteR.
    repl       : allow replacement when undersampling.
    dist       : distance metric ('Euclidean', 'Manhattan', 'p-norm').
    p          : Minkowski p parameter (used when dist='p-norm').
    pert       : perturbation magnitude for GaussNoise.
    phi_ctrl   : pre-built phi_ctrl dict; if None, built from method/control_pts.
    seed       : random seed.

    Returns
    -------
    pandas.DataFrame
        The resampled dataset containing the original and synthetic rows.
    """
    rng = np.random.default_rng(seed)
    df  = df.reset_index(drop=True)

    # ── Move target to last column ────────────────────────────────────────────
    orig_order  = list(df.columns)
    target_idx  = orig_order.index(target_col)
    need_reorder = target_idx < len(orig_order) - 1

    if need_reorder:
        cols_reord = orig_order.copy()
        cols_reord[target_idx], cols_reord[-1] = cols_reord[-1], cols_reord[target_idx]
        dat = df[cols_reord].copy()
    else:
        dat = df.copy()

    y = dat[target_col].values.astype(float)

    # ── Build phi relevance control ────────────────────────────────────────────
    if phi_ctrl is None:
        if control_pts is not None:
            phi_ctrl = {
                "method":      method,
                "extr_type":   "both",
                "npts":        len(np.asarray(control_pts)) // 3,
                "control_pts": np.asarray(control_pts, dtype=float).reshape(-1, 3),
            }
        else:
            phi_ctrl = phi_control(y, method=method)

    # ── Evaluate phi on sorted y ──────────────────────────────────────────────
    sort_order = np.argsort(y)          # positions in dat that sort y ascending
    y_sorted   = y[sort_order]
    phi_sorted = phi(y_sorted, phi_ctrl)

    if not np.any(phi_sorted < 1.0):
        raise ValueError(
            "All points have relevance 1. Please redefine the relevance function."
        )
    if not np.any(phi_sorted > 0.0):
        raise ValueError(
            "All points have relevance 0. Please redefine the relevance function."
        )

    # ── Find bumps (transitions across thr_rel) ───────────────────────────────
    bumps = [
        i
        for i in range(len(y_sorted) - 1)
        if (phi_sorted[i] >= thr_rel) != (phi_sorted[i + 1] >= thr_rel)
    ]
    nbump = len(bumps) + 1

    # obs_ind[i] = array of original row positions (into dat) for bump i
    obs_ind: list[np.ndarray] = []
    last = 0
    for b in bumps:
        obs_ind.append(sort_order[last : b + 1])
        last = b + 1
    obs_ind.append(sort_order[last:])

    # ── Parse C.perc ──────────────────────────────────────────────────────────
    bump_sizes = np.array([len(obs_ind[i]) for i in range(nbump)], dtype=float)

    if isinstance(c_perc, list):
        if len(c_perc) != nbump:
            raise ValueError(
                f"c_perc list length ({len(c_perc)}) must equal number of bumps ({nbump})."
            )
        c_perc_list = c_perc
    elif c_perc == "balance":
        B = round(len(dat) / nbump)
        c_perc_list = [B / bump_sizes[i] for i in range(nbump)]
    elif c_perc == "extreme":
        B = round(len(dat) / nbump)
        rescale = nbump * B / float(np.sum(B**2 / bump_sizes))
        obj = np.round((B**2 / bump_sizes) * rescale, 2)
        c_perc_list = list(np.round(obj / bump_sizes, 1))
    else:
        raise ValueError(f"Unknown c_perc value: '{c_perc}'.  Use 'balance', 'extreme', or a list.")

    # ── Main resampling loop ──────────────────────────────────────────────────
    new_frames: list[pd.DataFrame] = []

    for i in range(nbump):
        row_idx   = obs_ind[i]   # original row positions in dat
        cp        = float(c_perc_list[i])
        bump_data = dat.iloc[row_idx]

        if abs(cp - 1.0) < 1e-9:
            new_frames.append(bump_data)

        elif cp > 1.0:
            new_exs = _smogn_regress_exs(
                orig=dat,
                ind=row_idx,
                tgt_col=target_col,
                N=cp,
                k=k,
                dist=dist,
                p=p,
                pert=pert,
                rng=rng,
            )
            new_frames.append(new_exs)
            new_frames.append(bump_data)

        else:  # cp < 1.0
            n_sel     = max(1, int(cp * len(row_idx)))
            sel_idx   = rng.choice(row_idx, size=n_sel, replace=repl)
            new_frames.append(dat.iloc[sel_idx])

    new_frames = [f for f in new_frames if len(f) > 0]
    newdata = pd.concat(new_frames, ignore_index=True)

    # ── Restore original column order ─────────────────────────────────────────
    if need_reorder:
        newdata = newdata[orig_order]

    return newdata


# ── Core synthetic example generator ─────────────────────────────────────────

def _smogn_regress_exs(orig, ind, tgt_col, N, k, dist, p, pert, rng):
    """Generate synthetic examples for one bump using the SMOGN strategy.

    Parameters
    ----------
    orig    : full dat DataFrame (all bumps).
    ind     : 0-based row indices into orig that belong to this bump.
    tgt_col : name of the target column (last column in orig after reordering).
    N       : over-sampling multiplier (C.perc[[i]]).
    k, dist, p, pert : as in smogn_regress().
    rng     : numpy Generator.

    Returns
    -------
    pandas DataFrame with the new synthetic rows.
    """
    col_names = list(orig.columns)
    tgt_col_idx = col_names.index(tgt_col)   # 0-based; should be last

    dat = orig.iloc[ind].reset_index(drop=True).copy()

    # ── Identify and remove constant columns ──────────────────────────────────
    const_cols = [i for i in range(dat.shape[1]) if dat.iloc[:, i].nunique() <= 1]
    has_const  = len(const_cols) > 0

    if has_const:
        badds        = dat.copy()
        const_values = dat.iloc[0, const_cols]
        keep_cols    = [i for i in range(dat.shape[1]) if i not in set(const_cols)]
        dat          = dat.iloc[:, keep_cols].copy()
        tgt_col_idx  = len(dat.columns) - 1   # target is still last after removal
        col_names    = list(dat.columns)

    nT = dat.shape[0]
    nC = dat.shape[1]

    # ── Encode categoricals as integers (1-based) ─────────────────────────────
    T        = np.full((nT, nC), np.nan, dtype=float)
    nomatr   = []   # 0-based column indices of categorical columns

    for col_i, col_name in enumerate(dat.columns):
        col_data = dat[col_name]
        if col_data.dtype == object:
            col_data = col_data.astype("category")
        if isinstance(col_data.dtype, pd.CategoricalDtype):
            T[:, col_i] = col_data.cat.codes.values + 1   # 1-based
            nomatr.append(col_i)
        else:
            T[:, col_i] = col_data.values.astype(float)

    nomatr_set = set(nomatr)

    # ── Feature ranges for distance normalisation ─────────────────────────────
    ranges = np.ones(nC, dtype=float)
    for x in range(nC):
        if x not in nomatr_set:
            r = float(np.nanmax(T[:, x]) - np.nanmin(T[:, x]))
            ranges[x] = r if r > 0 else 1.0

    # ── k-NN and distance matrix (on feature columns only) ───────────────────
    effective_k = min(k, nT - 1)   # can't have more neighbours than rows - 1
    if effective_k < 1:
        # Edge case: only 1 row in bump → return empty DataFrame
        return pd.DataFrame(columns=orig.columns)

    feat_idx = [i for i in range(nC) if i != tgt_col_idx]
    X_feats  = T[:, feat_idx]

    kNNs = compute_neighbours(X_feats, effective_k, metric=dist, p=p)   # shape (nT, effective_k), 0-based
    DM   = compute_distances(X_feats, metric=dist, p=p)                 # shape (nT, nT)

    # maxDM[i] = median of all distances from row i (including self-distance 0) / 2
    maxDM = np.median(DM, axis=1) / 2.0

    # ── Compute number of synthetic examples ──────────────────────────────────
    nexs  = int(N - 1)              # synthetic copies per row (integer part)
    extra = int(nT * (N - 1 - nexs))  # extra examples for a random subset of rows
    idx_extra = rng.choice(nT, size=extra, replace=False) if extra > 0 else np.array([], dtype=int)

    total_new = nexs * nT + extra
    if total_new == 0:
        return pd.DataFrame(columns=orig.columns)

    newM = np.full((total_new, nC), np.nan, dtype=float)

    # ── Oversampling loops ────────────────────────────────────────────────────

    def _generate_one(row_i, dest_idx, use_pert_override=None):
        """Fill newM[dest_idx] from row_i using SMOGN strategy."""
        neig      = int(rng.integers(0, effective_k))   # 0-based position in kNNs[row_i]
        neigh_row = int(kNNs[row_i, neig])              # 0-based row index in T

        # Distances from row_i to each of its k neighbours
        neigh_dists = DM[row_i, kNNs[row_i]]
        slist       = set(np.where(neigh_dists < maxDM[row_i])[0])  # 0-based positions

        if neig in slist:
            # ── SmoteR (interpolation) ─────────────────────────────────────
            alpha    = rng.random()
            new_row  = newM[dest_idx]                   # view into newM

            # Interpolate numeric features
            for x in range(nC):
                if x == tgt_col_idx:
                    continue
                if x in nomatr_set:
                    # Categorical: random pick from {sample, neighbour}
                    choices = np.array([T[neigh_row, x], T[row_i, x]])
                    new_row[x] = choices[rng.integers(0, 2)]
                else:
                    new_row[x] = T[row_i, x] + alpha * (T[neigh_row, x] - T[row_i, x])

            # Weighted target interpolation (distance-based)
            num_feats = [x for x in range(nC) if x not in nomatr_set and x != tgt_col_idx]
            d1 = d2 = 0.0
            for x in num_feats:
                d1 += abs(T[row_i, x]   - new_row[x]) / ranges[x]
                d2 += abs(T[neigh_row, x] - new_row[x]) / ranges[x]
            if nomatr:
                d1 += float(np.sum(T[row_i, nomatr]    != new_row[nomatr]))
                d2 += float(np.sum(T[neigh_row, nomatr] != new_row[nomatr]))

            if abs(d1 - d2) < 1e-12:
                new_row[tgt_col_idx] = (T[row_i, tgt_col_idx] + T[neigh_row, tgt_col_idx]) / 2.0
            else:
                new_row[tgt_col_idx] = (
                    d2 * T[row_i, tgt_col_idx] + d1 * T[neigh_row, tgt_col_idx]
                ) / (d1 + d2)

        else:
            # ── GaussNoise ───────────────────────────────────────────────────
            tpert = use_pert_override if use_pert_override is not None else min(maxDM[row_i], pert)

            for num_col in range(nC):
                if np.isnan(T[row_i, num_col]):
                    newM[dest_idx, num_col] = np.nan
                    continue
                sd_col = float(np.nanstd(T[:, num_col], ddof=1))
                newM[dest_idx, num_col] = T[row_i, num_col] + rng.normal(0.0, sd_col * tpert)
                if num_col in nomatr_set:
                    col_vals = T[:, num_col][~np.isnan(T[:, num_col])]
                    unique_v, counts = np.unique(col_vals, return_counts=True)
                    if len(unique_v) == 1:
                        newM[dest_idx, num_col] = unique_v[0]
                    else:
                        probs = counts / counts.sum()
                        newM[dest_idx, num_col] = rng.choice(unique_v, p=probs)

    # Main nexs loop
    if nexs > 0:
        for i in range(nT):
            for n in range(nexs):
                _generate_one(i, i * nexs + n)

    # Extra examples loop (uses hardcoded 0.02 cap for GaussNoise)
    for count, i in enumerate(idx_extra):
        dest = nexs * nT + count
        # The extra loop uses 0.02 cap (not pert param)
        # Replicate mathematically: compute tpert with 0.02 instead of pert
        tpert_extra = 0.02 if maxDM[i] > 0.02 else maxDM[i]
        _generate_one(i, dest, use_pert_override=tpert_extra)

    # ── Decode integer-encoded categoricals back to original categories ───────
    new_df = pd.DataFrame(newM, columns=dat.columns)
    for col_i in nomatr:
        col_name  = dat.columns[col_i]
        orig_cats = dat[col_name].cat.categories        # original category labels
        codes = new_df[col_name].round().astype(int) - 1   # 1-based → 0-based
        codes = codes.clip(0, len(orig_cats) - 1)
        new_df[col_name] = pd.Categorical.from_codes(codes, categories=orig_cats)

    # ── Restore constant columns ──────────────────────────────────────────────
    if has_const:
        const_col_names = [badds.columns[i] for i in const_cols]
        for j, cname in enumerate(const_col_names):
            new_df[cname] = const_values.iloc[j]
        # Restore original column order (before constant removal)
        new_df = new_df[list(badds.columns)]

    return new_df


# ── Safe wrapper ──────────────────────────────────────────────────────────────

def safe_smogn_regress(df, target_col="y", phi_ctrl=None, thr_rel=0.8, pert=0.01, log_file=None, **kwargs):
    """Call smogn_regress() inside a try/except; return None on failure.
    """
    try:
        return smogn_regress(
            df,
            target_col=target_col,
            phi_ctrl=phi_ctrl,
            thr_rel=thr_rel,
            pert=pert,
            **kwargs,
        )
    except Exception as exc:
        msg = f"Error in smogn_regress: {exc}\n{traceback.format_exc()}"
        print(msg)
        if log_file is not None:
            with open(log_file, "a", encoding="utf-8") as fh:
                fh.write(msg + "\n")
        return None
