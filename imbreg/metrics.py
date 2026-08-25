import numpy as np
from .stratification import phi, _get_hermite_spline_points

class PhiBumpsResult:
    def __init__(self, n):
        self.n = 0
        self.bleft = np.full(n+1, np.nan)
        self.bmax = np.full(n+1, np.nan)
        self.bloss = np.full(n+1, np.nan)

def bumps_set(x_pts, y_pts, m_pts, loss_args=0.0):
    npts = len(x_pts)
    H_b = m_pts.copy()
    H_x = x_pts.copy()
    H_a = y_pts.copy()

    critical_idx = []
    for i in range(npts):
        if np.abs(H_b[i]) == 0:
            critical_idx.append(i)

    nB = npts + 1  # safety buffer
    B = PhiBumpsResult(nB)
    B.bleft[0] = -np.inf
    B.bmax[0] = -np.inf
    B.bloss[0] = np.inf

    if len(critical_idx) == 0:
        B.bloss[0] = loss_args
        B.n = 1
        return B

    sumB = H_x[critical_idx[0]]
    nb = 1
    i = 0
    in_bump = True
    j = len(critical_idx)

    while i < j - 1:
        d1 = H_a[critical_idx[i + 1]] - H_a[critical_idx[i]]

        if d1 == 0:
            sumB += H_x[critical_idx[i + 1]]
            nb += 1
        else:
            if d1 < 0 and in_bump:
                B.bmax[B.n] = sumB / nb

                if np.isfinite(B.bmax[B.n]) and np.isfinite(B.bleft[B.n]):
                    B.bloss[B.n] = np.abs(B.bmax[B.n] - B.bleft[B.n])

                in_bump = False
            elif d1 > 0 and (not in_bump or B.n == 0):
                B.n += 1
                B.bleft[B.n] = sumB / nb

                if np.isfinite(B.bmax[B.n - 1]) and np.isfinite(B.bleft[B.n]):
                    delta = np.abs(B.bmax[B.n - 1] - B.bleft[B.n])
                    if delta < B.bloss[B.n - 1]:
                        B.bloss[B.n - 1] = 2 * delta
                    else:
                        B.bloss[B.n - 1] = 2 * B.bloss[B.n - 1]

                in_bump = True

            sumB = H_x[critical_idx[i + 1]]
            nb = 1
        i += 1

    if B.n > 0:
        if in_bump:
            B.bmax[B.n] = sumB / nb
            if np.isfinite(B.bmax[B.n]) and np.isfinite(B.bleft[B.n]):
                B.bloss[B.n] = 2 * np.abs(B.bmax[B.n] - B.bleft[B.n])
        else:
            B.n += 1
            B.bleft[B.n] = sumB / nb
            B.bmax[B.n] = np.inf

            if np.isfinite(B.bmax[B.n - 1]) and np.isfinite(B.bleft[B.n]):
                delta = np.abs(B.bmax[B.n - 1] - B.bleft[B.n])
                if delta < B.bloss[B.n - 1]:
                    B.bloss[B.n - 1] = 2 * delta
                else:
                    B.bloss[B.n - 1] = 2 * B.bloss[B.n - 1]

        if not np.isfinite(B.bmax[0]):
            B.bloss[0] = B.bloss[1]
        
        # handle Java out-of-bounds safety conceptually:
        try:
            if not np.isfinite(B.bmax[B.n]):
                B.bloss[B.n] = B.bloss[B.n - 1]
        except IndexError:
            pass

    else:
        B.bloss[0] = loss_args

    B.n += 1
    return B


def find_interval(xt, n, x):
    for i in range(n):
        if xt[i] > x:
            return i
    return n

def benefcost_lin(y, ypred, ypred_phi, bumpI):
    i = 0
    if bumpI.n > 1:
        i = find_interval(bumpI.bleft, bumpI.n, y)
        if i > 0:
            i -= 1

    lossA = np.inf
    if ypred <= y:
        if i > 0 and np.isfinite(bumpI.bleft[i]):
            lossA = np.abs(y - bumpI.bleft[i])
    else:
        if (i + 1) < bumpI.n and np.isfinite(bumpI.bleft[i + 1]):
            lossA = np.abs(y - bumpI.bleft[i + 1])

    lb = lossA if lossA < bumpI.bloss[i] else bumpI.bloss[i]

    lossA = np.inf
    if ypred <= y:
        if i > 0 and np.isfinite(bumpI.bmax[i - 1]):
            lossA = np.abs(y - bumpI.bmax[i - 1])
    else:
        if (i + 1) < bumpI.n and np.isfinite(bumpI.bmax[i + 1]):
            lossA = np.abs(y - bumpI.bmax[i + 1])

    lc = lossA if lossA < bumpI.bloss[i] else bumpI.bloss[i]

    yc = y - lc if ypred <= y else y + lc
    ycphi = ypred_phi

    return lb, lc, ycphi


def util_value(y, ypred, y_phiF, ypred_phiF, bumpI, p=0.5):
    lb, lc, ycphi = benefcost_lin(y, ypred, ypred_phiF, bumpI)

    l = np.abs(y - ypred)
    
    if lb == 0 or l > lb:
        benef = 0.0
    else:
        benef = 1.0 - (l / lb)

    jphi = p * y_phiF + (1 - p) * ycphi

    if lc == 0 or l > lc:
        cost = 1.0
    else:
        cost = l / lc

    uv = y_phiF * benef - jphi * cost
    return uv


def sum_kahan(values):
    # Kahan summation equivalent
    sum_val = 0.0
    c = 0.0
    for y_val in values:
        y = y_val - c
        t = sum_val + y
        c = (t - sum_val) - y
        sum_val = t
    return sum_val

def utility_f1_score(y_true, y_pred, phi_ctrl, thr_rel=0.8, beta=1.0, use_util=True):
    """
    Computes the utility-based formalisation of Precision, Recall, and F-measure 
    for continuous variables given a domain relevance threshold.

    Exact mathematical implementation of utility-based F-measure calculation.
    Based on Rita Ribeiro's formulation.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth target values.
    y_pred : array-like of shape (n_samples,)
        Predicted target values.
    phi_ctrl : dict or tuple
        The Hermite spline relevance control points, usually generated via `phi_control`.
    thr_rel : float, default=0.8
        The relevance threshold [0, 1] that dictates when an error causes a loss in utility.
    beta : float, default=1.0
        The weighting parameter between precision and recall (default gives equal weight, F1).
    use_util : bool, default=True
        Whether to calculate precision/recall topologically utilizing bump limits and utilities. 
        If False, calculates a naive relevance-weighted hard metric.

    Returns
    -------
    dict
        A dictionary containing the keys:
        - "precision" (float)
        - "recall" (float)
        - "f{beta}_score" (float)

    Raises
    ------
    ValueError
        If `y_true` and `y_pred` lengths do not match.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    n = len(y_true)

    if n != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    x_pts, y_pts, m_pts = _get_hermite_spline_points(phi_ctrl)
    
    # Calculate default tloss based on Cherkassky and Ma, 2002 (matching UBA's default loss.control)
    tau = 3.0
    mean_y = np.mean(y_true)
    tL = np.abs(mean_y - y_true)
    tloss = tau * np.std(tL, ddof=1) * np.sqrt(np.log(n) / n)
    
    # Generate Bumps (cost/benefit topological surfaces) for current Relevance Control
    bumpI = bumps_set(x_pts, y_pts, m_pts, loss_args=tloss)

    phi_true = phi(y_true, phi_ctrl)
    phi_pred = phi(y_pred, phi_ctrl)

    utilities = np.zeros(n)
    for i in range(n):
        utilities[i] = util_value(y_true[i], y_pred[i], phi_true[i], phi_pred[i], bumpI, p=0.5)

    wt = np.ones(n)
    
    # == PRECISION CALCULATION ==
    num_prec = []
    den_prec = []
    for i in range(n):
        if phi_pred[i] >= (thr_rel - 1e-9): # Floating point safety
            u_temp_num = np.abs(1 + utilities[i]) if use_util else 1.0
            num_prec.append(u_temp_num * wt[i])

            u_temp_den = np.abs(1 + phi_pred[i]) if use_util else 1.0
            den_prec.append(u_temp_den * wt[i])

    if len(num_prec) == 0:
        precision = 1e-10
    else:
        s_den_prec = sum_kahan(den_prec)
        if s_den_prec == 0.0:
            precision = 0.0
        else:
            s_num_prec = sum_kahan(num_prec)
            precision = s_num_prec / s_den_prec

    # == RECALL CALCULATION ==
    num_rec = []
    den_rec = []
    for i in range(n):
        if phi_true[i] >= (thr_rel - 1e-9): # Floating point safety
            u_temp_den = np.abs(1 + phi_true[i]) if use_util else 1.0
            den_rec.append(u_temp_den * wt[i])

            u_temp_num = np.abs(1 + utilities[i]) if use_util else 1.0
            num_rec.append(u_temp_num * wt[i])

    if len(num_rec) == 0:
        recall = 1e-10
    else:
        s_den_rec = sum_kahan(den_rec)
        if s_den_rec == 0.0:
            recall = 0.0
        else:
            s_num_rec = sum_kahan(num_rec)
            recall = s_num_rec / s_den_rec

    # Harmonic Mean
    if np.abs(precision) == 0 or np.abs(recall) == 0:
        f1 = 0.0
    else:
        f1 = ((beta**2 + 1) * precision * recall) / ((beta**2 * precision) + recall)

    return {
        "precision": float(precision),
        "recall": float(recall),
        f"f{int(beta)}_score": float(f1)
    }

def sera_score(y_true, y_pred, phi_true, tloss=0.01):
    """
    Computes the SERA (Squared Error Relevance Area) metric.
    
    Based on the paper 'Sera - Imbalanced regression and extreme value prediction' 
    (Nuno Moniz, Rita P. Ribeiro, 2020).
    
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth target values.
    y_pred : array-like of shape (n_samples,)
        Predicted target values.
    phi_true : array-like of shape (n_samples,)
        Relevance mapping of the ground truth target values [0, 1].
    tloss : float, default=0.01
        The step size spacing for the varying threshold 't' spanning [0, 1].
        This defines the granularity of the integration.
    
    Returns
    -------
    float
        The scalar area under the relevance-weighted squared error (SERA) curve.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    phi_true = np.asarray(phi_true, dtype=float).ravel()
    
    # Generate continuous thresholds t between 0 and 1
    # Ex: if tloss=0.01, there will be 101 thresholds (0, 0.01, 0.02, ..., 1.0)
    thresholds = np.arange(0, 1.0 + tloss, tloss)
    errors_at_t = []
    
    # Individual squared error for each point
    sq_errors = (y_true - y_pred) ** 2
    
    for t in thresholds:
        # Sum the squared error ONLY for cases whose relevance is >= t
        mask = (phi_true >= t)
        if np.any(mask):
            errors_at_t.append(np.sum(sq_errors[mask]))
        else:
            errors_at_t.append(0.0)
            
    # Calculate the continuous area under the curve
    # Using the trapezoidal rule as implemented in standard packages
    if hasattr(np, 'trapezoid'):
        sera_area = np.trapezoid(errors_at_t, thresholds)
    else:
        sera_area = np.trapz(errors_at_t, thresholds)
        
    return float(sera_area)
