"""
quickstart.py – Minimal usage example for imbreg.

Shows how to:
  1. Load a dataset
  2. Compute the relevance function phi(y)
  3. Apply SMOGN resampling
  4. Evaluate predictions with utility F1 and SERA

No external files needed – creates synthetic data on the fly.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Make the library importable when running from the project root ────────────
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from imbreg import (
    phi_control, phi, smogn_regress,
    utility_f1_score, sera_score
)

# ══════════════════════════════════════════════════════════════════════════════
# 1. Create a simple imbalanced regression dataset
# ══════════════════════════════════════════════════════════════════════════════

np.random.seed(42)
n = 200
X = np.random.normal(0, 1, (n, 3))
y = np.concatenate([
    np.random.normal(10, 1, n - 15),    # Majority: normal values
    np.random.normal(30, 2, 15)          # Minority: rare extreme values
])
df = pd.DataFrame(X, columns=["feature_1", "feature_2", "feature_3"])
df["y"] = y

print(f"Original dataset: {len(df)} rows")

# ══════════════════════════════════════════════════════════════════════════════
# 2. Compute relevance function phi(y)
# ══════════════════════════════════════════════════════════════════════════════

phi_ctrl = phi_control(df["y"].values, method="extremes")
relevance = phi(df["y"].values, phi_ctrl)

n_rare = int(np.sum(relevance >= 0.8))
print(f"Rare cases (phi >= 0.8): {n_rare} ({n_rare/len(df)*100:.1f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Apply SMOGN resampling (SmoteR + GaussNoise)
# ══════════════════════════════════════════════════════════════════════════════

df_resampled = smogn_regress(
    df, target_col="y", phi_ctrl=phi_ctrl,
    thr_rel=0.8, k=5, seed=42
)
relevance_resampled = phi(df_resampled["y"].values, phi_ctrl)
n_rare_resampled = int(np.sum(relevance_resampled >= 0.8))
print(f"Resampled dataset: {len(df_resampled)} rows "
      f"(balanced: {n_rare_resampled} rare / {len(df_resampled) - n_rare_resampled} normal)")

# ══════════════════════════════════════════════════════════════════════════════
# 4. Simulate predictions and evaluate with utility metrics
# ══════════════════════════════════════════════════════════════════════════════

y_true = df["y"].values
y_pred = y_true + np.random.normal(0, 0.5, len(y_true))  # Noisy predictions

# Utility F1-Score (asymmetric, relevance-aware)
result = utility_f1_score(y_true, y_pred, phi_ctrl, thr_rel=0.8)
print(f"\n--- Utility Metrics ---")
print(f"  F1-Score:  {result['f1_score']:.4f}")
print(f"  Precision: {result['precision']:.4f}")
print(f"  Recall:    {result['recall']:.4f}")

# SERA (Squared Error-Relevance Area)
phi_true = phi(y_true, phi_ctrl)
sera = sera_score(y_true, y_pred, phi_true)
print(f"  SERA:      {sera:.4f}")

print("\n[OK] Quickstart completed successfully!")
