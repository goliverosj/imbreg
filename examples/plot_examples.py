"""
plot_examples.py – Visualization examples using imbreg.plots.

Demonstrates all 4 plotting functions available in the library:
  1. Target distribution histogram with phi(y) overlay
  2. 2D scatter plot (predictor vs target, colored by rare/normal)
  3. 3D interactive scatter plot (Plotly)
  4. Prediction error plot (actual vs predicted)

Requires: matplotlib, seaborn, plotly
Outputs:  Figures are displayed interactively AND saved to Output/plots/
"""
import sys
from pathlib import Path

import numpy as np

# ── Make the library importable when running from the project root ────────────
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from imbreg import (
    phi_control, phi, read_dataset,
    plot_target_distribution,
    plot_scatter_2d,
    plot_scatter_3d,
    plot_prediction_error,
)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

DATASET_NAME = "ser.dat"           # Dataset to visualize
DATASET_DIR  = "Datasets"              # Folder containing the dataset
OUTPUT_DIR   = "Plots"          # Folder to save generated figures
THR_REL      = 0.8                     # Relevance threshold

# ══════════════════════════════════════════════════════════════════════════════


def main():
    # ── Setup ─────────────────────────────────────────────────────────────────
    ds_path = str(SCRIPT_DIR.parent / DATASET_DIR)
    out_path = SCRIPT_DIR.parent / OUTPUT_DIR
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {DATASET_NAME}")
    df = read_dataset(DATASET_NAME, ds_path)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")

    # Compute relevance
    phi_ctrl = phi_control(df["y"].values, method="extremes")
    relevance = phi(df["y"].values, phi_ctrl)
    n_rare = int(np.sum(relevance >= THR_REL))
    print(f"  Rare cases (phi >= {THR_REL}): {n_rare} ({n_rare/len(df)*100:.1f}%)")

    # Pick the first two numeric predictor columns for scatter plots
    predictor_cols = [c for c in df.columns if c != "y"]
    feat1 = predictor_cols[0]
    feat2 = predictor_cols[1] if len(predictor_cols) > 1 else predictor_cols[0]

    # ── 1. Target Distribution with phi overlay ───────────────────────────────
    print("\n[1/4] Generating target distribution histogram...")
    fig1 = plot_target_distribution(
        df, target_col="y", phi_ctrl=phi_ctrl, thr_rel=THR_REL,
        plot_phi=True,
        title=f"Target Distribution – {Path(DATASET_NAME).stem} (thr={THR_REL})"
    )
    fig1.savefig(out_path / "target_distribution.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path / 'target_distribution.png'}")

    # ── 2. 2D Scatter Plot ────────────────────────────────────────────────────
    print(f"\n[2/4] Generating 2D scatter ({feat1} vs y)...")
    fig2 = plot_scatter_2d(
        df, target_col="y", feature_col=feat1,
        phi_ctrl=phi_ctrl, thr_rel=THR_REL,
        title=f"2D Scatter – {feat1} vs y"
    )
    fig2.savefig(out_path / "scatter_2d.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path / 'scatter_2d.png'}")

    # ── 3. 3D Interactive Scatter Plot (Plotly) ───────────────────────────────
    print(f"\n[3/4] Generating 3D interactive scatter ({feat1}, {feat2}, y)...")
    fig3 = plot_scatter_3d(
        df, target_col="y",
        feature1_col=feat1, feature2_col=feat2,
        phi_ctrl=phi_ctrl, thr_rel=THR_REL,
        title=f"3D Scatter – {feat1} vs y vs {feat2}"
    )
    fig3.write_html(str(out_path / "scatter_3d.html"))
    print(f"  Saved: {out_path / 'scatter_3d.html'} (open in browser)")

    # ── 4. Prediction Error Plot ──────────────────────────────────────────────
    print("\n[4/4] Generating prediction error plot (simulated predictions)...")

    # Simulate noisy predictions for demonstration
    y_true = df["y"].values.astype(float)
    noise = np.random.default_rng(42).normal(0, np.std(y_true) * 0.15, len(y_true))
    y_pred = y_true + noise

    fig4 = plot_prediction_error(
        y_true, y_pred, phi_ctrl=phi_ctrl, thr_rel=THR_REL,
        title="Prediction Error – Simulated Model"
    )
    fig4.savefig(out_path / "prediction_error.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path / 'prediction_error.png'}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n[OK] All 4 plots generated successfully in: {out_path}")
    print("   - target_distribution.png")
    print("   - scatter_2d.png")
    print("   - scatter_3d.html  (interactive, open in browser)")
    print("   - prediction_error.png")

    # Show plots interactively if in an interactive environment
    import matplotlib
    import matplotlib.pyplot as plt
    if matplotlib.get_backend().lower() not in ["agg", "pdf", "svg", "ps", "template"]:
        plt.show()


if __name__ == "__main__":
    main()
