"""
imbreg - Imbalanced Regression library.

Public API
----------
Phi relevance
    phi_control   - build relevance control structure
    phi           - evaluate relevance for target values

Resampling
    smogn_regress  - SMOGN strategy resampling (SmoteR + GaussNoise)

Stratification / CV
    cv_partitions - repeated K-fold CV with optional SMOGN + imputation
    make_folds    - generate fold indices (stratified or random)

Data I/O
    read_dataset      - read KEEL-style .dat, csv and arff datasets
    write_dataset     - write datasets (CSV/KEEL)
    get_percentages   - compute % of rare cases per dataset
    split_features_target - convenience X / y split
"""

from .stratification import phi_control, phi, cv_partitions, make_folds
from .resampling import smogn_regress, safe_smogn_regress
from .models import (
    train_random_forest,
    train_extra_trees,
    train_xgboost,
    predict_model,
)
from .data_loader import (
    read_dataset,
    write_dataset,
    get_percentages,
    split_features_target,
    encode_categoricals,
    impute_train,
    impute_test,
)
from .plots import (
    plot_target_distribution,
    plot_scatter_2d,
    plot_scatter_3d,
    plot_prediction_error,
)
from .metrics import utility_f1_score, sera_score
from .validation import evaluate_folds, export_experiment_summaries, evaluate_predictions_from_files

__version__ = "0.1.3"

__all__ = [
    # Phi relevance
    "phi_control",
    "phi",
    # Resampling
    "smogn_regress",
    "safe_smogn_regress",
    # CV partitioning
    "cv_partitions",
    "make_folds",
    # Models
    "train_random_forest",
    "train_extra_trees",
    "train_xgboost",
    "predict_model",
    # Data I/O
    "read_dataset",
    "write_dataset",
    "get_percentages",
    "split_features_target",
    "encode_categoricals",
    # Imputation
    "impute_train",
    "impute_test",
    # Visualization
    "plot_target_distribution",
    "plot_scatter_2d",
    "plot_scatter_3d",
    "plot_prediction_error",
    # Metrics / Validation
    "utility_f1_score",
    "sera_score",
    "evaluate_folds",
    "export_experiment_summaries",
    "evaluate_predictions_from_files",
]
