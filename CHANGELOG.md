# Changelog

All notable changes to this project will be documented in this file.

## [0.1.1] - 2026-06-17
### Fixed
- **Utility F1 Score Parity**: Fixed topological loss tolerances (`loss_args=0.0`) in `utility_f1_score` to strictly match the C-implementation of the `uba` package using the Cherkassky & Ma (2002) noise estimator.
- **Topological Bumps**: Fixed variable initializations and parenthesis limits in `benefcost_lin` for proper bounds processing.
- **Data Loaders**: Fixed target column renaming logic. It now only renames to `y` if `y` is not already present.
- **Validation Pipeline**: Fixed dynamic target column fetching in `evaluate_folds` to prevent crashes when `pd.get_dummies` shifts column ordering.
- **Gitignore**: Added runtime evaluation script (`examples/evaluate_models.py`) to `.gitignore`.

## [0.1.0] - 2026-06-14
### Added
- Initial public release of the `imbreg` library.
- Native Python implementation for utility-based imbalanced regression metrics (Utility Precision, Recall, F1-Score).
- Implementation of SERA (Squared Error Relevance Area) metric.
- Relevance stratification ($\phi$ control) natively translated from R's `UBL`.
- Wrappers for SMOGN (Synthetic Minority Over-Sampling Technique for Regression) and random over/under-sampling techniques.
- Custom model evaluation pipelines with Cross-Validation support, missing value handlers, and early stopping.
