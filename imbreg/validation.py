import os
from .data_loader import read_dataset
from .models import train_random_forest, train_extra_trees, train_xgboost, predict_model
from .metrics import utility_f1_score, sera_score
from .stratification import phi_control, phi
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score

def get_fold_paths(output_dir, dataset, rep, fold, use_imputation=False, use_smogn=False):
    """
    Builds the file paths for train and test folds based on the project's naming conventions.

    Parameters
    ----------
    output_dir : str
        The base directory containing the dataset folders.
    dataset : str
        The name of the dataset.
    rep : int
        The repetition number.
    fold : int
        The fold number within the repetition.
    use_imputation : bool, default=False
        If True, the path looks for the '-imp' suffix indicating imputed data.
    use_smogn : bool, default=False
        If True, the path looks for the 'X' suffix marking SMOGN-oversampled training data.

    Returns
    -------
    tuple of str
        A tuple containing (train_path, test_path) for the specified fold constraints.
    """
    imp_str = "-imp" if use_imputation else ""
    # If using SMOGN, the repetition file has an 'X' suffix for the training set
    rep_str_tra = f"{rep}X" if use_smogn else f"{rep}"
    
    # Base names without extension
    tra_base = f"{dataset}{imp_str}-{rep_str_tra}-{fold}tra"
    tst_base_x = f"{dataset}{imp_str}-{rep_str_tra}-{fold}tst"
    tst_base_norm = f"{dataset}{imp_str}-{rep}-{fold}tst"
    
    # Helper to find file across formats
    def find_file(base_name):
        for ext in [".dat", ".csv", ".arff"]:
            candidate1 = os.path.join(output_dir, dataset, base_name + ext)
            if os.path.exists(candidate1):
                return candidate1
            candidate2 = os.path.join(output_dir, base_name + ext)
            if os.path.exists(candidate2):
                return candidate2
        # Fallback to .dat if nothing found to allow downstream error handling
        return os.path.join(output_dir, dataset, base_name + ".dat")

    tra_path = find_file(tra_base)
    tst_path_x = find_file(tst_base_x)
    tst_path_norm = find_file(tst_base_norm)
    
    # Test path resolution logic
    tst_path = tst_path_x if os.path.exists(tst_path_x) else tst_path_norm
    
    return tra_path, tst_path

def export_experiment_summaries(dataset_results, output_dir, dataset_name, write_csv=True, write_txt=True, use_imputation=None, flat_output=False):
    """
    Exports the collected experimental results (averages across folds) to CSV and TXT files.
    
    Parameters
    ----------
    dataset_results : list of dict or dict
        A list of dictionaries containing the averaged metrics per model and configuration
        (Expected keys: 'Model', 'Type', 'F1', 'SERA', 'R2', 'MAE', 'MSE', 'MAPE'),
        or a dictionary of fold metric lists.
    output_dir : str or Path
        The output directory where the dataset folder is located.
    dataset_name : str
        The name of the dataset. The files will use this name.
    write_csv : bool, default=True
        Whether to generate the summary CSV file.
    write_txt : bool, default=True
        Whether to generate the formatted summary TXT file.
    use_imputation : bool or None, default=None
        If provided, adds a note to the TXT and a column to the CSV indicating if imputation was used.
    flat_output : bool, default=False
        If True, writes directly to output_dir without creating a dataset_name subdirectory.
    """
    if not dataset_results:
        print(f"WARNING: No results to export for {dataset_name}.")
        return

    import pandas as pd
    import numpy as np
    from pathlib import Path
    
    if flat_output:
        ds_path = Path(output_dir)
    else:
        ds_path = Path(output_dir) / dataset_name
        
    ds_path.mkdir(parents=True, exist_ok=True)
    
    if isinstance(dataset_results, dict):
        rows = []
        for k, vals in dataset_results.items():
            if isinstance(vals, list) and vals:
                rows.append({"Metric": k, "Mean": float(np.mean(vals)), "Std": float(np.std(vals))})
        df_res = pd.DataFrame(rows) if rows else pd.DataFrame([dataset_results])
    else:
        df_res = pd.DataFrame(dataset_results)
    
    if use_imputation is not None and "Imputation" not in df_res.columns:
        insert_idx = 2 if len(df_res.columns) >= 2 else len(df_res.columns)
        df_res.insert(insert_idx, "Imputation", use_imputation)
        
    csv_path = ds_path / f"summary_{dataset_name}.csv"
    txt_path = ds_path / f"summary_{dataset_name}.txt"
    
    generated_files = []
    
    if write_csv:
        df_res.to_csv(csv_path, index=False)
        generated_files.append(csv_path.name)
        
        # Save to a global file in output_dir
        global_csv_path = Path(output_dir) / "global_summary.csv"
        df_global = df_res.copy()
        df_global.insert(0, "Dataset", dataset_name)
        header = not global_csv_path.exists()
        df_global.to_csv(global_csv_path, mode='a', index=False, header=header)
    if write_txt:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"=== SUMMARY RESULTS FOR DATASET: {dataset_name.upper()} ===\n")
            if use_imputation is not None:
                f.write(f"Requires Data Imputation: {'Yes' if use_imputation else 'No'}\n")
            f.write("\n")
            
            if "Model" in df_res.columns and "Type" in df_res.columns:
                # Group by model to print side-by-side
                models = df_res["Model"].unique()
                for model_type in models:
                    df_model = df_res[df_res["Model"] == model_type]
                    if df_model.empty or len(df_model) < 2:
                        continue
                        
                    b_rows = df_model[df_model["Type"] == "Base"]
                    s_rows = df_model[df_model["Type"] == "SMOGN"]
                    if b_rows.empty or s_rows.empty:
                        continue
                    b = b_rows.iloc[0]
                    s = s_rows.iloc[0]
                    
                    f.write(f"======== MODEL: {model_type} ========\n")
                    f.write(f"        {'BASE':>10} | {'SMOGN':>10} | {'DIFFERENCE':>12}\n")
                    for m in ["F1", "SERA", "R2", "MAE", "MSE", "MAPE"]:
                        if m in b and m in s:
                            f.write(f" {m+':':<6} {b[m]:10.4f} | {s[m]:10.4f} | {(s[m] - b[m]):+12.4f}\n")
                    f.write("-" * 54 + "\n\n")
            else:
                f.write(df_res.to_string(index=False) + "\n\n")
                
        generated_files.append(txt_path.name)
        
    if write_csv or write_txt:
        files_str = " and ".join(generated_files)
        print(f"\nOK: Generated external summary files: {files_str} in {ds_path}")

def evaluate_folds(output_dir, dataset, model_type='rf', n_reps=1, n_folds=10, 
                   use_imputation=False, use_smogn=False, target_col="y", 
                   thr_rel=0.8, phi_method="extremes", **model_kwargs):
    """
    Executes the cross-validation pipeline by loading pre-generated KEEL folds.

    Parameters
    ----------
    output_dir : str
        Base directory containing dataset folders (e.g., "Output").
    dataset : str
        Dataset name (e.g., "abalone").
    model_type : {'rf', 'et', 'xgb'}, default='rf'
        The type of regressor to train. 'rf' for Random Forest, 'et' for Extra Trees,
        'xgb' for XGBoost.
    n_reps : int, default=1
        Number of cross-validation repetitions representing independent splits.
    n_folds : int, default=10
        Number of folds per repetition.
    use_imputation : bool, default=False
        If True, loads datasets with the '-imp-' suffix.
    use_smogn : bool, default=False
        If True, loads training partitions with the 'X' representation for oversampled cases.
    target_col : str, default='y'
        The name of the target variable column.
    thr_rel : float, default=0.8
        The relevance threshold [0, 1] to calculate precision/recall/F1 metrics.
    phi_method : str, default='extremes'
        The method used by `phi_control` to generate the Hermite splines.
    **model_kwargs : dict, optional
        Additional arguments passed directly to the regressor constructor (e.g., n_estimators).

    Returns
    -------
    dict
        A dictionary containing lists of metric scores across all computed folds:
        {'f1_score': [...], 'sera': [...], 'mae': [...], 'mse': [...], 'mape': [...], 'r2': [...]}.
    """
    results = {
        "f1_score": [],
        "sera": [],
        "mae": [],
        "mse": [],
        "mape": [],
        "r2": []
    }
    
    print(f"--- Evaluating {dataset} ---")
    print(f"Model: {model_type.upper()} | Imputation: {use_imputation} | SMOGN: {use_smogn}")
    
    for rep in range(1, n_reps + 1):
        for fold in range(1, n_folds + 1):
            curr_use_imputation = use_imputation
            tra_path, tst_path = get_fold_paths(output_dir, dataset, rep, fold, curr_use_imputation, use_smogn)
            
            if not os.path.exists(tra_path) or not os.path.exists(tst_path):
                print(f"WARNING: Missing files for Fold {fold} Rep {rep}")
                print(f"   Searched for: {tra_path}")
                continue
                
            # 1. Load data
            df_train = read_dataset(tra_path)
            
            # AUTOMATIC IMPUTATION FALLBACK (Tutor Requirement)
            # Most algorithms fail with NaNs. If missing values are found and we aren't using the -imp
            # files, we automatically try to locate the -imp versions.
            if df_train.isna().any().any() and not curr_use_imputation:
                print(f"WARNING: Missing values detected in {dataset} Fold {fold}. Algorithms require imputed data.")
                print(f"   -> Automatically searching for '-imp' files...")
                
                tra_path_imp, tst_path_imp = get_fold_paths(output_dir, dataset, rep, fold, use_imputation=True, use_smogn=use_smogn)
                
                if os.path.exists(tra_path_imp) and os.path.exists(tst_path_imp):
                    tra_path, tst_path = tra_path_imp, tst_path_imp
                    df_train = read_dataset(tra_path)
                    curr_use_imputation = True
                    print(f"   -> OK: Successfully pivoted to imputed files.")
                else:
                    print(f"   -> ERROR: Imputed files (-imp) not found! Model will likely fail during training.")

            df_test = read_dataset(tst_path)
            
            import pandas as pd
            import numpy as np

            # 2. Separate Predictors (X) and Target (y)
            X_train = df_train.drop(columns=[target_col])
            y_train = df_train[target_col].astype(float)
            X_test = df_test.drop(columns=[target_col])
            y_test = df_test[target_col].astype(float)
            
            # FINAL SAFETY CLEANING (MANDATORY)
            X_train = X_train.replace('<null>', np.nan)
            X_test  = X_test.replace('<null>', np.nan)
                        
            # Force numeric conversion
            X_train = X_train.apply(pd.to_numeric, errors='coerce')
            X_test  = X_test.apply(pd.to_numeric, errors='coerce')
           
            if curr_use_imputation:
                # Imputed case: fill remaining NaNs
                medians = X_train.median()
                X_train = X_train.fillna(medians)
                X_test  = X_test.fillna(medians)
            else:
                # Baseline: drop incomplete rows
                mask = ~X_train.isna().any(axis=1)
                X_train = X_train.loc[mask]
                y_train = y_train.loc[mask]
                
                mask_test = ~X_test.isna().any(axis=1)
                X_test = X_test.loc[mask_test]
                y_test = y_test.loc[mask_test]
            
            # CONVERT TO NUMPY ARRAYS (ONLY HERE)
            X_train = X_train.values
            X_test  = X_test.values
            y_train = y_train.values
            y_test  = y_test.values
            
            # 3. Calculate relevance curve (phi_ctrl)
            # IMPORTANT: We MUST NOT compute phi_ctrl against the SMOGN dataset. 
            # Doing so would skew the extreme values as SMOGN has already oversampled them. 
            # We must consistently fetch the unaltered baseline dataset to establish true relevance rules.
            tra_path_orig, _ = get_fold_paths(output_dir, dataset, rep, fold, curr_use_imputation, use_smogn=False)
            df_train_orig = read_dataset(tra_path_orig)
            
            y_col_orig = target_col if target_col in df_train_orig.columns else df_train_orig.columns[-1]
            y_train_orig = df_train_orig[y_col_orig].to_numpy().astype(float)
            
            phi_ctrl = phi_control(y_train_orig, method=phi_method)
            
            # 4. Train the model
            if model_type == 'rf':
                model = train_random_forest(X_train, y_train, **model_kwargs)
            elif model_type == 'et':
                model = train_extra_trees(X_train, y_train, **model_kwargs)
            elif model_type == 'xgb':
                model = train_xgboost(X_train, y_train, **model_kwargs)
            else:
                raise ValueError("model_type must be 'rf', 'et' or 'xgb'")
                
            # 5. Make predictions
            y_pred = predict_model(model, X_test)
            y_test = np.asarray(y_test, dtype=float).ravel() #cambio addcode
            y_pred = np.asarray(y_pred, dtype=float).ravel() #cambio addcode
            
            # 6. Calculate Utility F1-Score and SERA
            # Uses true targets, predicted targets, and relevance control with custom threshold
            metrics_res = utility_f1_score(y_test, y_pred, phi_ctrl, thr_rel=thr_rel)
            f1 = metrics_res["f1_score"]
            prec = metrics_res["precision"]
            rec = metrics_res["recall"]
            
            # Compute point-wise relevance mapping for actual test targets needed for SERA
            phi_test = phi(y_test, phi_ctrl)
            sera = sera_score(y_test, y_pred, phi_test)
            
            # Additional standard regression metrics
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            mape = mean_absolute_percentage_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results["f1_score"].append(f1)
            results["sera"].append(sera)
            results["mae"].append(mae)
            results["mse"].append(mse)
            results["mape"].append(mape)
            results["r2"].append(r2)
            
            print(f"Rep {rep} - Fold {fold}: F1 Util={f1:.4f} | SERA={sera:.4f} | R2={r2:.4f} | MAE={mae:.4f}")
            
    if not results["f1_score"]:
        return results
        
    f1_mean, sera_mean, r2_mean = np.mean(results["f1_score"]), np.mean(results["sera"]), np.mean(results["r2"])
    print(f"\nOK: Result ({len(results['f1_score'])} folds): F1={f1_mean:.4f} | SERA={sera_mean:.4f} | R2={r2_mean:.4f}\n")
    
    return results


def evaluate_predictions_from_files(y_true_path, y_pred_path, y_total_path=None, thr_rel=0.8, tloss=0.01, output_summary_path="metricas_resultado_externo.txt"):
    """
    Reads predictions and ground truth from external files and computes all performance
    metrics (F1, SERA, R2, MAE, MSE, MAPE) without running the internal ML algorithms.
    
    Parameters
    ----------
    y_true_path : str
        Path to the file containing the ground truth (1 column).
    y_pred_path : str
        Path to the file containing the model's predictions (1 column).
    y_total_path : str, optional
        Path to the file containing the full dataset distribution for accurate relevance 
        calculation. If None, computes relevance based strictly on y_true.
    thr_rel : float, default=0.8
        The relevance threshold for the utility F1-Score calculation.
    tloss : float, default=0.01
        The step density for SERA curve numeric integration.
    output_summary_path : str, optional
        Path to write the performance report TXT, or None to skip writing to disk.

    Returns
    -------
    dict
        Dictionary containing 'f1_score', 'sera', 'mse', 'mae', 'mape', and 'r2'.
    """
    import pandas as pd
    
    def _load_single_column(filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        df = pd.read_csv(filepath, header=None)
        if isinstance(df.iloc[0, 0], str):
            df = pd.read_csv(filepath, header=0)
        return df.iloc[:, 0].values.astype(float)

    try:
        y_pred = _load_single_column(y_pred_path)
        y_true = _load_single_column(y_true_path)
    except Exception as e:
        print(f"ERROR: Error loading evaluation files: {e}")
        return None
        
    if len(y_pred) != len(y_true):
        print(f"ERROR: Predictions length ({len(y_pred)}) mismatches actuals ({len(y_true)}).")
        return None

    # Load total distribution or fallback to true subset
    if y_total_path and os.path.exists(y_total_path):
        y_total = _load_single_column(y_total_path)
        pc = phi_control(y_total, method="extremes")
    else:
        # Fallback if no total file is given
        pc = phi_control(y_true, method="extremes")

    phi_y_true = phi(y_true, pc)

    # Compute metrics
    f1_res = utility_f1_score(y_true, y_pred, pc, thr_rel=thr_rel, beta=1.0)
    f1 = f1_res["f1_score"]
    sera = sera_score(y_true, y_pred, phi_y_true, tloss=tloss)
    
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    results = {
        "f1_score": f1,
        "sera": sera,
        "mse": mse,
        "mae": mae,
        "mape": mape,
        "r2": r2
    }
    
    # Write output to disk if requested
    if output_summary_path:
        with open(output_summary_path, "w", encoding="utf-8") as f:
            f.write("EXTERNAL MODEL PREDICTIONS RESULTS\n")
            f.write("=" * 40 + "\n")
            f.write(f" Files Used:\n")
            f.write(f"  - Ground Truth: {y_true_path}\n")
            f.write(f"  - Predictions:  {y_pred_path}\n")
            if y_total_path and os.path.exists(y_total_path):
                f.write(f"  - Full Dist.:   {y_total_path}\n")
            else:
                f.write(f"  - Full Dist.:   NOT PROVIDED (Relevance extracted from Ground Truth)\n")
            f.write("-" * 40 + "\n")
            f.write(f" F1 Score (Utility): {f1:.6f}\n")
            f.write(f" SERA Score:         {sera:.6f}\n")
            f.write(f" MSE:                {mse:.6f}\n")
            f.write(f" MAE:                {mae:.6f}\n")
            f.write(f" MAPE:               {mape:.6f}\n")
            f.write(f" R²:                 {r2:.6f}\n")
            f.write("=" * 40 + "\n")
            
    return results
