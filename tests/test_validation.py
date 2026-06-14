import os
import tempfile
import pandas as pd
import numpy as np
import pytest
from imbreg.validation import get_fold_paths, evaluate_predictions_from_files, export_experiment_summaries, evaluate_folds

def test_get_fold_paths():
    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_name = "testds"
        ds_dir = os.path.join(tmpdir, dataset_name)
        os.makedirs(ds_dir)
        
        tra_file = os.path.join(ds_dir, "testds-1-1tra.dat")
        tst_file = os.path.join(ds_dir, "testds-1-1tst.dat")
        
        with open(tra_file, 'w') as f: f.write("dummy")
        with open(tst_file, 'w') as f: f.write("dummy")
        
        tra, tst = get_fold_paths(tmpdir, dataset_name, rep=1, fold=1, use_imputation=False, use_smogn=False)
        assert tra == tra_file
        assert tst == tst_file
        
        tra_smogn = os.path.join(ds_dir, "testds-1X-1tra.dat")
        with open(tra_smogn, 'w') as f: f.write("dummy")
        
        tra_s, tst_s = get_fold_paths(tmpdir, dataset_name, rep=1, fold=1, use_imputation=False, use_smogn=True)
        assert tra_s == tra_smogn
        assert tst_s == os.path.join(ds_dir, "testds-1X-1tst.dat") or tst_s == tst_file

def test_evaluate_predictions_from_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        y_true_path = os.path.join(tmpdir, "y_true.csv")
        y_pred_path = os.path.join(tmpdir, "y_pred.csv")
        
        pd.DataFrame([10, 20, 30, 40, 50]).to_csv(y_true_path, index=False, header=False)
        pd.DataFrame([11, 19, 31, 39, 55]).to_csv(y_pred_path, index=False, header=False)
        
        res = evaluate_predictions_from_files(y_true_path, y_pred_path, output_summary_path=None)
        
        assert res is not None
        assert "f1_score" in res
        assert "sera" in res
        assert res["mae"] > 0
        assert res["mse"] > 0

def test_export_experiment_summaries(capfd, monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_name = "test_export"
        ds_dir = os.path.join(tmpdir, dataset_name)
        
        export_experiment_summaries([], tmpdir, dataset_name)
        out, err = capfd.readouterr()
        
        results = [
            {"Model": "rf", "Type": "Base", "F1": 0.5, "SERA": 0.4, "R2": 0.8, "MAE": 0.1, "MSE": 0.01, "MAPE": 0.2},
            {"Model": "rf", "Type": "SMOGN", "F1": 0.6, "SERA": 0.5, "R2": 0.85, "MAE": 0.08, "MSE": 0.008, "MAPE": 0.15}
        ]
        
        monkeypatch.setattr("builtins.print", lambda *args, **kwargs: None)
        export_experiment_summaries(results, tmpdir, dataset_name, write_csv=True, write_txt=True, use_imputation=True)
        
        assert os.path.exists(os.path.join(ds_dir, f"summary_{dataset_name}.csv"))
        assert os.path.exists(os.path.join(ds_dir, f"summary_{dataset_name}.txt"))
        assert os.path.exists(os.path.join(tmpdir, "global_summary.csv"))
        
        with open(os.path.join(ds_dir, f"summary_{dataset_name}.txt"), "r", encoding="utf-8") as f:
            content = f.read()
            assert "Requires Data Imputation: Yes" in content
            assert "rf" in content

def test_evaluate_folds_missing_files(monkeypatch):
    monkeypatch.setattr("builtins.print", lambda *args, **kwargs: None)
    with tempfile.TemporaryDirectory() as tmpdir:
        res = evaluate_folds(tmpdir, "missing_ds", n_reps=1, n_folds=1)
        assert res["f1_score"] == []

def test_evaluate_folds_execution(monkeypatch):
    monkeypatch.setattr("builtins.print", lambda *args, **kwargs: None)
    with tempfile.TemporaryDirectory() as tmpdir:
        ds_name = "test_eval"
        ds_dir = os.path.join(tmpdir, ds_name)
        os.makedirs(ds_dir)
        
        # Save as .csv so that pd.read_csv parses headers correctly
        tra_file = os.path.join(ds_dir, f"{ds_name}-1-1tra.csv")
        tst_file = os.path.join(ds_dir, f"{ds_name}-1-1tst.csv")
        
        df_tra = pd.DataFrame({"x1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "x2": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1], "y": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]})
        df_tst = pd.DataFrame({"x1": [1.5, 2.5], "x2": [9.5, 8.5], "y": [3, 5]})
        
        df_tra.to_csv(tra_file, index=False)
        df_tst.to_csv(tst_file, index=False)
        
        res_rf = evaluate_folds(tmpdir, ds_name, model_type='rf', n_reps=1, n_folds=1, n_estimators=5, random_state=42)
        assert len(res_rf["f1_score"]) == 1
        
        res_xgb = evaluate_folds(tmpdir, ds_name, model_type='xgb', n_reps=1, n_folds=1, n_estimators=5, random_state=42)
        assert len(res_xgb["f1_score"]) == 1
        res_et = evaluate_folds(tmpdir, ds_name, model_type='et', n_reps=1, n_folds=1, n_estimators=5, random_state=42)
        assert len(res_et["f1_score"]) == 1
        
        with pytest.raises(ValueError):
            evaluate_folds(tmpdir, ds_name, model_type='invalid', n_reps=1, n_folds=1)
            
        tra_file_imp = os.path.join(ds_dir, f"{ds_name}-imp-1-1tra.csv")
        tst_file_imp = os.path.join(ds_dir, f"{ds_name}-imp-1-1tst.csv")
        
        df_tra_nan = df_tra.copy()
        df_tra_nan.loc[0, "x1"] = np.nan
        df_tra_nan.to_csv(tra_file, index=False)
        
        df_tra.to_csv(tra_file_imp, index=False)
        df_tst.to_csv(tst_file_imp, index=False)
        
        res_rf_imp = evaluate_folds(tmpdir, ds_name, model_type='rf', n_reps=1, n_folds=1, n_estimators=5, random_state=42)
        assert len(res_rf_imp["f1_score"]) == 1
        
        os.remove(tra_file_imp)
        res_rf_imp_missing = evaluate_folds(tmpdir, ds_name, model_type='rf', n_reps=1, n_folds=1, n_estimators=5, random_state=42)
        assert len(res_rf_imp_missing["f1_score"]) == 1

def test_evaluate_predictions_from_files_edge_cases(monkeypatch):
    monkeypatch.setattr("builtins.print", lambda *args, **kwargs: None)
    with tempfile.TemporaryDirectory() as tmpdir:
        y_true_path = os.path.join(tmpdir, "y_true.csv")
        y_pred_path = os.path.join(tmpdir, "y_pred.csv")
        y_total_path = os.path.join(tmpdir, "y_total.csv")
        summary_path = os.path.join(tmpdir, "summary.txt")
        
        assert evaluate_predictions_from_files("missing.csv", y_pred_path) is None
        
        pd.DataFrame([10, 20]).to_csv(y_true_path, index=False, header=False)
        pd.DataFrame([11, 19, 31]).to_csv(y_pred_path, index=False, header=False)
        assert evaluate_predictions_from_files(y_true_path, y_pred_path) is None
        
        pd.DataFrame({"val": [10, 20, 30]}).to_csv(y_true_path, index=False)
        pd.DataFrame({"val": [11, 19, 31]}).to_csv(y_pred_path, index=False)
        
        pd.DataFrame([10, 20, 30, 40, 50]).to_csv(y_total_path, index=False, header=False)
        
        res = evaluate_predictions_from_files(y_true_path, y_pred_path, y_total_path=y_total_path, output_summary_path=summary_path)
        assert res is not None
        assert os.path.exists(summary_path)
        with open(summary_path, "r", encoding="utf-8") as f:
            assert "Full Dist." in f.read()
