from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

try:
    import xgboost as xgb
except ImportError:
    xgb = None


def train_random_forest(X_train, y_train, **kwargs):
    """
    Trains a Random Forest Regressor model.

    Parameters
    ----------
    X_train : array-like of shape (n_samples, n_features)
        The training input samples.
    y_train : array-like of shape (n_samples,)
        The target values (real numbers).
    **kwargs : dict, optional
        Additional keyword arguments to pass to `sklearn.ensemble.RandomForestRegressor`.
        Defaults to `random_state=42` if not provided.

    Returns
    -------
    sklearn.ensemble.RandomForestRegressor
        The fitted Random Forest model.
    """
    if 'random_state' not in kwargs:
        kwargs['random_state'] = 42
        
    rf_model = RandomForestRegressor(**kwargs)
    rf_model.fit(X_train, y_train)
    
    return rf_model


def train_extra_trees(X_train, y_train, **kwargs):
    """
    Trains an Extra Trees Regressor model.

    Parameters
    ----------
    X_train : array-like of shape (n_samples, n_features)
        The training input samples.
    y_train : array-like of shape (n_samples,)
        The target values (real numbers).
    **kwargs : dict, optional
        Additional keyword arguments to pass to `sklearn.ensemble.ExtraTreesRegressor`.
        Defaults to `random_state=42` if not provided.

    Returns
    -------
    sklearn.ensemble.ExtraTreesRegressor
        The fitted Extra Trees model.
    """
    if 'random_state' not in kwargs:
        kwargs['random_state'] = 42
        
    et_model = ExtraTreesRegressor(**kwargs)
    et_model.fit(X_train, y_train)
    
    return et_model


def train_xgboost(X_train, y_train, **kwargs):
    """
    Trains an XGBoost Regressor model.

    Requires the `xgboost` library to be installed in the environment.

    Parameters
    ----------
    X_train : array-like of shape (n_samples, n_features)
        The training input samples.
    y_train : array-like of shape (n_samples,)
        The target values (real numbers).
    **kwargs : dict, optional
        Additional keyword arguments to pass to `xgboost.XGBRegressor`.
        Defaults to `random_state=42` if not provided.

    Returns
    -------
    xgboost.XGBRegressor
        The fitted XGBoost model.

    Raises
    ------
    ImportError
        If the `xgboost` library is not installed.
    """
    if xgb is None:
        raise ImportError("Failed to import 'xgboost'. Make sure to install it using: pip install xgboost")
        
    if 'random_state' not in kwargs:
        kwargs['random_state'] = 42
        
    xgb_model = xgb.XGBRegressor(**kwargs)
    xgb_model.fit(X_train, y_train)
    
    return xgb_model


def predict_model(model, X_test):
    """
    Generates predictions given a trained model and test data.

    Parameters
    ----------
    model : estimator object
        A fitted regressor model (e.g., RandomForest, ExtraTrees, XGBoost).
    X_test : array-like of shape (n_samples, n_features)
        The input samples to predict.

    Returns
    -------
    numpy.ndarray
        The predicted target values.
    """
    return model.predict(X_test)
