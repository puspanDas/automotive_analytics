from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier


def train_linear_model(X, y):
    """Trains a simple linear regression model."""
    model = LinearRegression()
    model.fit(X, y)
    r2_score = model.score(X, y)
    return model, r2_score


def train_generic_model(X_train, y_train, algorithm, problem_type, **hyperparams):
    """
    Train a model using the specified algorithm and problem type.

    Args:
        X_train: Training features (numpy array or DataFrame).
        y_train: Training target (numpy array or Series).
        algorithm: One of 'Random Forest', 'Gradient Boosting', 'Linear / Logistic'.
        problem_type: 'regression' or 'classification'.
        **hyperparams: Optional overrides (n_estimators, max_depth).

    Returns:
        Trained sklearn model instance.
    """
    n_estimators = hyperparams.get('n_estimators', 100)
    max_depth = hyperparams.get('max_depth', None)
    random_state = 42

    if algorithm == 'Random Forest':
        if problem_type == 'regression':
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth if max_depth else None,
                random_state=random_state,
                n_jobs=-1,
            )
        else:
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth if max_depth else None,
                random_state=random_state,
                n_jobs=-1,
            )

    elif algorithm == 'Gradient Boosting':
        if problem_type == 'regression':
            model = HistGradientBoostingRegressor(
                max_iter=n_estimators,
                max_depth=max_depth if max_depth else None,
                random_state=random_state,
            )
        else:
            model = HistGradientBoostingClassifier(
                max_iter=n_estimators,
                max_depth=max_depth if max_depth else None,
                random_state=random_state,
            )

    elif algorithm == 'Linear / Logistic':
        if problem_type == 'regression':
            model = LinearRegression()
        else:
            model = LogisticRegression(
                max_iter=1000,
                random_state=random_state,
                n_jobs=-1,
            )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    model.fit(X_train, y_train)
    return model
