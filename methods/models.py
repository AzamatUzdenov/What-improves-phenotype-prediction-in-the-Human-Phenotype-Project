"""Fit Ridge, logistic regression or gradient boosting. Select on validation data."""


from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluation import metric_values


def candidates(kind, family, seed):
    if family == "linear":
        if kind == "regression":
            return [(Ridge(alpha=alpha), {"alpha": alpha}) for alpha in (0.1, 1.0, 10.0, 100.0)]
        return [
            (LogisticRegression(C=c, max_iter=1000, random_state=seed), {"C": c})
            for c in (0.1, 1.0, 10.0)
        ]
    estimator = HistGradientBoostingRegressor if kind == "regression" else HistGradientBoostingClassifier
    settings = [
        {
            "max_iter": 120, "max_leaf_nodes": leaves, "max_depth": 5,
            "min_samples_leaf": minimum, "l2_regularization": 1.0,
            "early_stopping": False, "random_state": seed,
        }
        for leaves, minimum in ((7, 8), (15, 15))
    ]
    return [(estimator(**setting), setting) for setting in settings]


def make_model(fields, cats, model):
    nominal = [field for field in fields if field in cats]
    numeric = [field for field in fields if field not in cats]
    steps = []
    if numeric:
        steps.append(("numeric", StandardScaler(), numeric))
    if nominal:
        steps.append(("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal))
    return make_pipeline(ColumnTransformer(steps, sparse_threshold=0.0), model)


def values(model, frame, fields, metric):
    features = frame[fields]
    if metric == "roc_auc":
        return model.predict_proba(features)[:, 1]
    return model.predict(features)


def fit_arm(train, val, test, fields, cats, kind, family, metric, seed):
    best = None
    y = val["target"].to_numpy()
    for estimator, setting in candidates(kind, family, seed):
        model = make_model(fields, cats, estimator)
        model.fit(train[fields], train["target"])
        validation = values(model, val, fields, metric)
        score = float(metric_values(y, validation[:, None], metric)[0])
        if best is None or score > best[0]:
            best = (score, model, setting)
    score, model, setting = best
    return values(model, test, fields, metric), {
        "train_n": len(train), "validation_score": score, "settings": setting,
    }
