"""Leakage-safe features and candidate regression pipelines."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["cows", "buffaloes", "fodder_price_rs", "temp_c", "vet_visits", "feed_kg"]
CATEGORICAL = ["breed_mix", "village_cluster"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "litres_per_day"


def features(frame):
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    return frame.loc[:, FEATURES].copy()


def make_pipeline(kind, seed=42):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])
    preprocess = ColumnTransformer([("numeric", numeric, NUMERIC),
                                    ("categorical", categorical, CATEGORICAL)], sparse_threshold=0)
    models = {
        "ridge": Ridge(alpha=1.0),
        "forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        "boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=seed),
    }
    if kind not in models:
        raise ValueError(f"Unknown model: {kind}")
    return Pipeline([("preprocess", preprocess), ("regressor", models[kind])])
