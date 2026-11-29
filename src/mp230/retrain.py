"""Measure drift, register v2, and apply the client's promotion rule.

Run once against the existing v1 registry: python -m src.mp230.retrain
PSI uses 10 equal-width bins based on the cleaned training range; values
outside that range fall into the end bins. Empty bins use epsilon=1e-6.
"""
import hashlib
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from .clean import load_params
from .model import NUMERIC, TARGET, features, make_pipeline
from .registry import load_version, snapshot_version


def psi(reference, current, bins=10, epsilon=1e-6):
    reference = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    current = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy()
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("PSI requires non-empty numeric reference and current data")
    low, high = reference.min(), reference.max()
    if low == high:
        edges = np.array([-np.inf, low, np.inf])
    else:
        edges = np.linspace(low, high, bins + 1)
        edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    actual = np.histogram(current, bins=edges)[0] / len(current)
    expected = np.maximum(expected, epsilon)
    actual = np.maximum(actual, epsilon)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def should_promote(mae_v1, mae_v2):
    return mae_v2 <= 0.85 * mae_v1


def verified_raw(path):
    path = Path(path)
    content = path.read_bytes()
    dvc = yaml.safe_load(Path(str(path) + ".dvc").read_text(encoding="utf-8"))
    if hashlib.md5(content).hexdigest() != dvc["outs"][0]["md5"]:
        raise ValueError(f"{path} does not match its DVC fingerprint")
    return hashlib.sha256(content).hexdigest()


def main():
    params = load_params()
    cfg = params["model"]
    sha = verified_raw(params["data"]["raw_train"])
    later_sha = verified_raw(params["data"]["raw_later"])
    train = pd.read_csv(params["data"]["processed_train"])
    later = pd.read_csv(params["data"]["raw_later"]).sort_values("date", kind="stable").reset_index(drop=True)
    split = int(len(later) * 0.7)
    if not 0 < split < len(later):
        raise ValueError("later.csv must produce nonempty training and check portions")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(cfg["experiment_name"])
    client = MlflowClient()
    name = cfg["registered_model_name"]
    existing = client.search_model_versions(f"name='{name}'")
    if any(int(v.version) >= 2 for v in existing):
        raise RuntimeError("Registry already contains version 2; review existing runs before retraining")
    original = client.get_model_version(name, "1")
    if str(client.get_model_version_by_alias(name, "champion").version) != "1":
        raise RuntimeError("Expected v1 champion before the v2 comparison")
    v1_run = client.get_run(original.run_id)
    if v1_run.data.params.get("data_sha256") != sha:
        raise ValueError("Current raw training file differs from v1's recorded SHA-256")
    kind = v1_run.data.params["candidate"]
    v1 = load_version(name, "1")
    drift = {col: psi(train[col], later[col]) for col in NUMERIC}
    target_psi = psi(train[TARGET], later[TARGET])
    predictions = v1.predict(features(later))
    group_mae = {str(group): float(mean_absolute_error(later.loc[index, TARGET], predictions[index]))
                 for group, index in later.groupby("village_cluster").groups.items()}
    worst = max(group_mae, key=group_mae.get)
    check = later.iloc[split:]
    v2_train = pd.concat([train, later.iloc[:split]], ignore_index=True)
    v2 = make_pipeline(kind, cfg["seed"])
    v2.fit(features(v2_train), v2_train[TARGET])
    v1_mae = float(mean_absolute_error(check[TARGET], v1.predict(features(check))))
    v2_mae = float(mean_absolute_error(check[TARGET], v2.predict(features(check))))
    promote = should_promote(v1_mae, v2_mae)
    snapshot_version(name, "1")
    with mlflow.start_run(run_name="v2-later-retraining"):
        mlflow.log_params({"data_sha256": sha, "later_sha256": later_sha, "candidate": kind,
                           "seed": cfg["seed"], "later_train_rows": split, "later_check_rows": len(check)})
        mlflow.log_metrics({"mae_v1_on_check": v1_mae, "mae_v2_on_check": v2_mae})
        info = mlflow.sklearn.log_model(v2, name="model")
        version = mlflow.register_model(info.model_uri, name)
        snapshot_version(name, version.version)
    if promote:
        client.set_registered_model_alias(name, "champion", version.version)
        joblib.dump(v2, "models/model.joblib")
    path = Path("reports/findings.yaml")
    findings = yaml.safe_load(path.read_text(encoding="utf-8"))
    findings["monitoring"] = {"psi": {**drift, TARGET: target_psi},
        "most_drifted_feature": max(drift, key=drift.get), "mae_by_group": group_mae,
        "worst_served_group": worst, "mae_v1_on_check": v1_mae, "mae_v2_on_check": v2_mae,
        "decision": "promote" if promote else "keep"}
    findings["tracking"]["champion_version"] = int(version.version) if promote else 1
    path.write_text(yaml.safe_dump(findings, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"v1 check MAE: {v1_mae:.4f}; v2 check MAE: {v2_mae:.4f}; decision: {'promote' if promote else 'keep'}")
    print(f"Most drifted feature: {max(drift, key=drift.get)}; worst group: {worst}")


if __name__ == "__main__":
    main()
