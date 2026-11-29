"""Train and register v1 from cleaned data, with a chronological validation split."""
import hashlib
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error
from mlflow.tracking import MlflowClient
from .clean import load_params
from .model import FEATURES, TARGET, features, make_pipeline
from .registry import snapshot_version


def main():
    params = load_params()
    cfg = params["model"]
    raw = Path(params["data"]["raw_train"])
    if not raw.exists():
        raise FileNotFoundError(f"Original training file required for data_sha256: {raw}. Restore it with DVC or obtain it from your data lead.")
    raw_bytes = raw.read_bytes()
    dvc_file = Path(str(raw) + ".dvc")
    expected = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))["outs"][0]["md5"]
    if hashlib.md5(raw_bytes).hexdigest() != expected:
        raise ValueError(f"{raw} does not match the DVC fingerprint; restore the original file")
    sha = hashlib.sha256(raw_bytes).hexdigest()
    df = pd.read_csv(params["data"]["processed_train"]).sort_values("date", kind="stable")
    split = int(len(df) * (1 - cfg["validation_fraction"]))
    if split < 1 or split >= len(df):
        raise ValueError("Training/validation split must have rows on both sides")
    train, valid = df.iloc[:split], df.iloc[split:]
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(cfg["experiment_name"])
    scores = {}
    for kind in cfg["candidates"]:
        with mlflow.start_run(run_name=f"v1-validation-{kind}"):
            pipeline = make_pipeline(kind, cfg["seed"])
            pipeline.fit(features(train), train[TARGET])
            mae = mean_absolute_error(valid[TARGET], pipeline.predict(features(valid)))
            mlflow.log_params({"data_sha256": sha, "candidate": kind, "seed": cfg["seed"], "validation_fraction": cfg["validation_fraction"]})
            mlflow.log_metric("validation_mae", mae)
            scores[kind] = float(mae)
            print(f"{kind}: validation MAE {mae:.4f} litres")
    best = min(scores, key=scores.get)
    with mlflow.start_run(run_name="v1-final") as run:
        pipeline = make_pipeline(best, cfg["seed"])
        pipeline.fit(features(df), df[TARGET])
        mlflow.log_params({"data_sha256": sha, "candidate": best, "seed": cfg["seed"], "training_rows": len(df)})
        mlflow.log_metric("validation_mae", scores[best])
        info = mlflow.sklearn.log_model(pipeline, name="model")
        version = mlflow.register_model(info.model_uri, cfg["registered_model_name"])
        snapshot_version(cfg["registered_model_name"], version.version)
        MlflowClient().set_registered_model_alias(cfg["registered_model_name"], "champion", version.version)
        Path("models").mkdir(exist_ok=True)
        joblib.dump(pipeline, "models/model.joblib")
        path = Path("reports/findings.yaml")
        findings = yaml.safe_load(path.read_text(encoding="utf-8"))
        findings["tracking"] = {"experiment_name": cfg["experiment_name"], "best_run_id": run.info.run_id,
                                "registered_model_name": cfg["registered_model_name"], "champion_version": int(version.version)}
        path.write_text(yaml.safe_dump(findings, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"Registered {cfg['registered_model_name']} version {version.version} as champion")


if __name__ == "__main__":
    main()
