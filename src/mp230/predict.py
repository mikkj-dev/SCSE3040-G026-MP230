"""Produce the requested holdout CSV using the registered champion."""
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd
from .clean import load_params
from .model import features
from .registry import load_champion


def main():
    params = load_params()
    holdout = pd.read_csv(params["data"]["raw_holdout"])
    if "record_id" not in holdout or holdout["record_id"].isna().any() or holdout["record_id"].duplicated().any():
        raise ValueError("Holdout record_id must be present, non-null and unique")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    name = params["model"]["registered_model_name"]
    model = load_champion(name)
    predictions = model.predict(features(holdout))
    output = Path("predictions/holdout_predictions.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record_id": holdout["record_id"], "prediction": predictions}).to_csv(output, index=False)
    print(f"Wrote {len(holdout)} predictions to {output}")


if __name__ == "__main__":
    main()
