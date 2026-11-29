"""Keep registered MLflow model artifacts usable from another checkout."""
from pathlib import Path
import shutil
import mlflow.artifacts
import mlflow.sklearn
from mlflow.tracking import MlflowClient


def snapshot_version(name, version):
    """Copy the MLflow model directory into the tracked, versioned registry cache."""
    target = Path("models/registry") / str(version)
    if target.exists():
        return target
    source = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}"))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)
    return target


def load_version(name, version):
    local = Path("models/registry") / str(version)
    if local.is_dir():
        return mlflow.sklearn.load_model(str(local))
    return mlflow.sklearn.load_model(f"models:/{name}/{version}")


def load_champion(name):
    version = MlflowClient().get_model_version_by_alias(name, "champion").version
    return load_version(name, version)
