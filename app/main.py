"""HTTP interface for the milk-collection champion model."""
import json
import logging
from functools import lru_cache
from pathlib import Path
import sys

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({"level": record.levelname, "event": record.getMessage()})


logger = logging.getLogger("mp230.prediction")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
logger.propagate = False


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    cows: float = Field(..., le=350)
    buffaloes: float
    fodder_price_rs: float = Field(..., ge=5)
    temp_c: float
    vet_visits: float
    feed_kg: float
    breed_mix: str
    village_cluster: str


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(MODEL_PATH)


app = FastAPI(title="MP230 Milk Collection API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    row = pd.DataFrame([request.model_dump()])
    prediction = float(get_model().predict(row)[0])
    logger.info("prediction_completed")
    return {"prediction": prediction}
