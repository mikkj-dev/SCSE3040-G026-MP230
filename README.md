 # Group G026 — MP230: Village Milk Collection (Guwahati)

- **Group ID:** G026
- **Problem ID:** MP230
- **Faculty:** Amit Soni (Batch 69)

## Team Members
- S24CSEU2587 — TusharPadirVijay
- S24CSEU2045 — IshaanYadav
- S24CSEU2599 — MehulJakhmola (Data Lead)
- S24CSEU2578 — VarunSingh (Model Lead)
- S24CSEU0961 — Navyagupta

## Model training and holdout predictions

Install the pinned dependencies in a Python environment. Restore the original `data/raw/train.csv` using the team's DVC storage (or obtain the exact original from the data lead), then run from the repository root:

```bash
python -m src.mp230.clean
python -m src.mp230.train
python -m src.mp230.predict
python -m pytest tests/test_model.py
```

Training compares three regressors using the latest 20% of cleaned records for validation. Preprocessing is fitted only on the training split, and the final v1 is refit on all cleaned training rows. It records the original training file SHA-256 and validation MAE in `mlflow.db`, registers v1 as `@champion`, and exports `models/model.joblib` for the service. The prediction command loads the registered champion and writes `predictions/holdout_predictions.csv`. Keep MLflow's model artifacts available locally: the database alone does not contain the serialized model.

The later-data retraining and promotion workflow belongs to the monitoring stage; rerun prediction after that workflow changes the champion. Do not run training again against an existing registry without reviewing model versions and the champion alias.
