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

Training compares three regressors using the latest 20% of cleaned records for validation. Preprocessing is fitted only on the training split, and the final v1 is refit on all cleaned training rows. It records the original training file SHA-256 and validation MAE in `mlflow.db`, registers v1 as `@champion`, and exports `models/model.joblib` for the service. The prediction command resolves the champion alias in `mlflow.db`, loads the corresponding tracked artifact from `models/registry/<version>/`, and writes `predictions/holdout_predictions.csv`. The versioned artifact copies allow this project command to work in a fresh checkout even if the original MLflow artifact path is unavailable. Direct MLflow registry loading still requires the original artifact store.

To reproduce the later-data comparison from a v1-only registry, restore the exact original `train.csv` and `later.csv`, then run `python -m src.mp230.retrain` followed by `python -m src.mp230.predict`. The retraining command refuses to run if v2 already exists, to avoid accidentally replacing a completed comparison. It sorts later rows by date, fits v2 on clean train plus the first 70%, and evaluates both versions on the remaining 30%. It registers v2 and promotes it only when v2 MAE is at most 85% of v1 MAE. It records group errors and PSI in `reports/findings.yaml`; PSI uses 10 equal-width bins from the train range, with out-of-range values assigned to end bins and epsilon 1e-6 for empty bins. PSI is also reported for the numeric target; the most-drifted feature is selected among the six numeric inputs.

Do not run initial training again against an existing registry without reviewing model versions and the champion alias.

## Prediction service

Run `uvicorn app.main:app --host 0.0.0.0 --port 8000`, then use `GET /health` or send a JSON body to `POST /predict`:

```json
{"cows":150,"buffaloes":70,"fodder_price_rs":25,"temp_c":30,"vet_visits":3,"feed_kg":1200,"breed_mix":"mixed","village_cluster":"Cluster B"}
```

The response contains `prediction` in litres. Requests with cows above 350, fodder price below 5, missing fields, or extra fields are rejected with status 422. Predictions are logged to stdout as JSON without recording request values. The API loads the exported champion in `models/model.joblib`; refresh this file whenever the champion changes.

Build the image with `docker build -t mp230-api:1.0 .` and run it with `docker run -p 8000:8000 mp230-api:1.0`. The Kubernetes Deployment and Service manifests are under `k8s/`; make the image available to your cluster before applying them. GitHub Actions runs the tests on pushes and pull requests.
