import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest
from mp230.model import FEATURES, features, make_pipeline


def sample():
    return pd.DataFrame({"cows": [80, 100, 120, 140], "buffaloes": [20, 30, 40, 50],
        "fodder_price_rs": [10, 11, 12, 13], "temp_c": [25, 26, 27, 28],
        "vet_visits": [1, 2, 3, 4], "feed_kg": [100, 120, 140, 160],
        "breed_mix": ["desi", "mixed", "desi", "mixed"],
        "village_cluster": ["Cluster A", "Cluster B", "Cluster A", "Cluster B"],
        "litres_per_day": [100, 150, 200, 250], "record_id": ["a", "b", "c", "d"]})


def test_features_exclude_target_and_identifier():
    assert list(features(sample()).columns) == FEATURES


def test_missing_feature_has_clear_error():
    with pytest.raises(ValueError, match="cows"):
        features(sample().drop(columns="cows"))


@pytest.mark.parametrize("kind", ["ridge", "forest", "boosting"])
def test_pipeline_handles_missing_and_unseen_categories(kind):
    frame = sample()
    model = make_pipeline(kind).fit(features(frame), frame["litres_per_day"])
    other = frame.iloc[:1].copy()
    other.loc[other.index[0], "breed_mix"] = "unseen"
    other.loc[other.index[0], "cows"] = float("nan")
    assert len(model.predict(features(other))) == 1
