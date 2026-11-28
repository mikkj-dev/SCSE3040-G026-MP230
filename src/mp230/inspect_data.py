import pandas as pd
import numpy as np

def inspect():
    train = pd.read_csv("data/raw/train.csv")
    later = pd.read_csv("data/raw/later.csv")
    holdout = pd.read_csv("data/raw/holdout_features.csv")

    print(f"Train shape: {train.shape}")

    # 1. Leaking column (present in train, missing in holdout_features)
    extra_cols = [c for c in train.columns if c not in holdout.columns and c != "litres_per_day"]
    print("\n--- 1. LEAKING COLUMN ---")
    print("Extra columns not in holdout:", extra_cols)
    for c in extra_cols:
        if pd.api.types.is_numeric_dtype(train[c]):
            print(f"Correlation of {c} with target:", train[c].corr(train["litres_per_day"]))

    # 2. Duplicate rows
    print("\n--- 2. DUPLICATE ROWS ---")
    print("Exact duplicate rows (extra copies):", int(train.duplicated().sum()))
    if "record_id" in train.columns:
        print("Duplicate record_ids:", int(train["record_id"].duplicated().sum()))

    # 3. Unit mixup (compare numeric stats grouped by village_cluster)
    print("\n--- 3. UNIT MIXUP (by village_cluster) ---")
    num_cols = ["cows", "buffaloes", "fodder_price_rs", "temp_c", "vet_visits", "feed_kg"]
    for col in num_cols:
        if col in train.columns:
            print(f"\nColumn: {col}")
            print(train.groupby("village_cluster")[col].agg(["min", "mean", "median", "max"]))

    # 4. Sentinel value (impossible repeated numbers)
    print("\n--- 4. SENTINEL VALUE ---")
    for col in num_cols:
        if col in train.columns:
            vc = train[col].value_counts()
            suspects = vc[(vc.index < 0) | (vc.index.isin([999, 9999, -999, -9999]))]
            if not suspects.empty:
                print(f"{col} suspicious values:\n{suspects}")

    # 5. Stuck sensor (sorted by date, longest consecutive identical reading)
    print("\n--- 5. STUCK SENSOR ---")
    train_sorted = train.sort_values("date").reset_index(drop=True)
    for col in num_cols:
        if col in train_sorted.columns:
            s = train_sorted[col]
            streak_id = (s != s.shift()).cumsum()
            streaks = train_sorted.groupby(streak_id).agg(
                val=(col, "first"),
                count=(col, "size"),
                start_date=("date", "first"),
                end_date=("date", "last"),
            )
            longest = streaks.sort_values("count", ascending=False).iloc[0]
            if longest["count"] >= 10:
                print(f"{col}: value={longest['val']}, rows={longest['count']}, {longest['start_date']} to {longest['end_date']}")

    # 6. Target typos (10x too big)
    print("\n--- 6. TARGET TYPOS ---")
    target_sorted = train["litres_per_day"].sort_values(ascending=False)
    print("Top 15 target values:\n", target_sorted.head(15).to_string())
    print("95th percentile:", train["litres_per_day"].quantile(0.95))

    # 7. Spelling variants (text columns vs later.csv)
    print("\n--- 7. SPELLING VARIANTS ---")
    for col in ["breed_mix", "village_cluster"]:
        if col in train.columns:
            print(f"\nTrain {col} value_counts:\n{train[col].value_counts(dropna=False)}")
            print(f"Clean later.csv {col} unique:", sorted(later[col].dropna().unique().tolist()))

if __name__ == "__main__":
    inspect()
