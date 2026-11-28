import os
import yaml
import pandas as pd
import numpy as np


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def clean_dataframe(df: pd.DataFrame, params: dict, is_train: bool = True) -> pd.DataFrame:
    df = df.copy()
    cfg = params["cleaning"]

    # 1. Fix spelling variants in breed_mix
    breed_map = {
        "cro": "crossbred",
        "crossbred": "crossbred",
        "mix": "mixed",
        "mixed": "mixed",
        "des": "desi",
        "desi": "desi",
    }
    df["breed_mix"] = (
        df["breed_mix"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.rstrip(".")
        .map(breed_map)
    )

    # 2. Fix unit mixup (Cluster A feed_kg recorded in grams instead of kg)
    mask_unit = df["village_cluster"] == cfg["unit_mixup_group"]
    df.loc[mask_unit, cfg["unit_mixup_col"]] = (
        df.loc[mask_unit, cfg["unit_mixup_col"]] / cfg["unit_mixup_factor"]
    )

    if is_train:
        # 3. Fix stuck sensor (fodder_price_rs stuck from 2026-04-23 to 2026-05-08)
        stuck_col = cfg["stuck_sensor_col"]
        stuck_mask = (df["date"] >= cfg["stuck_start"]) & (df["date"] <= cfg["stuck_end"])
        valid_median = df.loc[~stuck_mask, stuck_col].median()
        df.loc[stuck_mask, stuck_col] = valid_median

        # 4. Fix target typos (12 rows where litres_per_day was typed 10x too big)
        typo_mask = df["litres_per_day"] > cfg["target_typo_threshold"]
        df.loc[typo_mask, "litres_per_day"] = (
            df.loc[typo_mask, "litres_per_day"] / cfg["target_typo_factor"]
        )

    return df


def run_cleaning():
    params = load_params()
    train_df = pd.read_csv(params["data"]["raw_train"])

    # Quick sanity check for any subtle sentinel values across numeric columns
    for col in ["cows", "buffaloes", "fodder_price_rs", "temp_c", "vet_visits", "feed_kg"]:
        top_val, top_cnt = train_df[col].value_counts().index[0], train_df[col].value_counts().iloc[0]
        if col != "fodder_price_rs" and top_cnt > 30:
            print(f"Check sentinel candidate in {col}: value={top_val}, count={top_cnt}")

    cleaned = clean_dataframe(train_df, params, is_train=True)
    os.makedirs(os.path.dirname(params["data"]["processed_train"]), exist_ok=True)
    cleaned.to_csv(params["data"]["processed_train"], index=False)
    print(f"Saved cleaned dataset to {params['data']['processed_train']} with shape {cleaned.shape}")
    print("Clean breed_mix levels:", sorted(cleaned["breed_mix"].unique().tolist()))
    print("Max target after fix:", cleaned["litres_per_day"].max())
    print("Cluster A feed_kg mean after fix:", round(cleaned.loc[cleaned["village_cluster"] == "Cluster A", "feed_kg"].mean(), 2))


if __name__ == "__main__":
    run_cleaning()
