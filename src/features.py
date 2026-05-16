"""Feature engineering."""
import numpy as np
import pandas as pd

from . import config

# never feed these to the model (leak the target or training-only artefacts)
LEAK_COLS = set(config.TARGET_COLS) | {"date_time", "ipw", "pos_ipw"}


def _within_search(df, cols):
    g = df.groupby("srch_id")
    for c in cols:
        df[f"{c}_rank"] = g[c].rank(pct=True)
        mean = g[c].transform("mean")
        std = g[c].transform("std")
        df[f"{c}_z"] = (df[c] - mean) / std.replace(0, np.nan)
    return df


def add_features(df):
    df = df.copy()

    dt = pd.to_datetime(df["date_time"])
    df["month"] = dt.dt.month
    df["dow"] = dt.dt.dayofweek
    df["hour"] = dt.dt.hour

    df["price_usd_log"] = np.log1p(df["price_usd"].clip(lower=0))
    df["price_vs_hist"] = df["price_usd_log"] - df["prop_log_historical_price"]
    df["price_per_night"] = df["price_usd"] / df["srch_length_of_stay"].clip(lower=1)

    df["star_diff_from_hist"] = df["visitor_hist_starrating"] - df["prop_starrating"]
    df["price_diff_from_hist"] = df["visitor_hist_adr_usd"] - df["price_usd"]
    df["has_visitor_hist"] = df["visitor_hist_starrating"].notna().astype("int8")

    rate_cols = [f"comp{i}_rate" for i in range(1, 9)]
    inv_cols = [f"comp{i}_inv" for i in range(1, 9)]
    df["comp_rate_sum"] = df[rate_cols].sum(axis=1, skipna=True)
    df["comp_cheaper_count"] = (df[rate_cols] < 0).sum(axis=1)
    df["comp_expensive_count"] = (df[rate_cols] > 0).sum(axis=1)
    df["comp_inv_sum"] = df[inv_cols].sum(axis=1, skipna=True)
    df["comp_n_known"] = df[rate_cols].notna().sum(axis=1)

    for c in ["prop_review_score", "prop_location_score2",
              "srch_query_affinity_score", "orig_destination_distance"]:
        df[f"{c}_isna"] = df[c].isna().astype("int8")

    df = _within_search(df, [
        "price_usd", "prop_starrating", "prop_review_score",
        "prop_location_score1", "prop_location_score2",
        "prop_log_historical_price", "price_vs_hist",
    ])

    df["srch_n_results"] = df.groupby("srch_id")["prop_id"].transform("count")
    df["srch_persons"] = df["srch_adults_count"] + df["srch_children_count"]

    return df


def feature_columns(df):
    drop = LEAK_COLS | set(config.ID_COLS)
    return [c for c in df.columns if c not in drop]
