"""Per-property and per-destination history features.

Training rows get out-of-fold encoding; test rows use tables fit on all train.
When weight_col is given, the rate aggregates are IPW-weighted (position-debiased).
"""
import numpy as np
import pandas as pd

# (output_name, source_col, agg_func, ipw_debias)
_PROP_SPECS = [
    ("prop_click_rate", "click_bool", "mean", True),
    ("prop_book_rate", "booking_bool", "mean", True),
    ("prop_mean_position", "position", "mean", False),
    ("prop_price_mean", "price_usd", "mean", False),
    ("prop_price_std", "price_usd", "std", False),
]
_DEST_SPECS = [
    ("dest_book_rate", "booking_bool", "mean", True),
    ("dest_price_mean", "price_usd", "mean", False),
]
SMOOTH = 30.0


def _fit(df, key, specs, weight_col=None):
    g = df.groupby(key)
    out = pd.DataFrame(index=g.size().index)
    out[f"{key}_count"] = g.size()
    for name, src, func, ipw_debias in specs:
        if func == "mean" and ipw_debias and weight_col is not None:
            w = df[weight_col]
            valid = df[src].notna()
            num = (df[src].where(valid, 0.0) * w).groupby(df[key]).sum()
            den = w.where(valid, 0.0).groupby(df[key]).sum()
            stat, cnt = num / den, den
            glob = num.sum() / den.sum()
            stat = (cnt * stat + SMOOTH * glob) / (cnt + SMOOTH)
        elif func == "mean":
            stat = g[src].mean()
            cnt = g[src].count()
            glob = df[src].mean()
            stat = (cnt * stat + SMOOTH * glob) / (cnt + SMOOTH)
        else:
            stat = g[src].agg(func)
        out[name] = stat
    return out


def _apply(df, key, table):
    return df.merge(table, how="left", left_on=key, right_index=True)


def fit_aggregates(train_df, weight_col=None):
    return {
        "prop_id": _fit(train_df, "prop_id", _PROP_SPECS, weight_col),
        "srch_destination_id": _fit(train_df, "srch_destination_id",
                                    _DEST_SPECS, weight_col),
    }


def apply_aggregates(df, tables):
    for key, table in tables.items():
        df = _apply(df, key, table)
    return df


def add_aggregates_oof(train_df, n_folds=5, seed=42, weight_col=None):
    rng = np.random.RandomState(seed)
    sids = train_df["srch_id"].unique()
    rng.shuffle(sids)
    fold_of = pd.Series(np.arange(len(sids)) % n_folds, index=sids)
    fold = train_df["srch_id"].map(fold_of)

    parts = []
    for f in range(n_folds):
        is_val = fold == f
        tables = fit_aggregates(train_df[~is_val], weight_col)
        parts.append(apply_aggregates(train_df[is_val], tables))
    return pd.concat(parts).sort_index()
