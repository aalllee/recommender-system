"""LightGBM LambdaMART ranker."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .features import feature_columns


def split_by_search(df, val_frac=0.2, seed=42):
    rng = np.random.RandomState(seed)
    sids = df["srch_id"].unique()
    rng.shuffle(sids)
    n_val = int(len(sids) * val_frac)
    val_ids = set(sids[:n_val])
    is_val = df["srch_id"].isin(val_ids)
    return df[~is_val].copy(), df[is_val].copy()


def _group_sizes(df):
    return df.groupby("srch_id", sort=False).size().to_numpy()


def train_ranker(train_df, val_df, params=None, num_boost_round=1000,
                 weight_col=None):
    train_df = train_df.sort_values("srch_id")
    val_df = val_df.sort_values("srch_id")
    drop = ["relevance"] + ([weight_col] if weight_col else [])
    feats = feature_columns(train_df.drop(columns=drop))

    default = dict(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[5],
        # match competition grading (5/1/0) instead of LightGBM's 2**label-1
        label_gain=[0, 1, 2, 3, 4, 5],
        lambdarank_truncation_level=10,
        boosting_type="gbdt",
        learning_rate=0.03,
        num_leaves=255,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=-1,
        seed=42,
        verbose=-1,
    )
    if params:
        default.update(params)

    dtrain = lgb.Dataset(train_df[feats], label=train_df["relevance"],
                         group=_group_sizes(train_df),
                         weight=train_df[weight_col] if weight_col else None)
    dval = lgb.Dataset(val_df[feats], label=val_df["relevance"],
                       group=_group_sizes(val_df), reference=dtrain)

    model = lgb.train(
        default, dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
    )
    return model, feats


def predict_scores(model, df, feats):
    df = df.copy()
    df["score"] = model.predict(df[feats], num_iteration=model.best_iteration)
    return df


def feature_importance(model, feats):
    imp = pd.Series(model.feature_importance(importance_type="gain"),
                    index=feats)
    return imp.sort_values(ascending=False)
