"""NDCG@k and Kaggle submission writer."""
import numpy as np
import pandas as pd


def _dcg(rels):
    rels = np.asarray(rels, dtype=float)
    discounts = np.log2(np.arange(2, rels.size + 2))
    return np.sum(rels / discounts)


def ndcg_at_k(rels_in_predicted_order, k=5):
    rels = np.asarray(rels_in_predicted_order, dtype=float)
    ideal = np.sort(rels)[::-1]
    idcg = _dcg(ideal[:k])
    if idcg == 0:
        return 0.0
    return _dcg(rels[:k]) / idcg


def mean_ndcg(df, group_col="srch_id", score_col="score", rel_col="relevance",
              k=5):
    scores = []
    for _, g in df.groupby(group_col, sort=False):
        order = g[score_col].to_numpy().argsort()[::-1]
        rels = g[rel_col].to_numpy()[order]
        scores.append(ndcg_at_k(rels, k))
    return float(np.mean(scores))


def make_submission(df, path, group_col="srch_id", score_col="score"):
    out = (df.sort_values([group_col, score_col], ascending=[True, False])
             [[group_col, "prop_id"]])
    out.to_csv(path, index=False)
    return path
