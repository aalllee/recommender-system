"""Exposure-aware re-ranking: penalise globally over-exposed hotels."""
import numpy as np
import pandas as pd

from . import debias, evaluate


def exposure_aware_rerank(df, exposure, strength, score_col="score",
                          group_col="srch_id"):
    df = df.copy()
    base = df.groupby(group_col)[score_col].rank(pct=True)
    pop = np.log1p(df["prop_id"].map(exposure)).fillna(0.0)
    span = pop.max() - pop.min()
    pop_norm = (pop - pop.min()) / span if span > 0 else pop * 0.0
    df["rr_score"] = base - strength * pop_norm
    return df


def tradeoff_curve(df, strengths, score_col="score", rel_col="relevance", k=5):
    exposure = debias.exposure_by_property(df, score_col=score_col, k=k)
    rows = []
    for s in strengths:
        rr = exposure_aware_rerank(df, exposure, s, score_col=score_col)
        ndcg = evaluate.mean_ndcg(rr, score_col="rr_score", rel_col=rel_col, k=k)
        g = debias.gini(debias.exposure_by_property(rr, score_col="rr_score", k=k))
        rows.append({"strength": s, "ndcg@5": ndcg, "exposure_gini": g})
    return pd.DataFrame(rows)
