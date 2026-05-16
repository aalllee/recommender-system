"""Position-bias propensities, IPW weights, and exposure-fairness metrics."""
import numpy as np
import pandas as pd


def estimate_propensities(df, max_position=40, clip_min=0.05):
    """p(examined | position), estimated from randomly-sorted searches."""
    rnd = df.loc[df["random_bool"] == 1, ["position", "click_bool"]]
    ctr = rnd.groupby("position")["click_bool"].mean()
    ctr = ctr.reindex(range(1, max_position + 1)).interpolate().ffill().bfill()
    prop = (ctr / ctr.loc[1]).clip(lower=clip_min)
    prop.name = "propensity"
    return prop


def inverse_propensity(df, propensities):
    pos = df["position"].clip(1, propensities.index.max())
    return (1.0 / pos.map(propensities)).fillna(1.0)


def add_ipw_weights(df, propensities, weight_col="ipw", clip_max=5.0,
                    positive_only=True):
    """Joachims-style counterfactual-LTR weight: applied to positives only."""
    df = df.copy()
    ip = inverse_propensity(df, propensities).clip(upper=clip_max)
    if positive_only:
        is_pos = (df["click_bool"] == 1) | (df["booking_bool"] == 1)
        df[weight_col] = np.where(is_pos, ip, 1.0)
    else:
        df[weight_col] = ip
    return df


def gini(values):
    x = np.sort(np.asarray(values, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = x.size
    return (2.0 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1.0) / n


def exposure_by_property(df, group_col="srch_id", score_col="score", k=5):
    """Sum of 1/log2(rank+1) over each property's top-k placements."""
    df = df.sort_values([group_col, score_col], ascending=[True, False])
    rank = df.groupby(group_col).cumcount() + 1
    df = df.assign(_exposure=np.where(rank <= k, 1.0 / np.log2(rank + 1), 0.0))
    return df.groupby("prop_id")["_exposure"].sum()


def fairness_report(df, score_col="score", rel_col="relevance", k=5):
    model_exp = exposure_by_property(df, score_col=score_col, k=k)
    ideal_exp = exposure_by_property(df, score_col=rel_col, k=k)
    merit = df.groupby("prop_id")[rel_col].mean()

    aligned = pd.concat([model_exp, ideal_exp, merit], axis=1).fillna(0.0)
    aligned.columns = ["model_exp", "ideal_exp", "merit"]

    top_decile = max(1, int(len(aligned) * 0.1))
    top10 = aligned["model_exp"].nlargest(top_decile).sum() / aligned["model_exp"].sum()

    return {
        "gini_exposure_model": gini(aligned["model_exp"]),
        "gini_exposure_ideal": gini(aligned["ideal_exp"]),
        "exposure_merit_corr": aligned["model_exp"].corr(aligned["merit"]),
        "top10pct_exposure_share": top10,
        "n_hotels_zero_exposure": int((aligned["model_exp"] == 0).sum()),
    }
