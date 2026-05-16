"""Position-bias experiment: biased baseline vs IPW-debiased + exposure re-rank."""
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import (data, features, aggregates, debias, rerank, model,
                 evaluate, config)

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


log("loading full training set ...")
df = data.load_train()
df = features.add_features(df)
df["relevance"] = config.relevance(df)
log(f"loaded + features: {df.shape[0]:,} rows x {df.shape[1]} cols")

prop = debias.estimate_propensities(df)
prop.to_csv(config.DATA_PROC / "propensities.csv")
df["pos_ipw"] = debias.inverse_propensity(df, prop)
log(f"propensity: pos1={prop.loc[1]:.3f} pos5={prop.loc[5]:.3f} "
    f"pos10={prop.loc[10]:.3f} pos20={prop.loc[20]:.3f}")

ax = (df[df.random_bool == 1].groupby("position").click_bool.mean()
        .loc[1:30].plot(label="random sort (bias only)"))
(df[df.random_bool == 0].groupby("position").click_bool.mean()
   .loc[1:30].plot(ax=ax, label="normal sort (bias + ranking)"))
ax.set(xlabel="display position", ylabel="click rate",
       title="Position bias: click rate by display position")
ax.legend(); plt.tight_layout()
plt.savefig(config.FIGURES / "position_bias.png", dpi=120); plt.close()
log(f"saved {config.FIGURES / 'position_bias.png'}")

tables_biased_full = aggregates.fit_aggregates(df)
tables_debias_full = aggregates.fit_aggregates(df, weight_col="pos_ipw")

tr_raw, va_raw = model.split_by_search(df, val_frac=0.15)
log(f"split: {tr_raw.srch_id.nunique():,} train / {va_raw.srch_id.nunique():,} val searches")
del df; gc.collect()
rnd_mask = va_raw["random_bool"] == 1

def report(name, scored):
    full = evaluate.mean_ndcg(scored, k=5)
    rnd = evaluate.mean_ndcg(scored[scored["random_bool"] == 1], k=5)
    fair = debias.fairness_report(scored)
    log(f"{name:9s} | NDCG@5 full={full:.5f}  random-only={rnd:.5f}")
    log(f"{name:9s} | exposure Gini={fair['gini_exposure_model']:.4f}  "
        f"top10%-share={fair['top10pct_exposure_share']:.3f}  "
        f"merit-corr={fair['exposure_merit_corr']:.3f}  "
        f"zero-exposure={fair['n_hotels_zero_exposure']}")
    return full, rnd, fair

log("[BIASED] out-of-fold aggregates ...")
tr = aggregates.add_aggregates_oof(tr_raw)
va = aggregates.apply_aggregates(va_raw, aggregates.fit_aggregates(tr_raw))
log("[BIASED] training ...")
m_biased, feats = model.train_ranker(tr, va, num_boost_round=4000)
va_biased = model.predict_scores(m_biased, va, feats)
del tr; gc.collect()
log("=" * 62)
b_full, b_rnd, b_fair = report("BIASED", va_biased)

log("[DEBIASED] out-of-fold debiased aggregates + IPW weights ...")
tr = aggregates.add_aggregates_oof(tr_raw, weight_col="pos_ipw")
tr = debias.add_ipw_weights(tr, prop)
va = aggregates.apply_aggregates(va_raw, aggregates.fit_aggregates(
    tr_raw, weight_col="pos_ipw"))
log("[DEBIASED] training ...")
m_debiased, _ = model.train_ranker(tr, va, num_boost_round=4000,
                                   weight_col="ipw")
va_debiased = model.predict_scores(m_debiased, va, feats)
del tr, tr_raw; gc.collect()
d_full, d_rnd, d_fair = report("DEBIASED", va_debiased)
log(f"IDEAL (merit) exposure Gini = {b_fair['gini_exposure_ideal']:.4f}  <- target")
log("=" * 62)

# pick stronger model by honest (random-sort) NDCG@5
if d_rnd >= b_rnd:
    best_name, best_model, best_va = "debiased", m_debiased, va_debiased
    tables_full = tables_debias_full
else:
    best_name, best_model, best_va = "biased", m_biased, va_biased
    tables_full = tables_biased_full
log(f"best base model by random-only NDCG@5: {best_name}")

log("sweeping exposure-aware re-ranking strength ...")
strengths = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
curve = rerank.tradeoff_curve(best_va, strengths)
curve.to_csv(config.DATA_PROC / "rerank_tradeoff.csv", index=False)
print(curve.round(4).to_string(index=False), flush=True)

fig, ax1 = plt.subplots()
ax1.plot(curve["strength"], curve["ndcg@5"], "o-", color="tab:blue")
ax1.set_xlabel("re-ranking strength"); ax1.set_ylabel("NDCG@5", color="tab:blue")
ax2 = ax1.twinx()
ax2.plot(curve["strength"], curve["exposure_gini"], "s-", color="tab:red")
ax2.set_ylabel("exposure Gini", color="tab:red")
plt.title("Post-processing: accuracy vs exposure-fairness trade-off")
plt.tight_layout()
plt.savefig(config.FIGURES / "rerank_tradeoff.png", dpi=120); plt.close()
log(f"saved {config.FIGURES / 'rerank_tradeoff.png'}")

log("scoring test set with the best base model ...")
test = data.load_test()
test = features.add_features(test)
test = aggregates.apply_aggregates(test, tables_full)
test_scored = model.predict_scores(best_model, test, feats)
out = config.SUBMISSIONS / "submission_debiased.csv"
evaluate.make_submission(test_scored, out)
log(f"submission written: {out}")

joblib.dump({"model": best_model, "feats": feats, "tables": tables_full,
             "propensities": prop, "best_name": best_name,
             "metrics": {"biased": (b_full, b_rnd, b_fair),
                         "debiased": (d_full, d_rnd, d_fair),
                         "ideal_gini": b_fair["gini_exposure_ideal"]},
             "rerank_curve": curve},
            config.DATA_PROC / "lambdamart_debiased.joblib")
log("DONE")
