"""Train LambdaMART on all training rows and write a Kaggle submission."""
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src import data, features, aggregates, model, evaluate, config

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


log("loading full training set ...")
df = data.load_train()
log(f"train loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")

log("engineering features ...")
df = features.add_features(df)
df["relevance"] = config.relevance(df)
log(f"after features: {df.shape[1]} cols")

log("fitting aggregate tables on full train ...")
tables_full = aggregates.fit_aggregates(df)

tr_raw, va_raw = model.split_by_search(df, val_frac=0.15)
log(f"split: {tr_raw.srch_id.nunique():,} train searches / "
    f"{va_raw.srch_id.nunique():,} val searches")
del df
gc.collect()

log("adding out-of-fold aggregates to train ...")
tr = aggregates.add_aggregates_oof(tr_raw)
tables_tr = aggregates.fit_aggregates(tr_raw)
va = aggregates.apply_aggregates(va_raw, tables_tr)
del tr_raw, va_raw
gc.collect()
log(f"feature matrix ready: {tr.shape[1]} cols")

log("training LambdaMART (early stopping on val NDCG@5) ...")
ranker, feats = model.train_ranker(tr, va, num_boost_round=4000)
log(f"trained: best_iteration={ranker.best_iteration}, {len(feats)} features")

va_scored = model.predict_scores(ranker, va, feats)
ndcg = evaluate.mean_ndcg(va_scored, k=5)
log(f"==> VALIDATION NDCG@5 = {ndcg:.5f}")

log("top 20 features by gain:")
print(model.feature_importance(ranker, feats).head(20).round(0).to_string(),
      flush=True)

joblib.dump({"model": ranker, "feats": feats, "tables": tables_full,
             "val_ndcg": ndcg}, config.DATA_PROC / "lambdamart.joblib")
del tr, va, va_scored
gc.collect()

log("loading test set + scoring ...")
test = data.load_test()
test = features.add_features(test)
test = aggregates.apply_aggregates(test, tables_full)
test_scored = model.predict_scores(ranker, test, feats)
out = config.SUBMISSIONS / "submission_lambdamart_full.csv"
evaluate.make_submission(test_scored, out)
log(f"submission written: {out}  ({test_scored.shape[0]:,} rows)")
log("DONE")
