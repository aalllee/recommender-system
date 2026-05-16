# DMT 2026 Assignment 2 -- Expedia Hotel Ranking

## Setup

```bash
pip install -r requirements.txt
```

Then put the competition data in `data/raw/` (see `data/raw/README.md`).
You need `data/raw/train.csv` and `data/raw/test.csv`.

## Folder layout

```
src/
  config.py         paths, column groups, relevance grading
  data.py           CSV loading
  features.py       feature engineering
  aggregates.py     per-hotel / per-destination history (OOF)
  model.py          LambdaMART ranker + split-by-search
  evaluate.py       NDCG@5 and submission writer
  debias.py         position-bias propensities, IPW, fairness metrics
  rerank.py         exposure-aware re-ranking
scripts/
  eda.py            full-data EDA
  train_full.py     trains LambdaMART, writes a submission
  train_debiased.py biased vs debiased + re-rank
notebooks/
  01_eda.ipynb
  02_baseline_model.ipynb
figures/            plots
data/raw/           train.csv, test.csv (not included)
data/processed/     cached intermediates and saved models
```

## How to run

From the project root:

```bash
python scripts/eda.py
python scripts/train_full.py
```

Notebooks add `..` to the path and import from `src`; run them from inside `notebooks/`.

## Current status

LambdaMART best validation NDCG@5 ≈ 0.4175. Position-bias and fairness work
done (`debias.py`, `rerank.py`, `scripts/train_debiased.py`).
