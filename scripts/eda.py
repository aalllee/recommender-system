"""EDA: dataset stats, missing-value analysis, target/feature relationships."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import data, config

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

def section(title):
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}", flush=True)

FIG = config.FIGURES


log("loading full training set ...")
df = data.load_train()
df["relevance"] = config.relevance(df)
log(f"loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")


section("1. DATASET STATISTICS")
n_search = df["srch_id"].nunique()
per_search = df.groupby("srch_id").size()
print(f"rows (search-property pairs) : {len(df):,}")
print(f"unique searches              : {n_search:,}")
print(f"unique properties (prop_id)  : {df['prop_id'].nunique():,}")
print(f"unique destinations          : {df['srch_destination_id'].nunique():,}")
print(f"unique visitor countries     : {df['visitor_location_country_id'].nunique():,}")
print(f"date range                   : {df['date_time'].min()} -> {df['date_time'].max()}")
print(f"\nresults per search: mean={per_search.mean():.1f}  median={per_search.median():.0f}  "
      f"min={per_search.min()}  max={per_search.max()}")
print(f"random-sort searches         : {df.groupby('srch_id').random_bool.first().mean():.1%}")

plt.figure()
per_search.plot.hist(bins=40)
plt.xlabel("results per search"); plt.ylabel("searches")
plt.title("Distribution of results per search")
plt.tight_layout(); plt.savefig(FIG / "eda_results_per_search.png", dpi=120); plt.close()


section("2. TARGET DISTRIBUTION (class imbalance)")
print("relevance grade share:")
print((df["relevance"].value_counts(normalize=True).sort_index()
       .rename({0: "0 ignored", 1: "1 clicked", 5: "5 booked"})).to_string())
print(f"\noverall click rate   : {df['click_bool'].mean():.4f}")
print(f"overall booking rate : {df['booking_bool'].mean():.4f}")
print(f"searches with >=1 booking : {df.groupby('srch_id').booking_bool.max().mean():.1%}")
print(f"searches with >=1 click   : {df.groupby('srch_id').click_bool.max().mean():.1%}")


section("3. MISSING VALUES")
miss = df.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0]
print("share missing per column (>0 only):")
print(miss.to_string())

probe = ["visitor_hist_starrating", "visitor_hist_adr_usd",
         "srch_query_affinity_score", "orig_destination_distance",
         "prop_review_score", "prop_location_score2", "comp1_rate",
         "comp2_rate", "comp5_rate", "gross_bookings_usd"]
probe = [c for c in probe if c in df.columns and df[c].isna().any()]
print("\nbooking rate by missingness (signal check):")
rows = []
for c in probe:
    na = df[c].isna()
    rows.append({"column": c, "pct_missing": na.mean(),
                 "book_rate_missing": df.loc[na, "booking_bool"].mean(),
                 "book_rate_present": df.loc[~na, "booking_bool"].mean()})
mtab = pd.DataFrame(rows)
mtab["ratio"] = mtab["book_rate_present"] / mtab["book_rate_missing"]
print(mtab.round(4).to_string(index=False))

plt.figure(figsize=(7, 6))
miss.head(25).iloc[::-1].plot.barh()
plt.xlabel("share missing"); plt.title("Missing-value share by column (top 25)")
plt.tight_layout(); plt.savefig(FIG / "eda_missing_values.png", dpi=120); plt.close()


section("4. KEY PREDICTORS vs BOOKING RATE")
for col in ["prop_starrating", "prop_review_score", "prop_brand_bool",
            "promotion_flag", "srch_saturday_night_bool"]:
    br = df.groupby(col)["booking_bool"].agg(["mean", "size"])
    print(f"\n-- {col} --")
    print(br.round(4).to_string())

section("5. PRICE  (price_usd)")
print(df["price_usd"].describe(percentiles=[.25, .5, .75, .9, .99, .999]).round(2).to_string())
price = df["price_usd"].clip(lower=0)
plt.figure()
np.log1p(price.clip(upper=price.quantile(0.999))).plot.hist(bins=60)
plt.xlabel("log(1 + price_usd)"); plt.title("Price distribution (log scale, capped at p99.9)")
plt.tight_layout(); plt.savefig(FIG / "eda_price_distribution.png", dpi=120); plt.close()

dec = pd.qcut(price.clip(upper=price.quantile(0.99)), 10, duplicates="drop")
br_price = df.assign(_d=dec).groupby("_d", observed=True)["booking_bool"].mean()
print("\nbooking rate by price decile (capped at p99):")
print(br_price.round(4).to_string())
plt.figure()
br_price.reset_index(drop=True).plot.bar(rot=0)
plt.xlabel("price decile"); plt.ylabel("booking rate")
plt.title("Booking rate by price decile")
plt.tight_layout(); plt.savefig(FIG / "eda_booking_by_price.png", dpi=120); plt.close()


section("6. SEARCH CONTEXT")
dt = pd.to_datetime(df["date_time"])
by_month = df.assign(_m=dt.dt.month).groupby("_m")["booking_bool"].agg(["mean", "size"])
print("booking rate by month:")
print(by_month.round(4).to_string())
for col in ["srch_length_of_stay", "srch_booking_window", "srch_adults_count",
            "srch_children_count", "srch_room_count"]:
    s = df[col]
    print(f"{col:24s}  mean={s.mean():7.2f}  median={s.median():5.0f}  p99={s.quantile(.99):7.0f}")

plt.figure()
by_month["mean"].plot(marker="o")
plt.xlabel("month"); plt.ylabel("booking rate"); plt.title("Booking rate by month")
plt.tight_layout(); plt.savefig(FIG / "eda_booking_by_month.png", dpi=120); plt.close()


section("7. CORRELATION WITH RELEVANCE (numeric features)")
num = df.select_dtypes(include=[np.number])
corr = num.corrwith(df["relevance"]).drop(
    ["relevance", "click_bool", "booking_bool", "position", "gross_bookings_usd"],
    errors="ignore").sort_values(key=abs, ascending=False)
print("top 20 by |correlation| with relevance:")
print(corr.head(20).round(4).to_string())

log("EDA DONE -- figures saved to figures/")
