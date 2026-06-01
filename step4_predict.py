"""
Phase 10: Final prediction using lgbm_ranker_v7.
History: full Jan-Dec 2025 (HISTORY_END=2026-01-01).
Artifacts: ease_shards_full_2026_01_01, als_shards_full_2026_01_01, cop_tables_full_2026_01_01.
Output: cp_solution/submission_v7.pkl → results/v6_phase10_fixes/
"""
import gc, pickle, shutil, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

HISTORY_END = "2026-01-01"
TOP_K       = 10
BATCH_SIZE  = 30_000
N_POPULAR   = 50
N_CAT_POP   = 20
N_TOP_CATS  = 3
EASE_DIR    = Path("cp_solution/ease_shards_full_2026_01_01")
ALS_DIR     = Path("cp_solution/als_shards_full_2026_01_01")
COP_DIR     = Path("cp_solution/cop_tables_full_2026_01_01")
MODEL_PATH  = "cp_solution/phase10_output/lgbm_ranker_v7.txt"
OUTPUT_PATH = "cp_solution/submission_v7.pkl"
RESULT_DIR  = Path("results/v6_phase10_fixes")
DECAY_HL    = 14.0

FEAT_COLS = [
    "decay_score", "ease_x_decay",
    "days_since", "total_cnt",
    "cust_depth", "item_cnt", "item_buyers",
    "cart30d", "view30d",
    "cat_cnt", "days_since_cat",
    "ease_score", "ease_rank",
    "price_affinity",
    "alltime_cop_norm",
    "alltime_cop_raw",
    "basket_cop_score",
]

t0 = time.time()
print("=" * 60)
print("Phase 10: Final prediction → submission_v7.pkl")
print("=" * 60)

print("\n[1] Loading model + COP tables...")
model       = lgb.Booster(model_file=MODEL_PATH)
cop_alltime = pl.read_parquet(str(COP_DIR / "cop_table_alltime.parquet"))
cop_basket  = pl.read_parquet(str(COP_DIR / "cop_table_basket.parquet"))
cop_alltime_cands = cop_alltime.select(["item_A", "item_B"]).rename(
    {"item_A": "hist_item", "item_B": "cop_item"}
)
cop_basket_cands = cop_basket.select(["item_A", "item_B"]).rename(
    {"item_A": "hist_item", "item_B": "cop_item"}
)

print("\n[2] Loading source tables (full Jan-Dec 2025)...")
CUTOFF = pl.lit(HISTORY_END).str.to_datetime()

hist_txn = (
    pl.scan_parquet("Datasets/transaction_full_2025.parquet")
    .select(["customer_id", "item_id", "updated_date",
             pl.col("price").cast(pl.Float64)])
    .collect()
)
hist_ev = (
    pl.scan_parquet("Datasets/event_full_2025.parquet")
    .select(["customer_id", "item_id", "event_type", "event_date"])
    .collect()
)
item_meta = (
    pl.scan_parquet("Datasets/items.parquet")
    .select(["item_id", "category_l1",
             pl.col("price").cast(pl.Float64).alias("item_price")])
    .collect()
)

item_cat   = item_meta.select(["item_id", "category_l1"])
item_price = item_meta.select(["item_id", "item_price"])

item_pop = hist_txn.group_by("item_id").agg(
    pl.len().cast(pl.Int32).alias("item_cnt"),
    pl.col("customer_id").n_unique().cast(pl.Int32).alias("item_buyers"),
)
cust_depth    = hist_txn.group_by("customer_id").agg(pl.len().cast(pl.Int32).alias("cust_depth"))
popular_items = item_pop.sort("item_cnt", descending=True).head(N_POPULAR)["item_id"].to_list()

txn_with_cat  = hist_txn.join(item_cat, on="item_id", how="left")
cust_cat_last = (
    txn_with_cat.group_by(["customer_id", "category_l1"])
    .agg(pl.col("updated_date").max().alias("cat_last_date"))
)
del txn_with_cat; gc.collect()

cust_med_price = (
    hist_txn.filter(pl.col("price") > 0)
    .group_by("customer_id")
    .agg(pl.col("price").median().alias("cust_med_price"))
)

cat_pop = (
    hist_txn.join(item_cat, on="item_id", how="left")
    .group_by(["category_l1", "item_id"]).agg(pl.len().alias("cnt"))
    .sort(["category_l1", "cnt"], descending=[False, True])
    .group_by("category_l1", maintain_order=False)
    .agg(pl.col("item_id").head(N_CAT_POP))
)
cust_top_cats = (
    hist_txn.join(item_cat, on="item_id", how="left")
    .group_by(["customer_id", "category_l1"]).agg(pl.len().alias("cnt"))
    .sort(["customer_id", "cnt"], descending=[False, True])
    .group_by("customer_id", maintain_order=False)
    .agg(pl.col("category_l1").head(N_TOP_CATS))
    .explode("category_l1")
    .join(cat_pop, on="category_l1", how="left")
    .explode("item_id")
    .select(["customer_id", "item_id"]).unique()
)

all_custs   = hist_txn["customer_id"].unique().sort().to_list()
n_custs     = len(all_custs)
ease_shards = sorted(EASE_DIR.glob("*.parquet"))
als_shards  = sorted(ALS_DIR.glob("*.parquet"))

print(f"  hist_txn: {len(hist_txn):,}  customers: {n_custs:,}")
print(f"  EASE: {len(ease_shards)}  ALS: {len(als_shards)}  elapsed={time.time()-t0:.0f}s")

print(f"\n[3] Predicting top-{TOP_K} for {n_custs:,} customers...")
RECENCY_30 = CUTOFF - pl.duration(days=30)
submission = {}

for i in range(0, n_custs, BATCH_SIZE):
    batch_custs = all_custs[i: i + BATCH_SIZE]

    # EASE shards
    ease_parts = []
    for esp in ease_shards:
        ss = int(esp.stem.split("_")[1])
        if ss < (i + BATCH_SIZE) and (ss + 50_000) > i:
            ease_parts.append(pl.read_parquet(str(esp)))
    ease_batch = (
        pl.concat(ease_parts).filter(pl.col("customer_id").is_in(batch_custs))
        if ease_parts else
        pl.DataFrame({"customer_id": pl.Series([], dtype=pl.Int32),
                      "item_id":     pl.Series([], dtype=pl.Utf8),
                      "ease_score":  pl.Series([], dtype=pl.Float32),
                      "ease_rank":   pl.Series([], dtype=pl.Int16)})
    )
    del ease_parts

    # ALS shards (candidates only)
    als_parts = []
    for asp in als_shards:
        ss = int(asp.stem.split("_")[1])
        if ss < (i + BATCH_SIZE) and (ss + 50_000) > i:
            als_parts.append(pl.read_parquet(str(asp), columns=["customer_id", "item_id"]))
    als_batch = (
        pl.concat(als_parts).filter(pl.col("customer_id").is_in(batch_custs))
        if als_parts else
        pl.DataFrame({"customer_id": pl.Series([], dtype=pl.Int32),
                      "item_id":     pl.Series([], dtype=pl.Utf8)})
    )
    del als_parts; gc.collect()

    bt = hist_txn.filter(pl.col("customer_id").is_in(batch_custs))
    be = hist_ev.filter(pl.col("customer_id").is_in(batch_custs))
    bc = cust_cat_last.filter(pl.col("customer_id").is_in(batch_custs))

    cust_hist = bt.select(["customer_id", pl.col("item_id").alias("hist_item")]).unique()

    # Candidates
    full_hist     = bt.select(["customer_id", "item_id"]).unique()
    cart_cands    = (
        be.filter((pl.col("event_type") == "add_to_cart") & (pl.col("event_date") >= RECENCY_30))
        .select(["customer_id", "item_id"]).unique()
    )
    ease_cands    = ease_batch.select(["customer_id", "item_id"])
    als_cands     = als_batch.select(["customer_id", "item_id"])
    cat_cands     = cust_top_cats.filter(pl.col("customer_id").is_in(batch_custs))
    alltime_cop_c = (
        cust_hist.join(cop_alltime_cands, on="hist_item")
        .select(["customer_id", pl.col("cop_item").alias("item_id")]).unique()
    )
    basket_cop_c = (
        cust_hist.join(cop_basket_cands, on="hist_item")
        .select(["customer_id", pl.col("cop_item").alias("item_id")]).unique()
    )
    pop_df = pl.DataFrame({
        "customer_id": pl.Series([c for c in batch_custs for _ in popular_items], dtype=pl.Int32),
        "item_id":     popular_items * len(batch_custs),
    })
    pairs = pl.concat([
        full_hist, cart_cands, ease_cands, als_cands,
        cat_cands, alltime_cop_c, basket_cop_c, pop_df
    ]).unique(subset=["customer_id", "item_id"])

    # decay_score
    decay = (
        bt.with_columns(
            ((CUTOFF - pl.col("updated_date")).dt.total_days().cast(pl.Float32) / DECAY_HL).alias("t")
        )
        .with_columns((-pl.col("t")).exp().alias("w"))
        .group_by(["customer_id", "item_id"])
        .agg(pl.col("w").sum().alias("decay_score"))
    )
    pairs = pairs.join(decay, on=["customer_id", "item_id"], how="left")

    # days_since
    last_p = (
        bt.group_by(["customer_id", "item_id"])
        .agg(pl.col("updated_date").max().alias("_lp"))
        .with_columns(
            (CUTOFF - pl.col("_lp")).dt.total_days().cast(pl.Int32).alias("days_since")
        ).select(["customer_id", "item_id", "days_since"])
    )
    pairs = pairs.join(last_p, on=["customer_id", "item_id"], how="left")

    # total_cnt
    tot = bt.group_by(["customer_id", "item_id"]).agg(pl.len().cast(pl.Int32).alias("total_cnt"))
    pairs = pairs.join(tot, on=["customer_id", "item_id"], how="left")

    # Event features
    for etype, days, col in [("add_to_cart", 30, "cart30d"), ("view_item", 30, "view30d")]:
        start = CUTOFF - pl.duration(days=days)
        feat = (
            be.filter((pl.col("event_type") == etype) & (pl.col("event_date") >= start))
            .group_by(["customer_id", "item_id"])
            .agg(pl.len().cast(pl.Int32).alias(col))
        )
        pairs = pairs.join(feat, on=["customer_id", "item_id"], how="left")

    # Global lookups
    pairs = pairs.join(
        cust_depth.filter(pl.col("customer_id").is_in(batch_custs)),
        on="customer_id", how="left"
    )
    pairs = pairs.join(item_pop, on="item_id", how="left")

    # Category affinity + days_since_cat
    cat_aff = (
        bt.join(item_cat, on="item_id", how="left")
        .group_by(["customer_id", "category_l1"])
        .agg(pl.len().cast(pl.Int32).alias("cat_cnt"))
    )
    pairs = pairs.join(item_cat, on="item_id", how="left")
    pairs = pairs.join(cat_aff, on=["customer_id", "category_l1"], how="left")
    days_cat = (
        bc.with_columns(
            (CUTOFF - pl.col("cat_last_date")).dt.total_days().cast(pl.Int32).alias("days_since_cat")
        ).select(["customer_id", "category_l1", "days_since_cat"])
    )
    pairs = pairs.join(days_cat, on=["customer_id", "category_l1"], how="left")
    pairs = pairs.drop("category_l1")

    # EASE score + rank + ease_x_decay
    pairs = pairs.join(
        ease_batch.select(["customer_id", "item_id", "ease_score", "ease_rank"]),
        on=["customer_id", "item_id"], how="left"
    )
    pairs = pairs.with_columns(
        (pl.col("ease_score").fill_null(0.0) * pl.col("decay_score").fill_null(0.0))
        .alias("ease_x_decay")
    )

    # price_affinity
    pairs = pairs.join(item_price, on="item_id", how="left")
    pairs = pairs.join(
        cust_med_price.filter(pl.col("customer_id").is_in(batch_custs)),
        on="customer_id", how="left"
    )
    pairs = pairs.with_columns(
        pl.when((pl.col("item_price") > 0) & pl.col("cust_med_price").is_not_null())
        .then((pl.col("cust_med_price") / pl.col("item_price")).cast(pl.Float32).clip(0.0, 10.0))
        .otherwise(pl.lit(1.0, dtype=pl.Float32))
        .alias("price_affinity")
    ).drop(["item_price", "cust_med_price"])

    # alltime_cop_raw + alltime_cop_norm
    alltime_raw = (
        cust_hist.join(
            cop_alltime.rename({"item_A": "hist_item", "item_B": "item_id"}),
            on="hist_item"
        )
        .group_by(["customer_id", "item_id"])
        .agg(pl.col("alltime_cnt").sum().cast(pl.Float32).alias("alltime_cop_raw"))
    )
    pairs = pairs.join(alltime_raw, on=["customer_id", "item_id"], how="left")
    pairs = pairs.with_columns(
        (pl.col("alltime_cop_raw").fill_null(0.0) /
         (pl.col("cust_depth").cast(pl.Float32).fill_null(1.0).sqrt()))
        .alias("alltime_cop_norm")
    )

    # basket_cop_score
    basket_raw = (
        cust_hist.join(
            cop_basket.rename({"item_A": "hist_item", "item_B": "item_id"}),
            on="hist_item"
        )
        .group_by(["customer_id", "item_id"])
        .agg(pl.col("basket_cnt").sum().cast(pl.Float32).alias("basket_cop_score"))
    )
    pairs = pairs.join(basket_raw, on=["customer_id", "item_id"], how="left")

    # Fill nulls
    pairs = pairs.with_columns(
        *[pl.col(c).fill_null(9999 if c in ("days_since", "days_since_cat") else 0)
          for c in FEAT_COLS if c in pairs.columns],
    )
    for c in FEAT_COLS:
        if c not in pairs.columns:
            pairs = pairs.with_columns(pl.lit(0).cast(pl.Float32).alias(c))

    X = pairs[FEAT_COLS].to_numpy().astype(np.float32)
    scores_arr = model.predict(X)
    pairs = pairs.with_columns(pl.Series("score", scores_arr))

    pairs_sorted = pairs.sort(["customer_id", "score"], descending=[False, True])
    for row in (
        pairs_sorted.group_by("customer_id", maintain_order=True)
        .agg(pl.col("item_id").head(TOP_K))
        .iter_rows(named=True)
    ):
        submission[row["customer_id"]] = row["item_id"]

    del bt, be, bc, full_hist, cart_cands, ease_cands, als_cands
    del cat_cands, alltime_cop_c, basket_cop_c, cust_hist, pop_df
    del pairs, pairs_sorted, last_p, tot, decay, cat_aff, days_cat
    del ease_batch, als_batch, alltime_raw, basket_raw, X, scores_arr
    gc.collect()

    pct = min(i + BATCH_SIZE, n_custs) / n_custs * 100
    print(f"  {pct:5.1f}%  customers_done={len(submission):,}  elapsed={time.time()-t0:.0f}s")

print("\n[4] Filling short lists with popular items...")
short = 0
for cid, items in submission.items():
    if len(items) < TOP_K:
        items_set = set(items)
        for it in popular_items:
            if it not in items_set:
                items.append(it); items_set.add(it)
            if len(items) >= TOP_K: break
        submission[cid] = items[:TOP_K]; short += 1
print(f"  Short lists filled: {short:,}")

print(f"\n[5] Saving {OUTPUT_PATH}...")
with open(OUTPUT_PATH, "wb") as f:
    pickle.dump(submission, f)

size_mb = Path(OUTPUT_PATH).stat().st_size / 1e6
RESULT_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy(OUTPUT_PATH, RESULT_DIR / "submission_v7.pkl")
print(f"  Saved. Customers: {len(submission):,}  Size: {size_mb:.0f} MB")
print(f"  Archived → {RESULT_DIR}/submission_v7.pkl")
print(f"  Total elapsed: {time.time()-t0:.0f}s")

sample = list(submission.items())[:3]
print("\nSample output:")
for cid, items in sample:
    print(f"  customer {cid}: {items}")
