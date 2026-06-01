"""
Phase 10: Feature rebuild + LightGBM v7.
Fixes vs Phase 9:
  BUG FIX:  .sort("customer_id") before shard write → contiguous LightGBM groups
  RESTORE:  basket_cop_score (was phase8 rank #12, 13.27x pos/neg; wrongly dropped)
  RESTORE:  alltime_cop_raw  (12.56x pos/neg; complement to norm)
  DROP:     als_score, als_rank (weak ranker: #14, #17; keep ALS as candidates only)
  TUNE:     1800 rounds at lr=0.02 (phase9 hit max=1000 with NDCG still rising)
  PATHS:    val artifacts (cutoff 2025-12-01) for training
"""
import gc
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

HISTORY_END = "2025-12-01"
LABEL_START = "2025-12-01"
LABEL_END   = "2026-01-01"
TOP_K       = 10
BATCH_SIZE  = 30_000
N_POPULAR   = 50
N_CAT_POP   = 20
N_TOP_CATS  = 3
EASE_DIR    = Path("cp_solution/ease_shards_val_2025_12_01")
ALS_DIR     = Path("cp_solution/als_shards_val_2025_12_01")
COP_DIR     = Path("cp_solution/phase8_output")
SHARD_DIR   = Path("cp_solution/phase10_shards")
MODEL_OUT   = "cp_solution/phase10_output/lgbm_ranker_v7.txt"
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
print("Phase 10: Feature rebuild + Retrain (v7)")
print("=" * 60)

Path("cp_solution/phase10_output").mkdir(parents=True, exist_ok=True)
SHARD_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Load source tables ────────────────────────────────────
print("\n[1] Loading source tables...")
CUTOFF = pl.lit(HISTORY_END).str.to_datetime()

hist_txn = (
    pl.scan_parquet("Datasets/transaction_full_2025.parquet")
    .filter(pl.col("updated_date") < CUTOFF)
    .select(["customer_id", "item_id", "updated_date",
             pl.col("price").cast(pl.Float64)])
    .collect()
)
hist_ev = (
    pl.scan_parquet("Datasets/event_full_2025.parquet")
    .filter(pl.col("event_date") < CUTOFF)
    .select(["customer_id", "item_id", "event_type", "event_date"])
    .collect()
)
item_meta = (
    pl.scan_parquet("Datasets/items.parquet")
    .select(["item_id", "category_l1",
             pl.col("price").cast(pl.Float64).alias("item_price")])
    .collect()
)
dec_labels = (
    pl.scan_parquet("Datasets/transaction_full_2025.parquet")
    .filter(
        (pl.col("updated_date") >= pl.lit(LABEL_START).str.to_datetime()) &
        (pl.col("updated_date") <  pl.lit(LABEL_END).str.to_datetime())
    )
    .select(["customer_id", "item_id"]).unique()
    .with_columns(pl.lit(1).cast(pl.Int8).alias("label"))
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
del txn_with_cat

cust_med_price = (
    hist_txn.filter(pl.col("price") > 0)
    .group_by("customer_id")
    .agg(pl.col("price").median().alias("cust_med_price"))
)

# Category-popular candidates
cat_pop = (
    hist_txn.join(item_cat, on="item_id", how="left")
    .group_by(["category_l1", "item_id"])
    .agg(pl.len().alias("cnt"))
    .sort(["category_l1", "cnt"], descending=[False, True])
    .group_by("category_l1", maintain_order=False)
    .agg(pl.col("item_id").head(N_CAT_POP))
)
cust_top_cats = (
    hist_txn.join(item_cat, on="item_id", how="left")
    .group_by(["customer_id", "category_l1"])
    .agg(pl.len().alias("cnt"))
    .sort(["customer_id", "cnt"], descending=[False, True])
    .group_by("customer_id", maintain_order=False)
    .agg(pl.col("category_l1").head(N_TOP_CATS))
    .explode("category_l1")
    .join(cat_pop, on="category_l1", how="left")
    .explode("item_id")
    .select(["customer_id", "item_id"])
    .unique()
)

# Co-purchase tables
cop_alltime = pl.read_parquet(str(COP_DIR / "cop_table_alltime.parquet"))
cop_basket  = pl.read_parquet(str(COP_DIR / "cop_table_basket.parquet"))
cop_alltime_cands = cop_alltime.select(["item_A", "item_B"]).rename(
    {"item_A": "hist_item", "item_B": "cop_item"}
)
cop_basket_cands = cop_basket.select(["item_A", "item_B"]).rename(
    {"item_A": "hist_item", "item_B": "cop_item"}
)

all_custs   = hist_txn["customer_id"].unique().sort().to_list()
n_custs     = len(all_custs)
ease_shards = sorted(EASE_DIR.glob("*.parquet"))
als_shards  = sorted(ALS_DIR.glob("*.parquet"))

print(f"  hist_txn: {len(hist_txn):,}  Customers: {n_custs:,}")
print(f"  EASE: {len(ease_shards)} shards  ALS: {len(als_shards)} shards")
print(f"  cop_alltime: {len(cop_alltime):,} pairs  cop_basket: {len(cop_basket):,} pairs")
print(f"  elapsed={time.time()-t0:.0f}s")

# ── 2. Batch feature building ─────────────────────────────────
print(f"\n[2] Building features ({BATCH_SIZE:,} customers/batch)...")

RECENCY_30 = CUTOFF - pl.duration(days=30)
shard_paths = []

for i in range(0, n_custs, BATCH_SIZE):
    batch_custs = all_custs[i: i + BATCH_SIZE]

    # Load EASE shards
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
    del ease_parts; gc.collect()

    # Load ALS shards (candidates only — scores NOT in FEAT_COLS)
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
    full_hist  = bt.select(["customer_id", "item_id"]).unique()
    cart_cands = (
        be.filter((pl.col("event_type") == "add_to_cart") & (pl.col("event_date") >= RECENCY_30))
        .select(["customer_id", "item_id"]).unique()
    )
    ease_cands = ease_batch.select(["customer_id", "item_id"])
    als_cands  = als_batch.select(["customer_id", "item_id"])
    cat_cands  = cust_top_cats.filter(pl.col("customer_id").is_in(batch_custs))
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
    for etype, days, col in [
        ("add_to_cart", 30, "cart30d"),
        ("view_item",   30, "view30d"),
    ]:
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

    # basket_cop_score = Σ basket_cnt for all (hist_item, target) pairs
    basket_raw = (
        cust_hist.join(
            cop_basket.rename({"item_A": "hist_item", "item_B": "item_id"}),
            on="hist_item"
        )
        .group_by(["customer_id", "item_id"])
        .agg(pl.col("basket_cnt").sum().cast(pl.Float32).alias("basket_cop_score"))
    )
    pairs = pairs.join(basket_raw, on=["customer_id", "item_id"], how="left")

    # Labels
    pairs = pairs.join(
        dec_labels.filter(pl.col("customer_id").is_in(batch_custs)),
        on=["customer_id", "item_id"], how="left"
    )

    # Fill nulls
    pairs = pairs.with_columns(
        *[pl.col(c).fill_null(9999 if c in ("days_since", "days_since_cat") else 0)
          for c in FEAT_COLS if c in pairs.columns],
        pl.col("label").fill_null(0),
    )
    for c in FEAT_COLS:
        if c not in pairs.columns:
            pairs = pairs.with_columns(pl.lit(0).cast(pl.Float32).alias(c))

    # SHARD CONTIGUITY FIX: sort by customer_id before write
    shard = SHARD_DIR / f"shard_{i:07d}.parquet"
    (pairs.sort("customer_id")
          .select(["customer_id"] + FEAT_COLS + ["label"])
          .write_parquet(str(shard)))
    shard_paths.append(shard)

    del bt, be, bc, full_hist, cart_cands, ease_cands, als_cands
    del cat_cands, alltime_cop_c, basket_cop_c, cust_hist, pop_df
    del pairs, last_p, tot, decay, cat_aff, days_cat
    del ease_batch, als_batch, alltime_raw, basket_raw
    gc.collect()

    pct = min(i + BATCH_SIZE, n_custs) / n_custs * 100
    print(f"  {pct:5.1f}%  shards={len(shard_paths)}  elapsed={time.time()-t0:.0f}s")

print(f"  Feature shards done: {len(shard_paths)}")

# ── 3. Memmap + train ────────────────────────────────────────
print("\n[3] Writing memmap...")
shard_paths = sorted(SHARD_DIR.glob("*.parquet"))
shard_rows, shard_groups, shard_custs = [], [], []
for sp in shard_paths:
    df  = pl.read_parquet(str(sp), columns=["customer_id"])
    grp = df.group_by("customer_id", maintain_order=True).agg(pl.len())["len"].to_numpy()
    shard_rows.append(int(grp.sum()))
    shard_groups.append(grp)
    shard_custs.append(df["customer_id"].unique(maintain_order=True).to_list())
    del df; gc.collect()

total_rows = sum(shard_rows)
N_FEAT     = len(FEAT_COLS)
print(f"  Total rows: {total_rows:,}  ~{total_rows*N_FEAT*4/1e9:.1f} GB")

MMAP_X = Path("cp_solution/phase10_output/train_X.mmap")
MMAP_Y = Path("cp_solution/phase10_output/train_y.mmap")
X_mm   = np.memmap(str(MMAP_X), dtype="float32", mode="w+", shape=(total_rows, N_FEAT))
y_mm   = np.memmap(str(MMAP_Y), dtype="int32",   mode="w+", shape=(total_rows,))

row_ptr = 0
for sp, n_rows in zip(shard_paths, shard_rows):
    df = pl.read_parquet(str(sp))
    X_mm[row_ptr:row_ptr+n_rows] = df[FEAT_COLS].to_numpy().astype(np.float32)
    y_mm[row_ptr:row_ptr+n_rows] = df["label"].to_numpy().astype(np.int32)
    row_ptr += n_rows
    del df; gc.collect()

X_mm.flush(); y_mm.flush()
print(f"  Memmap written. Elapsed: {time.time()-t0:.0f}s")

all_groups = np.concatenate(shard_groups)
all_custs2 = [c for custs in shard_custs for c in custs]
n_tr_g     = int(len(all_groups) * 0.8)
n_tr_rows  = int(all_groups[:n_tr_g].sum())

X_tr, X_va = X_mm[:n_tr_rows], X_mm[n_tr_rows:]
y_tr, y_va = y_mm[:n_tr_rows], y_mm[n_tr_rows:]
g_tr, g_va = all_groups[:n_tr_g], all_groups[n_tr_g:]

print(f"\n[4] Training LightGBM v7 ({N_FEAT} features, 1800 rounds, lr=0.02)...")
print(f"  Train: {X_tr.shape}  Val: {X_va.shape}  pos_tr={y_tr.sum():,}")

dtrain = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=FEAT_COLS, free_raw_data=False)
dval   = lgb.Dataset(X_va, label=y_va, group=g_va, reference=dtrain, free_raw_data=False)

model = lgb.train(
    {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "lambdarank_truncation_level": 30,
        "device": "gpu",
        "num_leaves": 127,
        "learning_rate": 0.02,
        "min_child_samples": 100,
        "min_sum_hessian_in_leaf": 10,
        "verbose": -1,
    },
    dtrain, num_boost_round=1800,
    valid_sets=[dval], valid_names=["valid"],
    callbacks=[lgb.log_evaluation(100), lgb.early_stopping(100, verbose=True)],
)
model.save_model(MODEL_OUT)
print(f"  Model saved: {MODEL_OUT}")

print("\n[5] Evaluating P@10...")
scores = model.predict(X_va)
starts = np.concatenate([[0], g_va.cumsum()[:-1]])
val_custs = all_custs2[n_tr_g:]

hits = total_pos = 0
for s, length in zip(starts, g_va):
    s, length = int(s), int(length)
    lab = y_va[s:s+length]
    sc  = scores[s:s+length]
    top = np.argsort(sc)[::-1][:TOP_K]
    hits      += int(lab[top].sum())
    total_pos += int(lab.sum())

n_val = len(val_custs)
print(f"\n{'='*60}")
print(f"Precision@10 : {hits/(n_val*TOP_K):.4f}")
print(f"Recall@10    : {hits/total_pos:.4f}" if total_pos else "N/A")
print(f"Val customers: {n_val:,}   Hits: {hits:,}")

print("\nFeature importance (gain):")
imp = sorted(zip(FEAT_COLS, model.feature_importance("gain")), key=lambda x: x[1], reverse=True)
for f, s in imp:
    bar = "█" * int(s / max(v for _, v in imp) * 30)
    print(f"  {f:<25} {s:>10.0f}  {bar}")

MMAP_X.unlink(missing_ok=True)
MMAP_Y.unlink(missing_ok=True)
print(f"\nTotal elapsed: {time.time()-t0:.0f}s")
