"""
Phase 10 Step 0a: Regenerate EASE + COP with full Jan-Dec 2025 history.
HISTORY_END = 2026-01-01 — includes December purchases.
Builds XtX once, extracts both COP tables and EASE item weights from it.

Output:
  cp_solution/ease_shards_full_2026_01_01/   EASE λ=15, top-300
  cp_solution/cop_tables_full_2026_01_01/    cop_table_alltime.parquet
                                              cop_table_basket.parquet
"""
import gc
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

HISTORY_END  = "2026-01-01"      # full Jan-Dec 2025
EASE_LAMBDA  = 15.0
TOP_EASE     = 300
TOP_COP      = 30
BATCH_SIZE   = 50_000
SCORE_BATCH  = 4096
EASE_DIR     = Path("cp_solution/ease_shards_full_2026_01_01")
COP_DIR      = Path("cp_solution/cop_tables_full_2026_01_01")

t0 = time.time()
print("=" * 60)
print(f"Phase 10 Step 0a: EASE + COP regen (cutoff {HISTORY_END})")
print("=" * 60)

EASE_DIR.mkdir(parents=True, exist_ok=True)
COP_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Load full Jan-Dec 2025 transactions ───────────────────
print("\n[1] Loading transactions (full Jan-Dec 2025)...")
hist_txn = (
    pl.scan_parquet("Datasets/transaction_full_2025.parquet")
    .filter(pl.col("updated_date") < pl.lit(HISTORY_END).str.to_datetime())
    .select(["customer_id","item_id","updated_date"])
    .collect()
)
print(f"  Rows: {len(hist_txn):,}  elapsed={time.time()-t0:.0f}s")

# ── 2. Build index maps ──────────────────────────────────────
print("\n[2] Building index maps...")
all_customers = hist_txn["customer_id"].unique().sort().to_list()
all_items     = hist_txn["item_id"].unique().sort().to_list()
cust2idx      = {c: i for i, c in enumerate(all_customers)}
item2idx      = {it: i for i, it in enumerate(all_items)}
idx2item      = {i: it for it, i in item2idx.items()}
n_users, n_items = len(all_customers), len(all_items)
print(f"  Users: {n_users:,}  Items: {n_items:,}")

# ── 3. Build sparse matrices ─────────────────────────────────
print("\n[3] Building sparse matrices...")
dedup = hist_txn.select(["customer_id","item_id"]).unique()
rows_bin = np.array([cust2idx[c] for c in dedup["customer_id"].to_list()], dtype=np.int32)
cols_bin = np.array([item2idx[i] for i in dedup["item_id"].to_list()], dtype=np.int32)
vals_bin = np.ones(len(rows_bin), dtype=np.float32)
X_bin    = sp.csr_matrix((vals_bin, (rows_bin, cols_bin)), shape=(n_users, n_items), dtype=np.float32)

# Weighted (log1p) for EASE
agg = hist_txn.group_by(["customer_id","item_id"]).agg(pl.len().alias("cnt"))
rows_w = np.array([cust2idx[c] for c in agg["customer_id"].to_list()], dtype=np.int32)
cols_w = np.array([item2idx[i] for i in agg["item_id"].to_list()], dtype=np.int32)
vals_w = np.log1p(agg["cnt"].to_numpy()).astype(np.float32)
X      = sp.csr_matrix((vals_w, (rows_w, cols_w)), shape=(n_users, n_items), dtype=np.float32)

del agg, rows_bin, cols_bin, vals_bin, rows_w, cols_w, vals_w, dedup; gc.collect()
print(f"  X (weighted): {X.shape}  nnz={X.nnz:,}")
print(f"  X_bin: nnz={X_bin.nnz:,}  elapsed={time.time()-t0:.0f}s")

# ── 4. Build XtX (shared for both EASE and COP) ─────────────
print(f"\n[4] Computing XtX (binary, for COP)...")
XtX_bin_np = (X_bin.T @ X_bin).toarray().astype(np.float32)  # (n_items × n_items)
print(f"  XtX_bin: {XtX_bin_np.shape}  elapsed={time.time()-t0:.0f}s")

print(f"\n[5] Computing XtX (weighted, for EASE)...")
XtX_np = (X.T @ X).toarray().astype(np.float32)
print(f"  XtX: {XtX_np.shape}  elapsed={time.time()-t0:.0f}s")

# ── 5. COP tables from binary XtX ────────────────────────────
print(f"\n[6] Extracting COP tables...")

# Alltime co-purchase: top-30 per item from binary XtX
item_A_list, item_B_list, cnt_list = [], [], []
XtX_bin_lil = sp.lil_matrix(XtX_bin_np)
for i in range(n_items):
    row   = np.array(XtX_bin_lil.data[i], dtype=np.float32)
    cols_ = np.array(XtX_bin_lil.rows[i], dtype=np.int32)
    mask  = cols_ != i
    row, cols_ = row[mask], cols_[mask]
    if len(row) == 0:
        continue
    topk  = min(TOP_COP, len(row))
    order = np.argpartition(row, -topk)[-topk:]
    order = order[np.argsort(row[order])[::-1]]
    for j, sc in zip(cols_[order], row[order]):
        item_A_list.append(idx2item[i])
        item_B_list.append(idx2item[j])
        cnt_list.append(int(sc))
    if i % 2000 == 0:
        print(f"  alltime COP: {i}/{n_items}  elapsed={time.time()-t0:.0f}s")

alltime_cop = pl.DataFrame({
    "item_A": item_A_list,
    "item_B": item_B_list,
    "alltime_cnt": pl.Series(cnt_list, dtype=pl.Int32),
})
alltime_cop.write_parquet(str(COP_DIR / "cop_table_alltime.parquet"))
print(f"  alltime COP: {len(alltime_cop):,} rows → {COP_DIR}/cop_table_alltime.parquet")
del item_A_list, item_B_list, cnt_list, XtX_bin_lil, XtX_bin_np, alltime_cop; gc.collect()

# Basket co-purchase: same-date same-customer pairs
print("  Building basket co-purchase...")
basket = (
    hist_txn.join(hist_txn.rename({"item_id": "item_B"}), on=["customer_id","updated_date"])
    .filter(pl.col("item_id") != pl.col("item_B"))
    .group_by(["item_id","item_B"])
    .agg(pl.len().cast(pl.Int32).alias("basket_cnt"))
)
basket_top = (
    basket.sort(["item_id","basket_cnt"], descending=[False, True])
    .group_by("item_id", maintain_order=False)
    .agg([pl.col("item_B").head(TOP_COP), pl.col("basket_cnt").head(TOP_COP)])
    .explode(["item_B","basket_cnt"])
    .rename({"item_id": "item_A"})
)
basket_top.write_parquet(str(COP_DIR / "cop_table_basket.parquet"))
print(f"  basket COP: {len(basket_top):,} rows → {COP_DIR}/cop_table_basket.parquet")
del basket, basket_top; gc.collect()
print(f"  COP tables done. elapsed={time.time()-t0:.0f}s")

# ── 6. EASE on GPU from weighted XtX ─────────────────────────
print(f"\n[7] EASE on GPU (lambda={EASE_LAMBDA})...")
device = torch.device("cuda")
XtX    = torch.tensor(XtX_np, device=device); del XtX_np; gc.collect()
XtX.diagonal().add_(EASE_LAMBDA)
P      = torch.linalg.inv(XtX); del XtX; torch.cuda.empty_cache()
diag_P = P.diagonal().clone()
B      = P / (-diag_P.unsqueeze(0))
B.diagonal().zero_()
del P, diag_P; torch.cuda.empty_cache(); gc.collect()
print(f"  B: {B.shape}  GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ── 7. Score + write EASE shards ─────────────────────────────
print(f"\n[8] Scoring {n_users:,} users → EASE shards...")
for cust_start in range(0, n_users, BATCH_SIZE):
    cust_end    = min(cust_start + BATCH_SIZE, n_users)
    batch_custs = all_customers[cust_start:cust_end]
    batch_size  = cust_end - cust_start

    all_topk_items  = np.empty((batch_size, TOP_EASE), dtype=np.int32)
    all_topk_scores = np.empty((batch_size, TOP_EASE), dtype=np.float32)

    for sub_start in range(0, batch_size, SCORE_BATCH):
        sub_end  = min(sub_start + SCORE_BATCH, batch_size)
        x_np     = X[cust_start + sub_start : cust_start + sub_end].toarray().astype(np.float32)
        x_gpu    = torch.tensor(x_np, device=device)
        scores   = (x_gpu @ B).cpu().numpy()
        del x_np, x_gpu; torch.cuda.empty_cache()

        topk_idx = np.argpartition(scores, -TOP_EASE, axis=1)[:, -TOP_EASE:]
        for row_i in range(len(topk_idx)):
            idx   = topk_idx[row_i]
            sc    = scores[row_i, idx]
            order = np.argsort(sc)[::-1]
            all_topk_items [sub_start + row_i] = idx[order]
            all_topk_scores[sub_start + row_i] = sc[order]
        del scores, topk_idx

    cust_ids = np.repeat(batch_custs, TOP_EASE)
    item_ids = [idx2item[j] for j in all_topk_items.ravel()]
    sc_flat  = all_topk_scores.ravel()
    rank_col = np.tile(np.arange(1, TOP_EASE + 1), batch_size)

    shard_df = pl.DataFrame({
        "customer_id": pl.Series(cust_ids, dtype=pl.Int32),
        "item_id":     item_ids,
        "ease_score":  pl.Series(sc_flat, dtype=pl.Float32),
        "ease_rank":   pl.Series(rank_col, dtype=pl.Int16),
    })
    shard_path = EASE_DIR / f"shard_{cust_start:07d}.parquet"
    shard_df.write_parquet(str(shard_path))
    del shard_df, cust_ids, item_ids, sc_flat, rank_col; gc.collect()

    pct = cust_end / n_users * 100
    print(f"  {pct:5.1f}%  shard={shard_path.name}  elapsed={time.time()-t0:.0f}s")

del B, X, X_bin; torch.cuda.empty_cache(); gc.collect()
n_ease = len(list(EASE_DIR.glob("*.parquet")))
n_cop  = len(list(COP_DIR.glob("*.parquet")))
print(f"\nDone. EASE: {n_ease} shards  COP: {n_cop} tables  elapsed={time.time()-t0:.0f}s")
print(f"  {EASE_DIR}/")
print(f"  {COP_DIR}/")
