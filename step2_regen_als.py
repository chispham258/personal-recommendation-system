"""
Phase 10 Step 0b: Regenerate ALS with full Jan-Dec 2025 history.
HISTORY_END = 2026-01-01 — includes December purchases.
Output: cp_solution/als_shards_full_2026_01_01/
"""
import gc
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

HISTORY_END  = "2026-01-01"
N_FACTORS    = 128
N_ITERS      = 20
ALS_REG      = 0.01
TOP_ALS      = 150
BATCH_SIZE   = 50_000
SCORE_BATCH  = 2048
USER_BATCH   = 2048
ITEM_BATCH   = 32
ALS_DIR      = Path("cp_solution/als_shards_full_2026_01_01")

t0 = time.time()
print("=" * 60)
print(f"Phase 10 Step 0b: ALS regen (cutoff {HISTORY_END})")
print("=" * 60)

ALS_DIR.mkdir(parents=True, exist_ok=True)

print("\n[1] Loading transactions (full Jan-Dec 2025)...")
hist_txn = (
    pl.scan_parquet("Datasets/transaction_full_2025.parquet")
    .filter(pl.col("updated_date") < pl.lit(HISTORY_END).str.to_datetime())
    .select(["customer_id","item_id"])
    .collect()
)
print(f"  Rows: {len(hist_txn):,}  elapsed={time.time()-t0:.0f}s")

print("\n[2] Building index maps...")
all_customers = hist_txn["customer_id"].unique().sort().to_list()
all_items     = hist_txn["item_id"].unique().sort().to_list()
cust2idx      = {c: i for i, c in enumerate(all_customers)}
item2idx      = {it: i for i, it in enumerate(all_items)}
idx2item      = {i: it for it, i in item2idx.items()}
n_users, n_items = len(all_customers), len(all_items)
print(f"  Users: {n_users:,}  Items: {n_items:,}")

print("\n[3] Building sparse binary matrix...")
dedup = hist_txn.select(["customer_id","item_id"]).unique()
rows  = np.array([cust2idx[c] for c in dedup["customer_id"].to_list()], dtype=np.int32)
cols  = np.array([item2idx[i] for i in dedup["item_id"].to_list()], dtype=np.int32)
vals  = np.ones(len(rows), dtype=np.float32)
X     = sp.csr_matrix((vals, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)
Xt    = X.T.tocsr()
del dedup, rows, cols, vals, hist_txn; gc.collect()
print(f"  X: {X.shape}  nnz={X.nnz:,}")

print(f"\n[4] ALS training ({N_ITERS} iters)...")
device = torch.device("cuda")
rng    = np.random.default_rng(42)
U = rng.standard_normal((n_users, N_FACTORS)).astype(np.float32) * 0.01
V = rng.standard_normal((n_items, N_FACTORS)).astype(np.float32) * 0.01

def als_update(X_csr, fixed, reg, batch):
    n_rows    = X_csr.shape[0]
    F         = fixed.shape[1]
    fixed_gpu = torch.tensor(fixed, device=device)
    FtF       = fixed_gpu.T @ fixed_gpu
    FtF      += reg * torch.eye(F, device=device)
    FtF_inv   = torch.linalg.inv(FtF)
    result    = np.zeros((n_rows, F), dtype=np.float32)
    for s in range(0, n_rows, batch):
        e = min(s + batch, n_rows)
        x = torch.tensor(X_csr[s:e].toarray(), device=device)
        result[s:e] = (x @ fixed_gpu @ FtF_inv).cpu().numpy()
        del x
    torch.cuda.empty_cache()
    del fixed_gpu, FtF, FtF_inv
    return result

for it in range(N_ITERS):
    U = als_update(X,  V, ALS_REG, batch=USER_BATCH)
    V = als_update(Xt, U, ALS_REG, batch=ITEM_BATCH)
    gpu_mb = torch.cuda.memory_allocated() / 1e6
    print(f"  iter {it+1}/{N_ITERS}  GPU={gpu_mb:.0f}MB  elapsed={time.time()-t0:.0f}s")

del X, Xt; gc.collect()
print(f"  ALS done. U:{U.shape}  V:{V.shape}")

print(f"\n[5] Scoring + writing {n_users//BATCH_SIZE+1} shards...")
V_gpu = torch.tensor(V, device=device)

for cust_start in range(0, n_users, BATCH_SIZE):
    cust_end    = min(cust_start + BATCH_SIZE, n_users)
    batch_custs = all_customers[cust_start:cust_end]
    batch_size  = cust_end - cust_start

    all_topk_items  = np.empty((batch_size, TOP_ALS), dtype=np.int32)
    all_topk_scores = np.empty((batch_size, TOP_ALS), dtype=np.float32)

    for sub in range(0, batch_size, SCORE_BATCH):
        sub_end  = min(sub + SCORE_BATCH, batch_size)
        u_gpu    = torch.tensor(U[cust_start+sub:cust_start+sub_end], device=device)
        scores   = (u_gpu @ V_gpu.T).cpu().numpy()
        del u_gpu; torch.cuda.empty_cache()

        topk_idx = np.argpartition(scores, -TOP_ALS, axis=1)[:, -TOP_ALS:]
        for row_i in range(len(topk_idx)):
            idx   = topk_idx[row_i]
            sc    = scores[row_i, idx]
            order = np.argsort(sc)[::-1]
            all_topk_items [sub+row_i] = idx[order]
            all_topk_scores[sub+row_i] = sc[order]
        del scores, topk_idx

    cust_ids = np.repeat(batch_custs, TOP_ALS)
    item_ids = [idx2item[j] for j in all_topk_items.ravel()]
    sc_flat  = all_topk_scores.ravel()
    rank_col = np.tile(np.arange(1, TOP_ALS+1), batch_size)

    shard_df = pl.DataFrame({
        "customer_id": pl.Series(cust_ids, dtype=pl.Int32),
        "item_id":     item_ids,
        "als_score":   pl.Series(sc_flat, dtype=pl.Float32),
        "als_rank":    pl.Series(rank_col, dtype=pl.Int16),
    })
    shard_path = ALS_DIR / f"shard_{cust_start:07d}.parquet"
    shard_df.write_parquet(str(shard_path))
    del shard_df, cust_ids, item_ids, sc_flat, rank_col; gc.collect()

    pct = cust_end / n_users * 100
    print(f"  {pct:5.1f}%  shard={shard_path.name}  elapsed={time.time()-t0:.0f}s")

del V_gpu, U, V; torch.cuda.empty_cache(); gc.collect()
n_shards = len(list(ALS_DIR.glob("*.parquet")))
print(f"\nDone. {n_shards} shards → {ALS_DIR}/  elapsed={time.time()-t0:.0f}s")
