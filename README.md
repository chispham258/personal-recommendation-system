# Retail Recommender — Phase 10 Solution (P@10 = 0.0913)

**Task:** Predict top-10 items each customer will purchase in January 2026  
**Metric:** Precision@10  
**Score:** 0.0913 (private leaderboard)

---

## Requirements

```
Python 3.10+
polars, numpy, lightgbm (GPU build), implicit (GPU), scipy, torch
GPU with ≥40GB VRAM (A100 80GB used)
RAM ≥62GB
```

---

## Data

Place these files in `Datasets/` relative to repo root:

| File | Description |
|------|-------------|
| `transaction_full_2025.parquet` | 41.5M purchase transactions, Jan–Dec 2025 |
| `event_full_2025.parquet` | 30.3M view/add_to_cart events |
| `items.parquet` | Item metadata (category, brand, price) |

---

## Architecture

```
Datasets/
    │
    ▼
[Step 1+2] Artifact Generation
    ├── EASE (λ=15) collaborative filter → 61 parquet shards
    ├── ALS (128 factors) embeddings    → 61 parquet shards
    └── Item-item co-purchase tables    → basket + alltime parquets
    │
    ▼
[Step 3] Training (train on Nov 2025 labels, val on Dec 2025)
    ├── Build (customer, candidate_item) pairs per batch
    ├── Compute 17 features per pair → float32 memmap (1.18B rows)
    └── LightGBM GPU lambdarank → lgbm_ranker_v7.txt
    │
    ▼
[Step 4] Prediction (full Jan-Dec 2025 history → Jan 2026 submission)
    ├── Same candidate generation + feature pipeline
    └── submission_v7.pkl  →  dict[customer_id → list[10 item_id]]
```

### Candidate sources (per customer)
- Full purchase history
- EASE top-300 (personalized collaborative filter)
- ALS top-150 (matrix factorization, candidates only)
- Add-to-cart events last 30 days
- Item-item co-purchase expansion (top-30 per history item)
- Global popular top-100 (cold-start fallback)

### 17 features (ranked by gain in final model)

| Feature | Description |
|---------|-------------|
| `days_since` | Days since customer last bought this item |
| `decay_score` | Σ exp(−days/14) over purchases — exponential recency |
| `cust_depth` | Customer total purchase count (all items) |
| `alltime_cop_norm` | Alltime co-purchase score / √(cust_depth) |
| `total_cnt` | Customer purchase count for this specific item |
| `item_cnt` | Global purchase count for item |
| `ease_score` | EASE predicted score (λ=15) |
| `item_buyers` | Unique buyers of item globally |
| `ease_rank` | Rank of item in customer's EASE scores |
| `view30d` | Customer view events for item, last 30d |
| `days_since_cat` | Days since customer bought anything in item's category |
| `price_affinity` | customer_median_price / item_price, clipped [0,10] |
| `basket_cop_score` | Σ basket co-count across customer history |
| `ease_x_decay` | ease_score × decay_score (interaction) |
| `alltime_cop_raw` | Raw alltime co-purchase count |
| `cat_cnt` | Customer purchase count in item's category |
| `cart30d` | Customer add_to_cart events for item, last 30d |

### LightGBM config
- `objective=lambdarank`, `lambdarank_truncation_level=30`
- `device=gpu`, `num_leaves=127`, `lr=0.02`
- `num_boost_round=1800`, `early_stopping=100`
- Training rows: 1.18B (94 shards, float32 memmap)

---

## How to Run

All scripts run from **repo root** (not from `solution/`).

### Full pipeline (from scratch)

```bash
# Step 1: Generate EASE + co-purchase artifacts (~25 min)
python -u solution/step1_regen_ease_cop.py

# Step 2: Generate ALS artifacts (~70 min, GPU)
python -u solution/step2_regen_als.py

# Step 3: Build shards + train LightGBM (~4 hr, GPU)
python -u solution/step3_train.py

# Step 4: Generate submission (~3 hr)
python -u solution/step4_predict.py
```

Output: `cp_solution/submission_v7.pkl`

### Predict only (artifacts + model already exist)

Skip steps 1–3 if artifacts are present:
- `cp_solution/ease_shards_full_2026_01_01/` (61 shards)
- `cp_solution/als_shards_full_2026_01_01/` (61 shards)
- `cp_solution/cop_tables_full_2026_01_01/` (2 parquets)
- `cp_solution/phase10_output/lgbm_ranker_v7.txt`

```bash
python -u solution/step4_predict.py
```

### With conda env

```bash
/path/to/conda run --no-capture-output -n <env> python -u solution/step3_train.py
```

---

## Key Engineering Notes

**Memmap training:** 1.18B × 17 features won't fit in 62GB RAM as dense array. Features written to `float32` disk-backed numpy memmap; LightGBM reads sequentially during histogram construction.

**Shard sort (critical):** Each training shard is sorted by `customer_id` before write. LightGBM lambdarank requires all rows belonging to the same query (customer) to be contiguous — violating this corrupts gradient computation.

**Artifact freshness:** EASE, ALS, and co-purchase tables are built with `HISTORY_END=2026-01-01` (full Jan–Dec 2025). Using stale artifacts (missing December) degrades collaborative filter quality for Jan 2026 prediction.

---

## Output Format

```python
import pickle
submission = pickle.load(open("cp_solution/submission_v7.pkl", "rb"))
# submission: dict[str, list[str]]
# len(submission) == 3_020_253
# len(submission[customer_id]) == 10
```
