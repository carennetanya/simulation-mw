# Warehouse simulation: storage location assignment and order picking

Discrete-event simulation (Python) of a manual picker-to-parts warehouse with 15 racks,
91 sections, 546 slots (3 rack levels x 2 slots per section), 4 pickers, one order start
station and one packing station. Order data: Instacart (top 546 products, first 60,000 orders,
files in `archive/`).

Storage policies: random (baseline), frequency (ABC), data mining (hierarchical clustering
and K-means on co-purchase), reinforcement learning (RL v1 constructive, RL v2 improvement).

Picking policies:
- single order picking: one order per tour, orders released by FCFS, SPT or a learned RL rule;
- batch picking: 4 orders per batch, batches formed by FCFS, similarity, section or an
  optimized (local search) rule; one route (TSP) per batch.

## Files

| File | Content |
|---|---|
| `wh_sim.py` | layout, distances, TSP routing |
| `manual_sim.py` | event simulation of the pickers, batching, assignment, sequencing, k selection |
| `instacart_patch.py` | data loading and train/test splits |
| `kmeans_plan.py` | K-means storage plan |
| `rl_storage.py`, `rl2.py` | RL v1 and RL v2 storage plans |
| `rl_pick.py` | RL picking rule (FCFS / SPT / LPT choice) |
| `studies20.py` | main experiment, 20 splits (Q1 storage, Q2 picking, Q3 storage x picking) |
| `choose_k.py`, `lam_validation.py` | choice of the number of clusters k (k* = 5) and of the co-purchase weight LAM of RL v2 (3.2) |
| `combined20.py`, `compare_rl.py`, `extra_tables.py` | combined policies and paired t-tests |
| `sensitivity_level.py`, `sens_rl.py`, `sens_rlpick.py` | sensitivity analyses |
| `batching_vs_exact.py` | heuristics compared with exact batching / exact TSP |
| `verify_hand.py` | simulation checked against hand calculations |
| `wave_examples.py` | the 100-order test wave of a split, with three example orders |
| `pick_examples.py` | the 100-order wave of split 0 in single order picking (SKUs per tour) and in batch picking (orders and SKUs per batch) (Tables 4.8 and 4.9) |
| `single_vs_batch_example.py` | the same four orders picked as single orders and as one batch (Figure 3.2) |
| `snapshot.py`, `fig_plans.py`, `visual_manual.py` | figures and animation |
| `sku_classes.py` | frequency classes and data-mining clusters of the 546 SKUs (Appendix A) |

## Running

```bash
pip install numpy scipy matplotlib
JOBS=4 bash run_all.sh
```

`JOBS` is the number of splits run in parallel. Each script writes its tables to
`results/txt/out_*.txt` and the raw results per split to `results/csv/*_runs.csv`.

## Folders

| Folder | Content |
|---|---|
| `archive/` | Instacart data (`order_products__train.csv`, `products.csv`) |
| `results/csv/` | raw results, one row per split / policy (`*_runs.csv`, `batching_vs_exact.csv`) |
| `results/txt/` | printed tables of every script (`out_*.txt`), the source of the tables in the report |
| `figures/` | figures of the report (`fig_*.png`) |
| `report/` | the report (Word and PDF) |
| root | Python scripts and `run_all.sh` |
