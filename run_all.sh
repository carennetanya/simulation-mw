#!/usr/bin/env bash
# run_all.sh - reproduces every result of Chapter 4 of the report, in this order.
# Settings of the main model (defaults of all scripts): 4 pickers, 1 order start station, 1 packing station,
# batch picking with 4 orders per batch, extra picking steps 1, 0, 2 on rack level 1, 2, 3, 100 test orders per wave, 20 splits,
# k* = 5 clusters (manual_sim.K_STAR), LAM = 3.2 (studies20.LAM).
# Output: tables -> results/txt, all runs -> results/csv, figures -> figures.
# JOBS = number of splits that run in parallel (set it to the number of CPU cores).
set -e
JOBS=${JOBS:-4}
T=results/txt
mkdir -p results/csv results/txt figures
python verify_hand.py                   > $T/out_verify.txt          # simulation checked against hand calculations
python wave_examples.py                 > $T/out_wave_examples.txt   # the 100-order test wave of split 0 (Table 4.7)
python pick_examples.py                 > $T/out_pick_examples.txt   # the 100-order wave in single order picking and in batch picking (Tables 4.8 and 4.9)
python single_vs_batch_example.py      > $T/out_single_vs_batch.txt # same 4 orders: single order vs batch picking (Figure 3.2)
python choose_k.py         --jobs $JOBS > $T/out_choose_k.txt        # number of clusters k* (validation orders)
python lam_validation.py   --jobs $JOBS > $T/out_lam_validation.txt  # pair weight LAM of RL v2 (validation orders)
python studies20.py        --jobs $JOBS > $T/out_studies20.txt       # Q1, Q2, Q3 (storage, picking, storage x picking)
python compare_rl.py                    > $T/out_compare_rl.txt      # paired tests between the storage plans
python combined20.py       --jobs $JOBS > $T/out_combined20.txt      # combined operating policies A-E
python extra_tables.py                  > $T/out_extra_tables.txt    # p-values against the baseline (random + single order FCFS)
python sensitivity_level.py --jobs $JOBS > $T/out_sensitivity.txt    # extra picking steps per rack level
python sens_rl.py          --jobs $JOBS > $T/out_sens_rl.txt         # RL v2 parameters (alpha, gamma, epsilon)
python sens_rlpick.py      --jobs $JOBS > $T/out_sens_rlpick.txt     # RL picking rule (reward weight w, training waves)
python batching_vs_exact.py             > $T/out_exact.txt           # heuristics vs exact batching and exact TSP
python snapshot.py --time 300                                        # figures/fig_snapshot.png
python fig_plans.py                                                  # figures/fig_plans.png, fig_traffic.png, fig_k_lam.png
python sku_classes.py                   > $T/out_sku_classes.txt     # Tables A.9-A.11 (frequency classes, clusters, all SKUs)
