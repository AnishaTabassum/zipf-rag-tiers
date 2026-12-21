"""Experiment 1: Full RAM baseline (every partition in the RAM tier).

Also creates the workload stream (shared by every experiment; see common.make_stream).
Measurement switches (RESIDENT_RAM, PARALLEL_FETCH, LEGACY_PRICES) are
described in common.py.
"""
import os
import numpy as np
import pandas as pd

import common as C

print("Setup:", C.describe_setup())

print("1. Loading metadata, centroids, embeddings and workload stream...")
ws = C.load_workspace()
stream = ws["stream"]

print(f"2. Placing all {ws['num_clusters']} partitions in the RAM tier...")
store = C.TierStore(ws, {cid: "RAM" for cid in ws["part_path"]})

# Warm-up (not recorded)
for step in range(5):
    C.run_query(ws, store, step)

print(f"3. Running Experiment 1 (Full RAM) on {len(stream)} queries (Drift at Q#{C.DRIFT_AT})...")
records = [C.run_query(ws, store, step)[0] for step in range(len(stream))]
store.close()

df = pd.DataFrame(records)
df.to_csv(C.result_path("exp1_full_ram.csv"), index=False)

total_cost, _ = C.storage_cost(ws["total_mb"], 0.0, 0.0)
print("\n================ EXPERIMENT 1: FULL RAM BASELINE ================")
print(f"Total Vector Data in RAM : {ws['total_mb']:.2f} MB ({ws['num_clusters']}/{ws['num_clusters']} partitions)")
print(f"Monthly Cost             : ${total_cost:.3f} / month ({C.price_label()})")
for line in C.latency_lines(df):
    print(line)
print(f"Mean Recall@10           : {df['recall_10'].mean():.4f}")
print("=================================================================")
