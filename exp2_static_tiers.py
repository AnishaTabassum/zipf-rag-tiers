"""Experiment 2: Full SSD (2A) and Full S3 object storage (2B).

Runs the same query stream as Experiment 1 with every partition on one tier.
Measurement switches (RESIDENT_RAM, PARALLEL_FETCH, LEGACY_PRICES) are
described in common.py.
"""
import os
import numpy as np
import pandas as pd

import common as C

os.makedirs("results", exist_ok=True)
print("Setup:", C.describe_setup())

print("1. Loading metadata, centroids, embeddings and workload stream...")
ws = C.load_workspace()
stream = ws["stream"]

print("2. Connecting to S3 object storage (port 9000) and uploading partitions...")
s3 = C.connect_s3(ws)


def run_benchmark(tier_name, tier, csv_path):
    store = C.TierStore(ws, {cid: tier for cid in ws["part_path"]}, s3=s3)
    print(f"\n3. Running {tier_name} on {len(stream)} queries (Drift at Q#{C.DRIFT_AT})...")
    records = []
    for step in range(len(stream)):
        records.append(C.run_query(ws, store, step)[0])
        if (step + 1) % 700 == 0:
            print(f"   [{tier_name}] Completed {step + 1}/{len(stream)} queries...")
    store.close()
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    return df


def print_summary(title, cost_str, df):
    print(f"\n================ {title} ================")
    print(f"Monthly Cost             : {cost_str}")
    for line in C.latency_lines(df):
        print(line)
    print(f"Mean Recall@10           : {df['recall_10'].mean():.4f}")
    print("=" * (34 + len(title)))


df_ssd = run_benchmark("Exp 2A: Full SSD", "SSD", "results/exp2_full_ssd.csv")
df_s3 = run_benchmark("Exp 2B: Full Object Storage (S3)", "S3", "results/exp2_full_s3.csv")

total_mb = ws["total_mb"]
ssd_cost, _ = C.storage_cost(0.0, total_mb, 0.0)
s3_storage_cost, _ = C.storage_cost(0.0, 0.0, total_mb)
s3_req_cost = C.get_cost(df_s3["s3_hits"].mean())

print(f"\nCost model: {C.price_label()}, {C.QUERIES_PER_MONTH:,} queries/month")
print_summary("EXPERIMENT 2A: FULL SSD", f"${ssd_cost:.3f} / month", df_ssd)
print_summary(
    "EXPERIMENT 2B: FULL S3",
    f"${s3_storage_cost + s3_req_cost:.3f} / month (storage ${s3_storage_cost:.3f} + GETs ${s3_req_cost:.3f})",
    df_s3,
)
