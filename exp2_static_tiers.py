"""Experiment 2: Full SSD (2A) and Full S3 object storage (2B).

Runs the same query stream as Experiment 1 with every partition on one tier.
Measurement switches (RESIDENT_RAM, PARALLEL_FETCH, LEGACY_PRICES) are
described in common.py.

Options (environment variables):
  EXP2_TIERS=ssd,s3        which baselines to run
  FULL_S3_MAX_QUERIES=0    run Full S3 on only the first N queries of the
                           stream (0 = all). Full S3 sends nprobe GETs per
                           query, so on large datasets this keeps it inside a
                           free object-storage request allowance.
"""
import os
import numpy as np
import pandas as pd

import common as C

print("Setup:", C.describe_setup())

print("1. Loading metadata, centroids, embeddings and workload stream...")
ws = C.load_workspace()
stream = ws["stream"]

TIERS = [t.strip().lower() for t in os.environ.get("EXP2_TIERS", "ssd,s3").split(",") if t.strip()]
FULL_S3_MAX_QUERIES = int(os.environ.get("FULL_S3_MAX_QUERIES", "0"))

print("2. Connecting to object storage and uploading partitions (first run only)...")
s3 = C.connect_s3(ws) if "s3" in TIERS else None


def run_benchmark(tier_name, tier, csv_path, n_queries=None):
    n_queries = n_queries or len(stream)
    store = C.TierStore(ws, {cid: tier for cid in ws["part_path"]}, s3=s3)
    print(f"\n3. Running {tier_name} on {n_queries} queries (Drift at Q#{C.DRIFT_AT})...")
    records = []
    for step in range(n_queries):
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


df_ssd = run_benchmark("Exp 2A: Full SSD", "SSD", C.result_path("exp2_full_ssd.csv")) if "ssd" in TIERS else None
n_s3 = min(FULL_S3_MAX_QUERIES or len(stream), len(stream))
df_s3 = run_benchmark("Exp 2B: Full Object Storage (S3)", "S3", C.result_path("exp2_full_s3.csv"), n_s3) if "s3" in TIERS else None

total_mb = ws["total_mb"]
ssd_cost, _ = C.storage_cost(0.0, total_mb, 0.0)
s3_storage_cost, _ = C.storage_cost(0.0, 0.0, total_mb)
s3_req_cost = C.get_cost(df_s3["s3_hits"].mean()) if df_s3 is not None else 0.0

print(f"\nCost model: {C.price_label()}, {C.QUERIES_PER_MONTH:,} queries/month")
if df_ssd is not None:
    print_summary("EXPERIMENT 2A: FULL SSD", f"${ssd_cost:.3f} / month", df_ssd)
if df_s3 is not None:
    if n_s3 < len(stream):
        print(f"\nNote: Full S3 ran on the first {n_s3} of {len(stream)} queries (FULL_S3_MAX_QUERIES); "
              f"post-drift figures are empty when that is before the drift.")
    print_summary(
        "EXPERIMENT 2B: FULL S3",
        f"${s3_storage_cost + s3_req_cost:.3f} / month (storage ${s3_storage_cost:.3f} + GETs ${s3_req_cost:.3f})",
        df_s3,
    )
