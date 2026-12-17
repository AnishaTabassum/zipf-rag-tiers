"""Experiment 3: Static Zipf-tiering (20% RAM / 30% SSD / 50% S3 by size).

Profiles the first PROFILE_WINDOW queries, ranks partitions by how often they
are probed, fills the RAM budget, then the SSD budget, and leaves the rest on
S3. Placement never changes afterwards, so it goes stale after the drift.

Budgets are now in MB (a share of the total index size), not a count of
partitions, so Exp 3 and Exp 4 use exactly the same capacity.
"""
import os
import numpy as np
import pandas as pd

import common as C

os.makedirs("results", exist_ok=True)

PROFILE_WINDOW = 500   # initial Pre-Drift queries used to profile placement
RAM_FRAC = 0.20        # RAM budget = 20% of total index MB
SSD_FRAC = 0.30        # SSD budget = 30% of total index MB (rest on S3)

print("Setup:", C.describe_setup())
print("1. Loading metadata, centroids, embeddings and workload stream...")
ws = C.load_workspace()
stream, total_mb = ws["stream"], ws["total_mb"]
ram_budget_mb, ssd_budget_mb = RAM_FRAC * total_mb, SSD_FRAC * total_mb

print(f"2. Computing static placement from the first {PROFILE_WINDOW} queries "
      f"(RAM {ram_budget_mb:.2f} MB / SSD {ssd_budget_mb:.2f} MB budgets)...")
access_counts = np.bincount(ws["probes"][:PROFILE_WINDOW].ravel(), minlength=ws["num_clusters"])
tier_map = C.build_tier_map_by_size(access_counts, ws["part_mb"], ram_budget_mb, ssd_budget_mb)

print("3. Provisioning partitions across RAM (/mnt/ram), SSD (/mnt/ssd) and S3 (port 9000)...")
s3 = C.connect_s3(ws)
store = C.TierStore(ws, tier_map, s3=s3)
ram_mb, ssd_mb, s3_mb = store.tier_mb()
counts = {t: sum(1 for v in tier_map.values() if v == t) for t in ("RAM", "SSD", "S3")}
print(f"   - Tier 1 (RAM): {counts['RAM']} partitions | {ram_mb:.2f} MB")
print(f"   - Tier 2 (SSD): {counts['SSD']} partitions | {ssd_mb:.2f} MB")
print(f"   - Tier 3 (S3) : {counts['S3']} partitions | {s3_mb:.2f} MB")

print(f"\n4. Running Exp 3: Static Zipf-Tiering on {len(stream)} queries (Drift at Q#{C.DRIFT_AT})...")
records = []
for step in range(len(stream)):
    rec, _ = C.run_query(ws, store, step)
    rec.update({"ram_mb": ram_mb, "ssd_mb": ssd_mb, "s3_mb": s3_mb})
    records.append(rec)
    if (step + 1) % 700 == 0:
        print(f"   [Exp 3: Static Zipf-Tiering] Completed {step + 1}/{len(stream)} queries...")
store.close()

csv_path = "results/exp3_static_tiering.csv"
df = pd.DataFrame(records)
df.to_csv(csv_path, index=False)

pre_df, post_df = df[df["phase"] == "Pre-Drift"], df[df["phase"] == "Post-Drift"]
storage_total, parts = C.storage_cost(ram_mb, ssd_mb, s3_mb)
api_all = C.get_cost(df["s3_hits"].mean())
api_pre = C.get_cost(pre_df["s3_hits"].mean())
api_post = C.get_cost(post_df["s3_hits"].mean())

print("\n================ EXPERIMENT 3: STATIC ZIPF-TIERING (20/30/50 by MB) ================")
print(f"Cost model               : {C.price_label()}, {C.QUERIES_PER_MONTH:,} queries/month")
print(f"Storage Footprint        : RAM {ram_mb:.2f} MB | SSD {ssd_mb:.2f} MB | S3 {s3_mb:.2f} MB")
print(f"Monthly Storage Cost     : ${storage_total:.3f}/mo (RAM ${parts['RAM']:.3f} + SSD ${parts['SSD']:.3f} + S3 ${parts['S3']:.3f})")
print(f"S3 GET Cost              : ${api_all:.3f}/mo overall (Pre: ${api_pre:.3f} | Post: ${api_post:.3f})")
print(f"Total Monthly Cost       : ${storage_total + api_all:.3f} / month")
for line in C.latency_lines(df):
    print(line)
for label, sub in (("Overall", df), ("Pre-Drift", pre_df), ("Post-Drift", post_df)):
    r, s, o = C.hit_pct(sub)
    print(f"Tier Hit % ({label:<10}): RAM {r:.1f}% | SSD {s:.1f}% | S3 {o:.1f}%")
print(f"Mean Recall@10           : {df['recall_10'].mean():.4f}")
print(f"Saved CSV                : {csv_path}")
