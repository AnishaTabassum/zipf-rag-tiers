"""LEGACY - not used by Experiments 1-4.

This early script builds its own 10,000-query trace (Zipf s=1.0, top-5 / rank 60-64
swap) and a tier_config.json with a SIMULATED S3 latency (28 ms + 8 ms/MB).
Neither output is read by exp1-exp4. The experiments use the stream generated
in common.py (Zipf alpha=1.2, whole ranking rotated by 50 at query 1750) and
measure real tier reads. Describe that workload, not this one, in reports.
Kept only for history; you do not need to run it.
"""
import json
import time
import numpy as np
import pandas as pd

SEED = 42
N_PARTITIONS = 100
N_EPOCHS = 20
QUERIES_PER_EPOCH = 500
ZIPF_SKEW = 1.0
NPROBE = 5

np.random.seed(SEED)

print("NOTE: legacy script - its trace and tier_config.json are not used by exp1-exp4 (see docstring).")
print("1. Loading partitions, embeddings, and queries...")
meta_df = pd.read_pickle("data/partitions_meta.pkl")
queries_df = pd.read_pickle("data/queries.pkl")
query_embeddings = np.load("data/query_embeddings.npy")
centroids = np.load("data/centroids.npy")

# Load RAM copies to benchmark in-memory read latency
ram_store = {}
for pid in range(N_PARTITIONS):
    with np.load(f"storage/ssd/partition_{pid:03d}.npz") as data:
        ram_store[pid] = (data["vectors"], data["doc_indices"])

# --- 2. Benchmark Real RAM vs. Local SSD Latency ---
print("2. Profiling storage tier access latencies...")
sample_pids = np.random.choice(N_PARTITIONS, size=200, replace=True)

ram_times_ms = []
for pid in sample_pids:
    t0 = time.perf_counter()
    vecs, idxs = ram_store[pid]
    _ = vecs.shape[0]
    ram_times_ms.append((time.perf_counter() - t0) * 1000.0)

ssd_times_ms = []
for pid in sample_pids:
    path = f"storage/ssd/partition_{pid:03d}.npz"
    t0 = time.perf_counter()
    with np.load(path) as data:
        vecs = data["vectors"]
        idxs = data["doc_indices"]
    ssd_times_ms.append((time.perf_counter() - t0) * 1000.0)

mean_ram_ms = float(np.mean(ram_times_ms))
mean_ssd_ms = float(np.mean(ssd_times_ms))
# Simulated AWS S3 Standard GET latency (~28 ms network RTT + ~8 ms/MB transfer)
mean_obj_ms = 28.0 + float(meta_df["size_mb"].mean()) * 8.0

tier_config = {
    "nprobe": NPROBE,
    "n_epochs": N_EPOCHS,
    "queries_per_epoch": QUERIES_PER_EPOCH,
    "zipf_skew": ZIPF_SKEW,
    "pricing_usd_2026": {
        "ram_per_gb_month": 6.04,       # AWS EC2 r7i.large ($0.1323/hr for 16 GiB)
        "ssd_per_gb_month": 0.08,       # AWS EBS gp3
        "obj_per_gb_month": 0.023,      # AWS S3 Standard
        "obj_get_per_1000": 0.0004,     # AWS S3 GET request fee
        "obj_put_per_1000": 0.005       # AWS S3 PUT request fee (migrations)
    },
    "measured_latency_ms": {
        "ram_mean_ms": round(mean_ram_ms, 4),
        "ssd_mean_ms": round(mean_ssd_ms, 4),
        "obj_simulated_mean_ms": round(mean_obj_ms, 2),
        "obj_is_simulated": True
    }
}

with open("data/tier_config.json", "w") as f:
    json.dump(tier_config, f, indent=2)

print(f"   RAM mean read:              {mean_ram_ms:.4f} ms (measured)")
print(f"   Local SSD mean read:        {mean_ssd_ms:.4f} ms (measured)")
print(f"   Object storage mean read:   {mean_obj_ms:.2f} ms (simulated S3 network RTT)")

# --- 3. Map Real Queries to Primary Partitions ---
print("3. Mapping real queries to IVF partitions...")
sims = query_embeddings @ centroids.T
top_clusters = np.argsort(-sims, axis=1)[:, :NPROBE]  # (3452, 5)
primary_cluster = top_clusters[:, 0]

cluster_to_queries = {}
for pid in range(N_PARTITIONS):
    matching = np.where(primary_cluster == pid)[0]
    if len(matching) == 0:
        # Fallback: pick top 10 closest queries to this centroid so every partition is active
        matching = np.argsort(-sims[:, pid])[:10]
    cluster_to_queries[pid] = matching

# --- 4. Generate Zipfian Query Stream with Exam-Season Drift ---
print("4. Generating 10,000-query Zipfian trace with mid-run popularity drift...")
ranks = np.arange(1, N_PARTITIONS + 1, dtype=np.float64)
zipf_weights = 1.0 / (ranks ** ZIPF_SKEW)
zipf_probs = zipf_weights / zipf_weights.sum()

# Phase 1 ranking (Normal period): random permutation of partitions
perm_normal = np.random.permutation(N_PARTITIONS)

# Phase 2 ranking (Exam season drift): swap top-5 hot partitions with 5 cold partitions (ranks 60..64)
perm_exam = perm_normal.copy()
hot_slice = perm_exam[:5].copy()
cold_slice = perm_exam[60:65].copy()
perm_exam[:5] = cold_slice
perm_exam[60:65] = hot_slice

trace_records = []
global_step = 0

for epoch in range(N_EPOCHS):
    phase = "normal" if epoch < (N_EPOCHS // 2) else "exam_drift"
    active_ranking = perm_normal if phase == "normal" else perm_exam

    sampled_ranks = np.random.choice(N_PARTITIONS, size=QUERIES_PER_EPOCH, p=zipf_probs)
    sampled_partitions = active_ranking[sampled_ranks]

    for pid in sampled_partitions:
        q_idx = int(np.random.choice(cluster_to_queries[pid]))
        trace_records.append({
            "step": global_step,
            "epoch": epoch,
            "phase": phase,
            "target_partition": int(pid),
            "query_idx": q_idx,
            "query_id": str(queries_df.iloc[q_idx]["_id"]),
            "probed_partitions": top_clusters[q_idx].tolist()
        })
        global_step += 1

trace_df = pd.DataFrame(trace_records)
trace_df.to_pickle("data/workload_trace.pkl")

top5_share = zipf_probs[:5].sum() * 100
top20_share = zipf_probs[:20].sum() * 100
print(f"   Saved {len(trace_df):,} queries across {N_EPOCHS} epochs.")
print(f"   Zipf skew (s={ZIPF_SKEW}): Top 5 partitions get {top5_share:.1f}% of queries; "
      f"Top 20 get {top20_share:.1f}%.")
print(f"   Drift injected at Epoch {N_EPOCHS // 2}: swapped hot partitions {hot_slice.tolist()} "
      f"<-> cold partitions {cold_slice.tolist()}.")
print("\nDone! Tier config and workload trace saved.")