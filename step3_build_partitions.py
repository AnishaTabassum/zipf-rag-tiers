# Original 100k pipeline (step1 -> step2 -> step3 -> pack_for_cloud.py -> GitHub release bundle).
# For other dataset sizes use prepare_dataset.py, which does all of these steps (see docs/ORACLE_WALKTHROUGH.md).
import os
import time
import numpy as np
import pandas as pd
import torch

N_PARTITIONS = 100
KMEANS_ITERS = 30
SEED = 42

os.makedirs("storage/ssd", exist_ok=True)
os.makedirs("storage/object", exist_ok=True)

print("1. Loading embeddings and dataset metadata...")
corpus_df = pd.read_pickle("data/corpus_100k.pkl")
queries_df = pd.read_pickle("data/queries.pkl")
qrels_df = pd.read_pickle("data/qrels.pkl")

doc_embeddings = np.load("data/doc_embeddings.npy")      # (100000, 384)
query_embeddings = np.load("data/query_embeddings.npy")  # (3452, 384)

print(f"   Docs: {doc_embeddings.shape} | Queries: {query_embeddings.shape}")

# --- K-Means++ Initialization + Spherical K-Means in PyTorch ---
print(f"2. Clustering {len(doc_embeddings):,} vectors into {N_PARTITIONS} IVF partitions...")
t0 = time.time()
torch.manual_seed(SEED)
np.random.seed(SEED)

X = torch.from_numpy(doc_embeddings)  # Already L2-normalized
N, D = X.shape

# K-means++ initialization
centroids = torch.empty((N_PARTITIONS, D), dtype=torch.float32)
first_idx = torch.randint(0, N, (1,)).item()
centroids[0] = X[first_idx]
closest_dist_sq = torch.clamp(2.0 - 2.0 * (X @ centroids[0]), min=0.0)

for c in range(1, N_PARTITIONS):
    probs = closest_dist_sq / closest_dist_sq.sum()
    next_idx = torch.multinomial(probs, 1).item()
    centroids[c] = X[next_idx]
    dist_sq = torch.clamp(2.0 - 2.0 * (X @ centroids[c]), min=0.0)
    closest_dist_sq = torch.minimum(closest_dist_sq, dist_sq)

# Lloyd's spherical K-means iterations
for it in range(KMEANS_ITERS):
    sims = X @ centroids.T
    assignments = torch.argmax(sims, dim=1)

    new_centroids = torch.zeros((N_PARTITIONS, D), dtype=torch.float32)
    new_centroids.index_add_(0, assignments, X)

    counts = torch.bincount(assignments, minlength=N_PARTITIONS)
    for c in range(N_PARTITIONS):
        if counts[c] == 0:
            rand_idx = torch.randint(0, N, (1,)).item()
            new_centroids[c] = X[rand_idx]

    centroids = torch.nn.functional.normalize(new_centroids, p=2, dim=1)

# Final assignment
assignments = torch.argmax(X @ centroids.T, dim=1).numpy()
centroids_np = centroids.numpy().astype(np.float32)
np.save("data/centroids.npy", centroids_np)
print(f"   Clustering finished in {time.time() - t0:.2f}s.")

# --- Export Individual Partitions to Storage Tiers ---
print("3. Writing partition posting lists to storage/ssd and storage/object...")
partition_meta = []
partitions_in_ram = {}

for pid in range(N_PARTITIONS):
    doc_indices = np.where(assignments == pid)[0].astype(np.int32)
    part_vectors = doc_embeddings[doc_indices].astype(np.float32)

    ssd_path = f"storage/ssd/partition_{pid:03d}.npz"
    obj_path = f"storage/object/partition_{pid:03d}.npz"

    np.savez(ssd_path, vectors=part_vectors, doc_indices=doc_indices)
    np.savez(obj_path, vectors=part_vectors, doc_indices=doc_indices)

    partitions_in_ram[pid] = (part_vectors, doc_indices)
    raw_bytes = part_vectors.nbytes + doc_indices.nbytes

    partition_meta.append({
        "partition_id": pid,
        "num_vectors": len(doc_indices),
        "size_bytes": raw_bytes,
        "size_mb": raw_bytes / (1024 ** 2),
        "ssd_path": ssd_path,
        "obj_path": obj_path
    })

meta_df = pd.DataFrame(partition_meta)
meta_df.to_pickle("data/partitions_meta.pkl")
np.save("data/doc_assignments.npy", assignments)

print(f"   Partition vector counts -> min: {meta_df['num_vectors'].min()}, "
      f"mean: {meta_df['num_vectors'].mean():.1f}, max: {meta_df['num_vectors'].max()}")
print(f"   Total index size: {meta_df['size_mb'].sum():.2f} MB "
      f"(avg {meta_df['size_mb'].mean():.2f} MB per partition)")

# --- Verify Baseline IVF Retrieval Quality (Recall@5 and Recall@10) ---
print("\n4. Evaluating baseline IVF Recall@K across nprobe settings...")
doc_id_to_idx = {str(did): idx for idx, did in enumerate(corpus_df["doc_id"])}

qrels_map = {}
for _, row in qrels_df.iterrows():
    qid = str(row["query-id"])
    did = str(row["corpus-id"])
    if did in doc_id_to_idx:
        qrels_map.setdefault(qid, set()).add(doc_id_to_idx[did])

nprobe_values = [1, 3, 5, 8]
results = {np_val: {"r5": [], "r10": []} for np_val in nprobe_values}

all_centroid_sims = query_embeddings @ centroids_np.T
top_clusters_all = np.argsort(-all_centroid_sims, axis=1)[:, :max(nprobe_values)]

for q_idx, row in queries_df.iterrows():
    qid = str(row["_id"])
    rel_docs = qrels_map.get(qid, set())
    if not rel_docs:
        continue

    q_vec = query_embeddings[q_idx]
    ranked_clusters = top_clusters_all[q_idx]

    for np_val in nprobe_values:
        probed = ranked_clusters[:np_val]
        cand_vecs = np.vstack([partitions_in_ram[p][0] for p in probed])
        cand_idxs = np.concatenate([partitions_in_ram[p][1] for p in probed])

        scores = cand_vecs @ q_vec
        top10_local = np.argsort(-scores)[:10]
        top10_docs = cand_idxs[top10_local]

        hit5 = len(set(top10_docs[:5]) & rel_docs) / len(rel_docs)
        hit10 = len(set(top10_docs[:10]) & rel_docs) / len(rel_docs)
        results[np_val]["r5"].append(hit5)
        results[np_val]["r10"].append(hit10)

print("\n   nprobe | Avg Vectors Searched | Recall@5 | Recall@10")
print("   -------+----------------------+----------+----------")
avg_part_size = meta_df["num_vectors"].mean()
for np_val in nprobe_values:
    r5 = np.mean(results[np_val]["r5"]) * 100
    r10 = np.mean(results[np_val]["r10"]) * 100
    print(f"   {np_val:<6} | {np_val * avg_part_size:>19,.0f} | {r5:>7.2f}% | {r10:>8.2f}%")

print("\nDone! Partitions and metadata saved.")