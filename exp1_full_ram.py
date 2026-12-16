import os, glob, json, time, shutil, pickle
import numpy as np
import pandas as pd

os.makedirs("results", exist_ok=True)
RAM_DIR = "/mnt/ram/partitions"
os.makedirs(RAM_DIR, exist_ok=True)

def find_file(pattern):
    matches = glob.glob(f"cloud_workspace/**/{pattern}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {pattern} in cloud_workspace")
    return matches[0]

print("1. Loading metadata, centroids, and embeddings...")
centroids = np.load(find_file("centroids.npy")).astype(np.float32)
query_embs = np.load(find_file("query_embeddings.npy")).astype(np.float32)

with open(find_file("doc_ids.json"), "r") as f:
    doc_ids = [str(d) for d in json.load(f)]

with open(find_file("queries.pkl"), "rb") as f:
    raw_queries = pickle.load(f)

if isinstance(raw_queries, pd.DataFrame):
    id_col = next((c for c in ["query_id", "qid", "_id", "id", "query-id"] if c in raw_queries.columns), None)
    query_id_list = raw_queries[id_col].astype(str).tolist() if id_col else raw_queries.index.astype(str).tolist()
elif isinstance(raw_queries, pd.Series):
    query_id_list = raw_queries.index.astype(str).tolist()
elif isinstance(raw_queries, dict):
    query_id_list = [str(k) for k in raw_queries.keys()]
else:
    query_id_list = [str(q[0] if isinstance(q, (list, tuple)) else q.get("id", q.get("_id", q.get("query_id")))) for q in raw_queries]

with open(find_file("qrels.pkl"), "rb") as f:
    raw_qrels = pickle.load(f)

qrels_map = {}
if isinstance(raw_qrels, pd.DataFrame):
    q_col = next((c for c in ["query-id", "query_id", "qid", "id"] if c in raw_qrels.columns), raw_qrels.columns[0])
    d_col = next((c for c in ["corpus-id", "doc_id", "docid", "docno", "pid"] if c in raw_qrels.columns), raw_qrels.columns[1])
    s_col = next((c for c in ["score", "relevance", "rel", "label"] if c in raw_qrels.columns), None)
    sub = raw_qrels[raw_qrels[s_col] > 0] if s_col else raw_qrels
    for qid_val, grp in sub.groupby(q_col):
        qrels_map[str(qid_val)] = set(grp[d_col].astype(str).tolist())
elif isinstance(raw_qrels, dict):
    for k, v in raw_qrels.items():
        if isinstance(v, dict):
            qrels_map[str(k)] = {str(dk) for dk, dv in v.items() if dv > 0}
        else:
            qrels_map[str(k)] = {str(dk) for dk in v}

# Normalize vectors for fast cosine similarity via dot product
centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-10
query_embs /= np.linalg.norm(query_embs, axis=1, keepdims=True) + 1e-10

print("2. Copying all 100 partitions to Real RAM (/mnt/ram)...")
part_files = sorted(glob.glob("cloud_workspace/**/partition_*.npz", recursive=True))
total_bytes = 0
for pf in part_files:
    dst = os.path.join(RAM_DIR, os.path.basename(pf))
    shutil.copy2(pf, dst)
    total_bytes += os.path.getsize(dst)
total_mb = total_bytes / (1024 * 1024)

# Build deterministic Zipf + Drift query stream (3,500 queries, drift at 1,750)
stream_path = "results/workload_stream.npy"
if not os.path.exists(stream_path):
    rng = np.random.default_rng(42)
    primary_cluster = np.argmax(query_embs @ centroids.T, axis=1)
    cluster_to_q = {c: np.where(primary_cluster == c)[0] for c in range(100)}
    
    order_p1 = rng.permutation(100)
    order_p2 = np.roll(order_p1, 50)
    zipf_weights = 1.0 / (np.arange(1, 101) ** 1.2)
    zipf_weights /= zipf_weights.sum()
    
    stream = []
    for phase_order in [order_p1, order_p2]:
        chosen_clusters = rng.choice(phase_order, size=1750, p=zipf_weights)
        for c in chosen_clusters:
            candidates = cluster_to_q[c]
            if len(candidates) == 0:
                candidates = np.arange(len(query_embs))
            stream.append(int(rng.choice(candidates)))
    np.save(stream_path, np.array(stream, dtype=np.int32))

stream = np.load(stream_path)

def load_partition(path):
    data = np.load(path)
    embs, idxs = None, None
    for k in data.files:
        arr = data[k]
        if arr.ndim == 2:
            embs = arr.astype(np.float32)
        elif arr.ndim == 1:
            idxs = arr
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10
    return embs, idxs

print(f"3. Running Experiment 1 (Full RAM) on {len(stream)} queries (Drift at Q#1750)...")
NPROBE = 5
TOP_K = 10
records = []

# Warm-up 5 queries
for q_idx in stream[:5]:
    top_c = np.argsort(-(query_embs[q_idx] @ centroids.T))[:NPROBE]
    for c in top_c:
        load_partition(os.path.join(RAM_DIR, f"partition_{c:03d}.npz"))

for step, q_idx in enumerate(stream):
    q_vec = query_embs[q_idx]
    t0 = time.perf_counter()
    
    top_c = np.argsort(-(q_vec @ centroids.T))[:NPROBE]
    
    cand_scores = []
    cand_doc_idxs = []
    for c in top_c:
        p_path = os.path.join(RAM_DIR, f"partition_{c:03d}.npz")
        p_embs, p_idxs = load_partition(p_path)
        scores = p_embs @ q_vec
        cand_scores.append(scores)
        cand_doc_idxs.append(p_idxs)
        
    all_scores = np.concatenate(cand_scores)
    all_idxs = np.concatenate(cand_doc_idxs)
    top_local = np.argsort(-all_scores)[:TOP_K]
    retrieved_ids = [doc_ids[int(all_idxs[i])] for i in top_local]
    
    latency_ms = (time.perf_counter() - t0) * 1000.0
    
    qid = query_id_list[q_idx]
    rel_set = qrels_map.get(qid, set())
    recall = (len(set(retrieved_ids) & rel_set) / len(rel_set)) if rel_set else np.nan
    
    records.append({
        "step": step,
        "window": step // 500,
        "phase": "Pre-Drift" if step < 1750 else "Post-Drift",
        "latency_ms": latency_ms,
        "recall_10": recall
    })

df = pd.DataFrame(records)
df.to_csv("results/exp1_full_ram.csv", index=False)

monthly_cost = total_mb * 0.015

print("\n================ EXPERIMENT 1: FULL RAM BASELINE ================")
print(f"Total Vector Data in RAM : {total_mb:.2f} MB (100/100 partitions)")
print(f"Estimated Monthly Cost   : ${monthly_cost:.2f} / month")
print(f"Mean Latency (Overall)   : {df['latency_ms'].mean():.2f} ms")
print(f"Pre-Drift Mean Latency   : {df[df['phase']=='Pre-Drift']['latency_ms'].mean():.2f} ms")
print(f"Post-Drift Mean Latency  : {df[df['phase']=='Post-Drift']['latency_ms'].mean():.2f} ms")
print(f"P95 / P99 Latency        : {np.percentile(df['latency_ms'], 95):.2f} ms / {np.percentile(df['latency_ms'], 99):.2f} ms")
print(f"Mean Recall@10           : {df['recall_10'].mean():.4f}")
print("=================================================================")