import os, io, glob, json, time, shutil, pickle, subprocess
import numpy as np
import pandas as pd
import boto3
from botocore.config import Config

os.makedirs("results", exist_ok=True)
SSD_DIR = "/mnt/ssd/partitions"
os.makedirs(SSD_DIR, exist_ok=True)

def find_file(pattern):
    matches = glob.glob(f"cloud_workspace/**/{pattern}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {pattern} in cloud_workspace")
    return matches[0]

print("1. Loading metadata, centroids, and deterministic workload...")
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

# Load deterministic Zipf + Drift query stream (generate identically if missing)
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

print("2. Preparing SSD (/mnt/ssd) and S3 Object Storage (port 9000)...")
part_files = sorted(glob.glob("cloud_workspace/**/partition_*.npz", recursive=True))
total_bytes = 0
for pf in part_files:
    dst = os.path.join(SSD_DIR, os.path.basename(pf))
    if not os.path.exists(dst):
        shutil.copy2(pf, dst)
    total_bytes += os.path.getsize(dst)
total_mb = total_bytes / (1024 * 1024)

# Connect to local S3 emulator (auto-start if not running)
s3 = boto3.client(
    "s3",
    endpoint_url="http://127.0.0.1:9000",
    aws_access_key_id="minioadmin",
    aws_secret_access_key="minioadmin",
    region_name="us-east-1",
    config=Config(max_pool_connections=16)
)
try:
    s3.list_buckets()
except Exception:
    subprocess.Popen(
        ["bash", "-c", "command -v moto_server >/dev/null && moto_server -H 127.0.0.1 -p 9000 || python3 -m moto.server -H 127.0.0.1 -p 9000"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time.sleep(3)

try:
    s3.create_bucket(Bucket="rag-partitions")
except Exception:
    pass

existing_objs = {o["Key"] for o in s3.list_objects_v2(Bucket="rag-partitions").get("Contents", [])}
for pf in part_files:
    key = os.path.basename(pf)
    if key not in existing_objs:
        s3.upload_file(pf, "rag-partitions", key)
print(f"   Ready: {len(part_files)} partitions ({total_mb:.2f} MB) in SSD and S3 bucket 'rag-partitions'.")

def parse_npz(file_obj):
    data = np.load(file_obj)
    embs, idxs = None, None
    for k in data.files:
        arr = data[k]
        if arr.ndim == 2:
            embs = arr.astype(np.float32)
        elif arr.ndim == 1:
            idxs = arr
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10
    return embs, idxs

def load_from_ssd(cid):
    path = os.path.join(SSD_DIR, f"partition_{cid:03d}.npz")
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        raw = os.read(fd, os.fstat(fd).st_size)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return parse_npz(io.BytesIO(raw))

def load_from_s3(cid):
    key = f"partition_{cid:03d}.npz"
    resp = s3.get_object(Bucket="rag-partitions", Key=key)
    raw = resp["Body"].read()
    return parse_npz(io.BytesIO(raw))

NPROBE = 5
TOP_K = 10

def run_benchmark(tier_name, loader_fn, csv_path):
    print(f"\n3. Running {tier_name} on {len(stream)} queries (Drift at Q#1750)...")
    records = []
    for step, q_idx in enumerate(stream):
        q_vec = query_embs[q_idx]
        t0 = time.perf_counter()

        top_c = np.argsort(-(q_vec @ centroids.T))[:NPROBE]
        cand_scores, cand_doc_idxs = [], []
        for c in top_c:
            p_embs, p_idxs = loader_fn(int(c))
            cand_scores.append(p_embs @ q_vec)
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
        if (step + 1) % 700 == 0:
            print(f"   [{tier_name}] Completed {step + 1}/{len(stream)} queries...")

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    return df

def print_summary(title, cost_str, df):
    print(f"\n================ {title} ================")
    print(f"Estimated Monthly Cost   : {cost_str}")
    print(f"Mean Latency (Overall)   : {df['latency_ms'].mean():.2f} ms")
    print(f"Pre-Drift Mean Latency   : {df[df['phase']=='Pre-Drift']['latency_ms'].mean():.2f} ms")
    print(f"Post-Drift Mean Latency  : {df[df['phase']=='Post-Drift']['latency_ms'].mean():.2f} ms")
    print(f"P95 / P99 Latency        : {np.percentile(df['latency_ms'], 95):.2f} ms / {np.percentile(df['latency_ms'], 99):.2f} ms")
    print(f"Mean Recall@10           : {df['recall_10'].mean():.4f}")
    print("=" * (34 + len(title)))

df_ssd = run_benchmark("Exp 2A: Full SSD", load_from_ssd, "results/exp2_full_ssd.csv")
df_s3  = run_benchmark("Exp 2B: Full Object Storage (S3)", load_from_s3, "results/exp2_full_s3.csv")

# Cost model: SSD = $0.002/MB-mo; S3 = $0.00023/MB-mo + $0.0004 per 1k GETs (at 1M queries/mo)
ssd_cost = total_mb * 0.002
s3_storage_cost = total_mb * 0.00023
s3_req_cost_1m = (1_000_000 * NPROBE / 1000.0) * 0.0004

print_summary("EXPERIMENT 2A: FULL SSD", f"${ssd_cost:.2f} / month", df_ssd)
print_summary("EXPERIMENT 2B: FULL S3 OBJECT STORAGE", f"${s3_storage_cost:.3f}/mo storage (+${s3_req_cost_1m:.2f} API @1M q/mo)", df_s3)