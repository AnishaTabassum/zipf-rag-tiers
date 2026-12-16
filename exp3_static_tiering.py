import os, io, glob, json, time, shutil, pickle, subprocess
import numpy as np
import pandas as pd
import boto3
from botocore.config import Config

os.makedirs("results", exist_ok=True)
RAM_DIR = "/mnt/ram/partitions"
SSD_DIR = "/mnt/ssd/partitions"
os.makedirs(RAM_DIR, exist_ok=True)
os.makedirs(SSD_DIR, exist_ok=True)

NPROBE = 5
TOP_K = 10
PROFILE_WINDOW = 500  # Initial Pre-Drift queries used to profile static Zipf placement
RAM_COUNT = 20        # Top 20% hot clusters -> RAM
SSD_COUNT = 30        # Next 30% warm clusters -> SSD
                      # Remaining 50% cold clusters -> S3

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

print("2. Computing Static Zipf-Tiering placement (20% RAM / 30% SSD / 50% S3)...")
num_clusters = len(centroids)
profile_scores = query_embs[stream[:PROFILE_WINDOW]] @ centroids.T
profile_top_c = np.argsort(-profile_scores, axis=1)[:, :NPROBE]
access_counts = np.bincount(profile_top_c.ravel(), minlength=num_clusters)

# Deterministic ranking by Pre-Drift access frequency (tie-break by cluster ID)
ranked_clusters = sorted(range(num_clusters), key=lambda c: (-int(access_counts[c]), c))
ram_clusters = set(ranked_clusters[:RAM_COUNT])
ssd_clusters = set(ranked_clusters[RAM_COUNT : RAM_COUNT + SSD_COUNT])
s3_clusters  = set(ranked_clusters[RAM_COUNT + SSD_COUNT :])

tier_map = {}
for c in range(num_clusters):
    if c in ram_clusters:
        tier_map[c] = "RAM"
    elif c in ssd_clusters:
        tier_map[c] = "SSD"
    else:
        tier_map[c] = "S3"

print("3. Provisioning partitions across RAM (/mnt/ram), SSD (/mnt/ssd), and S3 (port 9000)...")
part_files = sorted(glob.glob("cloud_workspace/**/partition_*.npz", recursive=True))
part_path_by_id = {}
part_size_mb = {}
for pf in part_files:
    fname = os.path.basename(pf)
    cid = int(fname.replace("partition_", "").replace(".npz", ""))
    part_path_by_id[cid] = pf
    part_size_mb[cid] = os.path.getsize(pf) / (1024 * 1024)

# Ensure assigned RAM and SSD partitions exist on their respective tiers
for cid in ram_clusters:
    dst = os.path.join(RAM_DIR, f"partition_{cid:03d}.npz")
    if not os.path.exists(dst):
        shutil.copy2(part_path_by_id[cid], dst)

for cid in ssd_clusters:
    dst = os.path.join(SSD_DIR, f"partition_{cid:03d}.npz")
    if not os.path.exists(dst):
        shutil.copy2(part_path_by_id[cid], dst)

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
for cid in s3_clusters:
    key = f"partition_{cid:03d}.npz"
    if key not in existing_objs:
        s3.upload_file(part_path_by_id[cid], "rag-partitions", key)

ram_mb = sum(part_size_mb[c] for c in ram_clusters)
ssd_mb = sum(part_size_mb[c] for c in ssd_clusters)
s3_mb  = sum(part_size_mb[c] for c in s3_clusters)
total_mb = ram_mb + ssd_mb + s3_mb

print(f"   Placement ready ({total_mb:.2f} MB total):")
print(f"   - Tier 1 (RAM): {len(ram_clusters)} partitions | {ram_mb:.2f} MB")
print(f"   - Tier 2 (SSD): {len(ssd_clusters)} partitions | {ssd_mb:.2f} MB")
print(f"   - Tier 3 (S3) : {len(s3_clusters)} partitions | {s3_mb:.2f} MB")

def parse_npz(file_obj):
    with np.load(file_obj) as data:
        embs, idxs = None, None
        for k in data.files:
            arr = data[k]
            if arr.ndim == 2:
                embs = arr.astype(np.float32)
            elif arr.ndim == 1:
                idxs = arr
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10
    return embs, idxs

def load_from_ram(cid):
    path = os.path.join(RAM_DIR, f"partition_{cid:03d}.npz")
    return parse_npz(path)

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

def load_partition(cid):
    tier = tier_map[cid]
    if tier == "RAM":
        return load_from_ram(cid), "RAM"
    elif tier == "SSD":
        return load_from_ssd(cid), "SSD"
    else:
        return load_from_s3(cid), "S3"

print(f"\n4. Running Exp 3: Static Zipf-Tiering on {len(stream)} queries (Drift at Q#1750)...")
records = []
for step, q_idx in enumerate(stream):
    q_vec = query_embs[q_idx]
    t0 = time.perf_counter()

    top_c = np.argsort(-(q_vec @ centroids.T))[:NPROBE]
    cand_scores, cand_doc_idxs = [], []
    ram_hits = ssd_hits = s3_hits = 0

    for c in top_c:
        (p_embs, p_idxs), tier = load_partition(int(c))
        if tier == "RAM":
            ram_hits += 1
        elif tier == "SSD":
            ssd_hits += 1
        else:
            s3_hits += 1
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
        "recall_10": recall,
        "ram_hits": ram_hits,
        "ssd_hits": ssd_hits,
        "s3_hits": s3_hits
    })
    if (step + 1) % 700 == 0:
        print(f"   [Exp 3: Static Zipf-Tiering] Completed {step + 1}/{len(stream)} queries...")

csv_path = "results/exp3_static_tiering.csv"
df = pd.DataFrame(records)
df.to_csv(csv_path, index=False)

# Cost calculations (same cloud cost model as Exp 1 & Exp 2)
ram_storage_cost = ram_mb * 0.015
ssd_storage_cost = ssd_mb * 0.002
s3_storage_cost  = s3_mb * 0.00023
total_storage_cost = ram_storage_cost + ssd_storage_cost + s3_storage_cost

pre_df = df[df["phase"] == "Pre-Drift"]
post_df = df[df["phase"] == "Post-Drift"]

# S3 GET API cost at 1M queries/month ($0.0004 per 1,000 GET requests)
s3_api_cost_overall = (1_000_000 * df["s3_hits"].mean() / 1000.0) * 0.0004
s3_api_cost_pre     = (1_000_000 * pre_df["s3_hits"].mean() / 1000.0) * 0.0004
s3_api_cost_post    = (1_000_000 * post_df["s3_hits"].mean() / 1000.0) * 0.0004
total_monthly_cost  = total_storage_cost + s3_api_cost_overall

def hit_pct(sub_df):
    total_probes = len(sub_df) * NPROBE
    return (
        100.0 * sub_df["ram_hits"].sum() / total_probes,
        100.0 * sub_df["ssd_hits"].sum() / total_probes,
        100.0 * sub_df["s3_hits"].sum() / total_probes,
    )

ov_ram, ov_ssd, ov_s3 = hit_pct(df)
pre_ram, pre_ssd, pre_s3 = hit_pct(pre_df)
post_ram, post_ssd, post_s3 = hit_pct(post_df)

pre_lat = pre_df["latency_ms"].mean()
post_lat = post_df["latency_ms"].mean()
lat_delta = post_lat - pre_lat
lat_delta_pct = (lat_delta / pre_lat) * 100.0

print("\n================ EXPERIMENT 3: STATIC ZIPF-TIERING (20/30/50) ================")
print(f"Storage Footprint        : RAM {ram_mb:.2f} MB | SSD {ssd_mb:.2f} MB | S3 {s3_mb:.2f} MB")
print(f"Monthly Storage Cost     : ${total_storage_cost:.3f}/mo (RAM ${ram_storage_cost:.3f} + SSD ${ssd_storage_cost:.3f} + S3 ${s3_storage_cost:.3f})")
print(f"S3 API Cost (@1M q/mo)   : ${s3_api_cost_overall:.3f}/mo overall (Pre: ${s3_api_cost_pre:.3f} | Post: ${s3_api_cost_post:.3f})")
print(f"Total Monthly Cost       : ${total_monthly_cost:.3f} / month (Storage + API @1M q/mo)")
print(f"Mean Latency (Overall)   : {df['latency_ms'].mean():.2f} ms")
print(f"Pre-Drift Mean Latency   : {pre_lat:.2f} ms")
print(f"Post-Drift Mean Latency  : {post_lat:.2f} ms ({lat_delta:+.2f} ms / {lat_delta_pct:+.1f}%)")
print(f"P95 / P99 Latency (All)  : {np.percentile(df['latency_ms'], 95):.2f} ms / {np.percentile(df['latency_ms'], 99):.2f} ms")
print(f"P95 / P99 (Pre-Drift)    : {np.percentile(pre_df['latency_ms'], 95):.2f} ms / {np.percentile(pre_df['latency_ms'], 99):.2f} ms")
print(f"P95 / P99 (Post-Drift)   : {np.percentile(post_df['latency_ms'], 95):.2f} ms / {np.percentile(post_df['latency_ms'], 99):.2f} ms")
print(f"Tier Hit % (Overall)     : RAM {ov_ram:.1f}% | SSD {ov_ssd:.1f}% | S3 {ov_s3:.1f}%")
print(f"Tier Hit % (Pre-Drift)   : RAM {pre_ram:.1f}% | SSD {pre_ssd:.1f}% | S3 {pre_s3:.1f}%")
print(f"Tier Hit % (Post-Drift)  : RAM {post_ram:.1f}% | SSD {post_ssd:.1f}% | S3 {post_s3:.1f}%")
print(f"Mean Recall@10           : {df['recall_10'].mean():.4f}")
print(f"Saved CSV                : {csv_path}")
print("==============================================================================")