import os, io, glob, json, time, shutil, pickle, subprocess
from collections import deque
import numpy as np
import pandas as pd
import boto3
from botocore.config import Config

os.makedirs("results", exist_ok=True)
RAM_DIR = "/mnt/ram/partitions"
SSD_DIR = "/mnt/ssd/partitions"
os.makedirs(RAM_DIR, exist_ok=True)
os.makedirs(SSD_DIR, exist_ok=True)

# Experiment parameters (identical budget to Exp 3 for fair apples-to-apples comparison)
NPROBE = 5
TOP_K = 10
PROFILE_WINDOW = 500      # Initial Pre-Drift profiling window (same as Exp 3)
RAM_COUNT = 20            # Top 20% hot clusters -> RAM
SSD_COUNT = 30            # Next 30% warm clusters -> SSD
                          # Remaining 50% cold clusters -> S3

# Adaptive Drift-Aware controller parameters
EWMA_DECAY = 0.98         # Exponential decay per query (half-life ~34 queries)
WINDOW_SIZE = 100         # Sliding window length for drift detection
CHECK_INTERVAL = 50       # Evaluate drift score every 50 queries
DRIFT_TVD_THRESHOLD = 0.32 # Total Variation Distance threshold to trigger fast adaptation
COOLDOWN = 100            # Minimum queries between drift triggers to prevent thrashing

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
num_clusters = len(centroids)

print("2. Computing initial Pre-Drift placement (identical starting point to Exp 3)...")
profile_scores = query_embs[stream[:PROFILE_WINDOW]] @ centroids.T
profile_top_c = np.argsort(-profile_scores, axis=1)[:, :NPROBE]
init_counts = np.bincount(profile_top_c.ravel(), minlength=num_clusters).astype(np.float64)

def build_tier_map(scores):
    ranked = sorted(range(num_clusters), key=lambda c: (-float(scores[c]), c))
    tmap = {}
    for idx, cid in enumerate(ranked):
        if idx < RAM_COUNT:
            tmap[cid] = "RAM"
        elif idx < RAM_COUNT + SSD_COUNT:
            tmap[cid] = "SSD"
        else:
            tmap[cid] = "S3"
    return tmap

tier_map = build_tier_map(init_counts)
ref_dist = init_counts / init_counts.sum()
ewma_scores = ref_dist * (NPROBE / (1.0 - EWMA_DECAY))

print("3. Provisioning initial tiers across RAM (/mnt/ram), SSD (/mnt/ssd), and durable S3 (port 9000)...")
part_files = sorted(glob.glob("cloud_workspace/**/partition_*.npz", recursive=True))
part_path_by_id = {}
part_size_mb = {}
for pf in part_files:
    fname = os.path.basename(pf)
    cid = int(fname.replace("partition_", "").replace(".npz", ""))
    part_path_by_id[cid] = pf
    part_size_mb[cid] = os.path.getsize(pf) / (1024 * 1024)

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

# Ensure all 100 partitions exist in durable S3 bucket
existing_objs = {o["Key"] for o in s3.list_objects_v2(Bucket="rag-partitions").get("Contents", [])}
for cid, pf in part_path_by_id.items():
    key = f"partition_{cid:03d}.npz"
    if key not in existing_objs:
        s3.upload_file(pf, "rag-partitions", key)

# Cleanly sync initial RAM and SSD directories to match tier_map exactly
for d in [RAM_DIR, SSD_DIR]:
    for f in glob.glob(os.path.join(d, "partition_*.npz")):
        os.remove(f)

for cid, tier in tier_map.items():
    fname = f"partition_{cid:03d}.npz"
    if tier == "RAM":
        shutil.copy2(part_path_by_id[cid], os.path.join(RAM_DIR, fname))
    elif tier == "SSD":
        shutil.copy2(part_path_by_id[cid], os.path.join(SSD_DIR, fname))

def current_tier_mb(tmap):
    r = sum(part_size_mb[c] for c, t in tmap.items() if t == "RAM")
    s = sum(part_size_mb[c] for c, t in tmap.items() if t == "SSD")
    o = sum(part_size_mb[c] for c, t in tmap.items() if t == "S3")
    return r, s, o

init_ram_mb, init_ssd_mb, init_s3_mb = current_tier_mb(tier_map)
print(f"   Initial placement ready ({init_ram_mb + init_ssd_mb + init_s3_mb:.2f} MB total):")
print(f"   - Tier 1 (RAM): {RAM_COUNT} partitions | {init_ram_mb:.2f} MB")
print(f"   - Tier 2 (SSD): {SSD_COUNT} partitions | {init_ssd_mb:.2f} MB")
print(f"   - Tier 3 (S3) : {num_clusters - RAM_COUNT - SSD_COUNT} partitions | {init_s3_mb:.2f} MB")

def migrate_tiers(old_map, new_map):
    """Physically migrate changed partitions across /mnt/ram, /mnt/ssd, and S3."""
    t0 = time.perf_counter()
    moved_count = 0
    moved_mb = 0.0
    mig_s3_gets = 0

    for cid in range(num_clusters):
        old_t = old_map[cid]
        new_t = new_map[cid]
        if old_t == new_t:
            continue

        fname = f"partition_{cid:03d}.npz"
        ram_p = os.path.join(RAM_DIR, fname)
        ssd_p = os.path.join(SSD_DIR, fname)

        # Perform real physical promotion/demotion
        if new_t == "RAM":
            if old_t == "SSD" and os.path.exists(ssd_p):
                shutil.copy2(ssd_p, ram_p)
                os.remove(ssd_p)
            else:  # From S3 -> RAM
                resp = s3.get_object(Bucket="rag-partitions", Key=fname)
                with open(ram_p, "wb") as f:
                    f.write(resp["Body"].read())
                mig_s3_gets += 1

        elif new_t == "SSD":
            if old_t == "RAM" and os.path.exists(ram_p):
                shutil.copy2(ram_p, ssd_p)
                os.remove(ram_p)
            else:  # From S3 -> SSD
                resp = s3.get_object(Bucket="rag-partitions", Key=fname)
                with open(ssd_p, "wb") as f:
                    f.write(resp["Body"].read())
                mig_s3_gets += 1

        elif new_t == "S3":
            # Durable copy already resides in S3; evict from RAM/SSD
            if old_t == "RAM" and os.path.exists(ram_p):
                os.remove(ram_p)
            elif old_t == "SSD" and os.path.exists(ssd_p):
                os.remove(ssd_p)

        moved_count += 1
        moved_mb += part_size_mb[cid]

    mig_ms = (time.perf_counter() - t0) * 1000.0
    return moved_count, moved_mb, mig_s3_gets, mig_ms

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

print(f"\n4. Running Exp 4: Adaptive Drift-Aware Tiering on {len(stream)} queries (Drift at Q#1750)...")
records = []
recent_window = deque(maxlen=WINDOW_SIZE)
last_rebalance_step = -COOLDOWN
pending_confirm_step = None
last_tvd = 0.0

rebalance_events = []
total_moved_partitions = 0
total_moved_mb = 0.0
total_mig_s3_gets = 0
total_mig_ms = 0.0

cur_ram_mb, cur_ssd_mb, cur_s3_mb = init_ram_mb, init_ssd_mb, init_s3_mb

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

    # Update online EWMA temperature & sliding window
    ewma_scores *= EWMA_DECAY
    ewma_scores[top_c] += 1.0
    recent_window.append(top_c)

    rebalanced_flag = 0
    step_mig_ms = 0.0

    # Check for workload drift or scheduled post-drift confirmation rebalance
    if len(recent_window) == WINDOW_SIZE:
        is_check_step = ((step + 1) % CHECK_INTERVAL == 0)
        is_confirm_step = (pending_confirm_step is not None and step == pending_confirm_step)

        if is_check_step or is_confirm_step:
            cur_counts = np.bincount(np.concatenate(list(recent_window)), minlength=num_clusters).astype(np.float64)
            cur_dist = cur_counts / cur_counts.sum()
            tvd = float(0.5 * np.abs(cur_dist - ref_dist).sum())
            last_tvd = tvd

            trigger_reason = None
            if is_confirm_step:
                trigger_reason = "Post-Drift Stabilization"
            elif (step - last_rebalance_step) >= COOLDOWN and tvd >= DRIFT_TVD_THRESHOLD:
                trigger_reason = f"Drift Detected (TVD={tvd:.3f})"

            if trigger_reason is not None:
                # Blend recent window + EWMA so newly hot clusters promote cleanly
                if is_confirm_step:
                    rank_signal = 0.7 * cur_dist + 0.3 * (ewma_scores / ewma_scores.sum())
                else:
                    rank_signal = ewma_scores

                new_tier_map = build_tier_map(rank_signal)
                moved_cnt, moved_mb, mig_gets, mig_ms = migrate_tiers(tier_map, new_tier_map)
                tier_map = new_tier_map
                cur_ram_mb, cur_ssd_mb, cur_s3_mb = current_tier_mb(tier_map)

                ref_dist = cur_dist.copy()
                last_rebalance_step = step
                rebalanced_flag = 1
                step_mig_ms = mig_ms

                total_moved_partitions += moved_cnt
                total_moved_mb += moved_mb
                total_mig_s3_gets += mig_gets
                total_mig_ms += mig_ms

                rebalance_events.append({
                    "step": step,
                    "reason": trigger_reason,
                    "tvd": tvd,
                    "moved_partitions": moved_cnt,
                    "moved_mb": moved_mb,
                    "mig_s3_gets": mig_gets,
                    "mig_ms": mig_ms
                })
                print(
                    f"   >>> [ADAPT @ Q#{step}] {trigger_reason} | "
                    f"Migrated {moved_cnt} partitions ({moved_mb:.2f} MB, {mig_gets} S3 GETs) in {mig_ms:.1f} ms"
                )

                if is_confirm_step:
                    pending_confirm_step = None
                else:
                    pending_confirm_step = step + WINDOW_SIZE

    records.append({
        "step": step,
        "window": step // 500,
        "phase": "Pre-Drift" if step < 1750 else "Post-Drift",
        "latency_ms": latency_ms,
        "recall_10": recall,
        "ram_hits": ram_hits,
        "ssd_hits": ssd_hits,
        "s3_hits": s3_hits,
        "tvd": last_tvd,
        "rebalanced": rebalanced_flag,
        "migration_ms": step_mig_ms,
        "ram_mb": cur_ram_mb,
        "ssd_mb": cur_ssd_mb,
        "s3_mb": cur_s3_mb
    })

    if (step + 1) % 700 == 0:
        print(f"   [Exp 4: Adaptive Drift-Aware] Completed {step + 1}/{len(stream)} queries...")

csv_path = "results/exp4_adaptive_tiering.csv"
df = pd.DataFrame(records)
df.to_csv(csv_path, index=False)

# Cost calculations (exact same cloud cost model as Exp 1, 2, 3)
avg_ram_mb = df["ram_mb"].mean()
avg_ssd_mb = df["ssd_mb"].mean()
avg_s3_mb  = df["s3_mb"].mean()

ram_storage_cost = avg_ram_mb * 0.015
ssd_storage_cost = avg_ssd_mb * 0.002
s3_storage_cost  = avg_s3_mb * 0.00023
total_storage_cost = ram_storage_cost + ssd_storage_cost + s3_storage_cost

pre_df = df[df["phase"] == "Pre-Drift"]
post_df = df[df["phase"] == "Post-Drift"]
steady_post_df = df[df["step"] >= 1950]  # Post-Drift steady state after adaptation completes

s3_api_cost_overall = (1_000_000 * df["s3_hits"].mean() / 1000.0) * 0.0004
s3_api_cost_pre     = (1_000_000 * pre_df["s3_hits"].mean() / 1000.0) * 0.0004
s3_api_cost_post    = (1_000_000 * post_df["s3_hits"].mean() / 1000.0) * 0.0004
s3_api_cost_steady  = (1_000_000 * steady_post_df["s3_hits"].mean() / 1000.0) * 0.0004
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
st_ram, st_ssd, st_s3 = hit_pct(steady_post_df)

pre_lat = pre_df["latency_ms"].mean()
post_lat = post_df["latency_ms"].mean()
steady_lat = steady_post_df["latency_ms"].mean()
lat_delta = post_lat - pre_lat
lat_delta_pct = (lat_delta / pre_lat) * 100.0

print("\n================ EXPERIMENT 4: ADAPTIVE DRIFT-AWARE TIERING (20/30/50) ================")
print(f"Avg Storage Footprint    : RAM {avg_ram_mb:.2f} MB | SSD {avg_ssd_mb:.2f} MB | S3 {avg_s3_mb:.2f} MB")
print(f"Monthly Storage Cost     : ${total_storage_cost:.3f}/mo (RAM ${ram_storage_cost:.3f} + SSD ${ssd_storage_cost:.3f} + S3 ${s3_storage_cost:.3f})")
print(f"S3 API Cost (@1M q/mo)   : ${s3_api_cost_overall:.3f}/mo overall (Pre: ${s3_api_cost_pre:.3f} | Post: ${s3_api_cost_post:.3f} | Steady Post: ${s3_api_cost_steady:.3f})")
print(f"Total Monthly Cost       : ${total_monthly_cost:.3f} / month (Storage + API @1M q/mo)")
print(f"Mean Latency (Overall)   : {df['latency_ms'].mean():.2f} ms")
print(f"Pre-Drift Mean Latency   : {pre_lat:.2f} ms")
print(f"Post-Drift Mean Latency  : {post_lat:.2f} ms ({lat_delta:+.2f} ms / {lat_delta_pct:+.1f}%)")
print(f"Post-Drift Steady (Q1950+): {steady_lat:.2f} ms")
print(f"P95 / P99 Latency (All)  : {np.percentile(df['latency_ms'], 95):.2f} ms / {np.percentile(df['latency_ms'], 99):.2f} ms")
print(f"P95 / P99 (Pre-Drift)    : {np.percentile(pre_df['latency_ms'], 95):.2f} ms / {np.percentile(pre_df['latency_ms'], 99):.2f} ms")
print(f"P95 / P99 (Post-Drift)   : {np.percentile(post_df['latency_ms'], 95):.2f} ms / {np.percentile(post_df['latency_ms'], 99):.2f} ms")
print(f"Tier Hit % (Overall)     : RAM {ov_ram:.1f}% | SSD {ov_ssd:.1f}% | S3 {ov_s3:.1f}%")
print(f"Tier Hit % (Pre-Drift)   : RAM {pre_ram:.1f}% | SSD {pre_ssd:.1f}% | S3 {pre_s3:.1f}%")
print(f"Tier Hit % (Post-Drift)  : RAM {post_ram:.1f}% | SSD {post_ssd:.1f}% | S3 {post_s3:.1f}%")
print(f"Tier Hit % (Steady Q1950+): RAM {st_ram:.1f}% | SSD {st_ssd:.1f}% | S3 {st_s3:.1f}%")
print(f"Rebalance Events         : {len(rebalance_events)} events | Steps: {[e['step'] for e in rebalance_events]}")
print(f"Total Migration Overhead : {total_moved_partitions} partitions | {total_moved_mb:.2f} MB | {total_mig_s3_gets} S3 GETs | {total_mig_ms:.1f} ms")
print(f"Mean Recall@10           : {df['recall_10'].mean():.4f}")
print(f"Saved CSV                : {csv_path}")
print("---------------------------------------------------------------------------------------")
print("Per-Window Mean Latency (500-query windows; Drift occurs at Q#1750 inside Window 3):")
for w, grp in df.groupby("window"):
    w_ram, w_ssd, w_s3 = hit_pct(grp)
    print(f"  Window {w} (Q{w*500:4d}-Q{min((w+1)*500-1, len(df)-1):4d}): {grp['latency_ms'].mean():5.2f} ms | RAM {w_ram:4.1f}% | SSD {w_ssd:4.1f}% | S3 {w_s3:4.1f}%")
print("=======================================================================================")