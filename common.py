"""Shared code for Experiments 1-4.

Everything the four experiment scripts used to copy-paste lives here, so all
experiments load data, read partitions, time queries and price storage the
same way:

* load_workspace()  - centroids, queries, qrels, doc ids, partition sizes and
                      the deterministic Zipf + drift query stream.
* TierStore         - places partitions on RAM / SSD / S3, reads them back
                      and migrates them between tiers.
* run_query()       - one IVF query (nprobe partitions, top-k) with timing,
                      Recall@10 and per-tier hit counts.
* cost helpers      - monthly storage + request cost from real cloud prices.

Where things live (RAM / SSD directories, object-store endpoint, bucket,
which environment variables hold the credentials, per-tier prices) is set in
tiers_config.json. Pick a profile with TIERS_PROFILE=killercoda (default) or
TIERS_PROFILE=oracle; switching provider is a config change only.

Measurement switches (environment variables, 1 = on, 0 = off):

  RESIDENT_RAM=1    RAM-tier partitions are kept in process memory as
                    ready-to-use NumPy arrays (what a real in-memory index
                    does). With 0 they are re-read and parsed from tmpfs on
                    every probe, as in the original v1 scripts.
  PARALLEL_FETCH=1  The nprobe partitions of a query are fetched concurrently
                    (what a real system does for SSD / object storage). With 0
                    they are fetched one after another, as in v1.
  LEGACY_PRICES=0   Use the profile's per-GB list prices. With 1 use the
                    v1 per-MB prices, to reproduce the original report.

Set all three to the v1 values (RESIDENT_RAM=0 PARALLEL_FETCH=0
LEGACY_PRICES=1) to reproduce the original measurement setup.

Dataset and output (environment variables):

  WORKSPACE=cloud_workspace   folder with the partitions and data files. A
                              workspace built by prepare_dataset.py has a
                              manifest.json (size, nprobe); the original 100k
                              bundle has none and runs exactly as before.
  NPROBE=<n>                  override the manifest's nprobe (default 5 without one)
  QUERIES_PER_PHASE=1750      queries before the first popularity shift and after each one
  SHIFTS=rotate               popularity shifts, in order, comma-separated. The stream
                              has QUERIES_PER_PHASE x (number of shifts + 1) queries.
                              The default is the single abrupt shift used so far;
                              rotate,swap,gradual gives three. Kinds:
                                rotate   whole ranking changes at once (rolled by half)
                                swap     every other one of the top 20 partitions trades
                                         places with a rarely used one; the rest stay
                                gradual  ranking rolled by a quarter, but queries move to
                                         it bit by bit over the first half of the phase
                                return   the ranking of the first phase comes back
  RESULTS_DIR=results         where the experiments write CSVs
  S3_PREFIX=<name>/           object-key prefix, so several datasets can share
                              one bucket (default: dataset name, or none for the
                              original 100k bundle)
  RAM_FILE_COPY=0             also keep a file copy of RAM-tier partitions in
                              RAM_DIR (tmpfs). Default: only when RESIDENT_RAM=0,
                              the one case where it is read. Saves memory on
                              small VMs; measurements are the same.
  STREAM_SEED=42              seed of the query stream (Exp 5 adds the repeat number)
  SYNC_WRITES=1               flush SSD-tier files to the disk before queries are
                              timed, and inside the timed part of a migration.
                              Without it the first queries compete with the
                              write-back of the copy, or read from page cache.
  ALLOW_OVER_BUDGET=0         profiles with monthly_request_budget (oracle) stop
                              before going over the free object-storage request
                              allowance; 1 lets them continue.
"""
import atexit
import glob
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd


def _env_flag(name, default):
    return os.environ.get(name, "1" if default else "0").strip().lower() not in ("0", "false", "no", "")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TOP_K = 10
ZIPF_ALPHA = 1.2
STREAM_SEED = int(os.environ.get("STREAM_SEED", "42"))

# Dataset: the workspace folder, and its manifest.json if prepare_dataset.py built it
WORKSPACE = os.environ.get("WORKSPACE", "cloud_workspace")


def _load_manifest():
    for p in [os.path.join(WORKSPACE, "manifest.json")] + sorted(glob.glob(os.path.join(WORKSPACE, "*", "manifest.json"))):
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


MANIFEST = _load_manifest()              # None for the original 100k bundle
DATASET_NAME = MANIFEST["name"] if MANIFEST else "nq-100k (original bundle)"
NPROBE = int(os.environ.get("NPROBE") or (MANIFEST or {}).get("nprobe", 5))
QUERIES_PER_PHASE = int(os.environ.get("QUERIES_PER_PHASE", "1750"))
SHIFT_KINDS = ("rotate", "swap", "gradual", "return")
SHIFTS = [s.strip().lower() for s in os.environ.get("SHIFTS", "rotate").split(",") if s.strip()]
if not SHIFTS or any(s not in SHIFT_KINDS for s in SHIFTS):
    raise ValueError(f"SHIFTS={os.environ.get('SHIFTS')!r}: use one or more of {', '.join(SHIFT_KINDS)}")
if SHIFTS[0] == "return":
    raise ValueError("SHIFTS cannot start with 'return': the first ranking is still in use")
SHIFT_STEPS = [QUERIES_PER_PHASE * (i + 1) for i in range(len(SHIFTS))]   # first query of each new phase
DRIFT_AT = SHIFT_STEPS[0]                # first query after the first shift ("post-drift" from here on)
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def result_path(name):
    """Path of an output file inside RESULTS_DIR."""
    return os.path.join(RESULTS_DIR, name)


# Storage locations, object-store endpoint, credential sources and prices come
# from tiers_config.json; pick a profile with TIERS_PROFILE (killercoda, oracle).
# String values may use ${VAR} or ${VAR:-default} to read environment variables.
def _expand_env(obj):
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    if isinstance(obj, str):
        return re.sub(r"\$\{(\w+)(?::-([^}]*))?\}",
                      lambda m: os.environ.get(m.group(1)) or (m.group(2) if m.group(2) is not None else m.group(0)),
                      obj)
    return obj


_CONFIG_PATH = os.environ.get("TIERS_CONFIG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiers_config.json"))
with open(_CONFIG_PATH, "r") as _f:
    _CONFIG = json.load(_f)
PROFILE_NAME = os.environ.get("TIERS_PROFILE", _CONFIG["default_profile"])
if PROFILE_NAME not in _CONFIG["profiles"]:
    raise KeyError(f"TIERS_PROFILE={PROFILE_NAME!r} not in {_CONFIG_PATH} (have: {list(_CONFIG['profiles'])})")
PROFILE = _expand_env(_CONFIG["profiles"][PROFILE_NAME])
_S3_CFG = PROFILE["s3"]

# Environment variables still override the config (handy for quick tests)
RAM_DIR = os.environ.get("RAM_DIR", PROFILE["ram_dir"])
SSD_DIR = os.environ.get("SSD_DIR", PROFILE["ssd_dir"])
S3_ENDPOINT = os.environ.get("S3_ENDPOINT", _S3_CFG["endpoint_url"])
S3_BUCKET = os.environ.get("S3_BUCKET", _S3_CFG["bucket"])
S3_PREFIX = os.environ.get("S3_PREFIX", f"{MANIFEST['name']}/" if MANIFEST else "")

RESIDENT_RAM = _env_flag("RESIDENT_RAM", True)
PARALLEL_FETCH = _env_flag("PARALLEL_FETCH", True)
LEGACY_PRICES = _env_flag("LEGACY_PRICES", False)
SYNC_WRITES = _env_flag("SYNC_WRITES", True)
RAM_FILE_COPY = _env_flag("RAM_FILE_COPY", not RESIDENT_RAM)
if not RESIDENT_RAM:
    RAM_FILE_COPY = True                 # the RAM tier is read from these files
ALLOW_OVER_BUDGET = _env_flag("ALLOW_OVER_BUDGET", False)

QUERIES_PER_MONTH = 1_000_000

# Per-tier list prices (USD) from the selected profile in tiers_config.json.
# Tier "S3" means the object-storage tier, whichever provider serves it.
_P = PROFILE["prices"]
PRICES_PER_GB_MONTH = {"RAM": _P["ram_per_gb_month"], "SSD": _P["ssd_per_gb_month"], "S3": _P["object_per_gb_month"]}
# v1 per-MB prices used in the original report (kept only for reproduction)
LEGACY_PRICES_PER_MB_MONTH = {"RAM": 0.015, "SSD": 0.002, "S3": 0.00023}
S3_GET_PER_1000 = _P["object_get_per_1000"]
S3_PUT_PER_1000 = _P["object_put_per_1000"]
if LEGACY_PRICES:
    S3_GET_PER_1000 = 0.0004


def storage_cost(ram_mb, ssd_mb, s3_mb):
    """Monthly storage cost in USD, returned as (total, {tier: cost})."""
    mb = {"RAM": ram_mb, "SSD": ssd_mb, "S3": s3_mb}
    if LEGACY_PRICES:
        parts = {t: mb[t] * LEGACY_PRICES_PER_MB_MONTH[t] for t in mb}
    else:
        parts = {t: (mb[t] / 1024.0) * PRICES_PER_GB_MONTH[t] for t in mb}
    return sum(parts.values()), parts


def get_cost(s3_gets_per_query, queries_per_month=QUERIES_PER_MONTH):
    """Monthly S3 GET cost in USD for a given mean number of S3 GETs per query."""
    return queries_per_month * s3_gets_per_query / 1000.0 * S3_GET_PER_1000


def price_label():
    if LEGACY_PRICES:
        return "v1 per-MB prices (LEGACY_PRICES=1)"
    return f"per-GB list prices of profile '{PROFILE_NAME}'"


def shift_label():
    return ", ".join(f"{kind} at Q#{at}" for kind, at in zip(SHIFTS, SHIFT_STEPS))


def describe_setup():
    return (f"dataset={DATASET_NAME} workspace={WORKSPACE} nprobe={NPROBE} "
            f"stream={len(SHIFTS) + 1}x{QUERIES_PER_PHASE} shifts={','.join(SHIFTS)} results={RESULTS_DIR} | "
            f"profile={PROFILE_NAME} RAM={RAM_DIR} SSD={SSD_DIR} object={S3_ENDPOINT}/{S3_BUCKET}/{S3_PREFIX} | "
            f"RESIDENT_RAM={int(RESIDENT_RAM)} PARALLEL_FETCH={int(PARALLEL_FETCH)} "
            f"RAM_FILE_COPY={int(RAM_FILE_COPY)} SYNC_WRITES={int(SYNC_WRITES)} LEGACY_PRICES={int(LEGACY_PRICES)} ({price_label()})")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def find_file(pattern):
    matches = glob.glob(f"{WORKSPACE}/**/{pattern}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {pattern} in {WORKSPACE}")
    return matches[0]


def _query_ids(raw_queries):
    if isinstance(raw_queries, pd.DataFrame):
        id_col = next((c for c in ["query_id", "qid", "_id", "id", "query-id"] if c in raw_queries.columns), None)
        return raw_queries[id_col].astype(str).tolist() if id_col else raw_queries.index.astype(str).tolist()
    if isinstance(raw_queries, pd.Series):
        return raw_queries.index.astype(str).tolist()
    if isinstance(raw_queries, dict):
        return [str(k) for k in raw_queries.keys()]
    return [str(q[0] if isinstance(q, (list, tuple)) else q.get("id", q.get("_id", q.get("query_id"))))
            for q in raw_queries]


def _qrels_map(raw_qrels):
    qrels = {}
    if isinstance(raw_qrels, pd.DataFrame):
        q_col = next((c for c in ["query-id", "query_id", "qid", "id"] if c in raw_qrels.columns), raw_qrels.columns[0])
        d_col = next((c for c in ["corpus-id", "doc_id", "docid", "docno", "pid"] if c in raw_qrels.columns), raw_qrels.columns[1])
        s_col = next((c for c in ["score", "relevance", "rel", "label"] if c in raw_qrels.columns), None)
        sub = raw_qrels[raw_qrels[s_col] > 0] if s_col else raw_qrels
        for qid_val, grp in sub.groupby(q_col):
            qrels[str(qid_val)] = set(grp[d_col].astype(str).tolist())
    elif isinstance(raw_qrels, dict):
        for k, v in raw_qrels.items():
            if isinstance(v, dict):
                qrels[str(k)] = {str(dk) for dk, dv in v.items() if dv > 0}
            else:
                qrels[str(k)] = {str(dk) for dk in v}
    return qrels


def stream_path(num_clusters, seed=STREAM_SEED):
    """Where the query stream of this dataset and stream length is cached."""
    default_shift = SHIFTS == ["rotate"]
    if default_shift and MANIFEST is None and QUERIES_PER_PHASE == 1750 and num_clusters == 100 and seed == 42:
        return os.path.join("results", "workload_stream.npy")      # original, committed stream
    version = "v1" if MANIFEST is None else "v2"
    shifts = "" if default_shift else "_" + "-".join(SHIFTS)     # old streams keep their file name
    return os.path.join(WORKSPACE, "streams",
                        f"stream_{version}_q{QUERIES_PER_PHASE}_a{ZIPF_ALPHA}_s{seed}{shifts}.npy")


def shifted_ranking(order, kind, first_order):
    """Popularity ranking (hottest first) after one shift of the given kind."""
    n = len(order)
    if kind == "rotate":
        return np.roll(order, n // 2)
    if kind == "gradual":
        return np.roll(order, n // 4)
    if kind == "return":
        return first_order.copy()
    # swap: ranks 1, 3, 5, ... trade places with partitions a third of the way down
    # (not half: after a rotate that is where the previous hot partitions are)
    k = min(10, n // 6)
    hot, cold = np.arange(k) * 2, n // 3 + np.arange(k)
    new = order.copy()
    new[hot], new[cold] = order[cold], order[hot]
    return new


def make_stream(query_embs, centroids, path=None, seed=STREAM_SEED):
    """Deterministic Zipf stream with one popularity shift per entry of SHIFTS.

    v1 (original 100k bundle, identical to the committed stream): Zipf over
    all partitions; a partition with no query whose nearest centroid it is
    gets a random query instead.
    v2 (datasets from prepare_dataset.py): Zipf over the partitions that are
    the nearest centroid of at least one query. With many partitions a large
    share have no such query, and v1 would turn their draws into random
    queries, flattening the Zipf curve.
    The shift kinds are described at the top of this file. Phases are drawn in
    order from one random generator, so the first two phases of any stream that
    starts with "rotate" are the same queries as the single-shift stream.
    """
    num_clusters = len(centroids)
    path = path or stream_path(num_clusters, seed)
    if os.path.exists(path):
        return np.load(path)
    rng = np.random.default_rng(seed)
    primary_cluster = np.argmax(query_embs @ centroids.T, axis=1)
    cluster_to_q = {c: np.where(primary_cluster == c)[0] for c in range(num_clusters)}
    if MANIFEST is None:
        ranked = np.arange(num_clusters)
    else:
        ranked = np.array([c for c in range(num_clusters) if len(cluster_to_q[c])])
    orders = [rng.permutation(ranked)]
    for kind in SHIFTS:
        orders.append(shifted_ranking(orders[-1], kind, orders[0]))
    zipf_weights = 1.0 / (np.arange(1, len(ranked) + 1) ** ZIPF_ALPHA)
    zipf_weights /= zipf_weights.sum()
    stream = []
    for i, phase_order in enumerate(orders):
        chosen = rng.choice(phase_order, size=QUERIES_PER_PHASE, p=zipf_weights)
        if i > 0 and SHIFTS[i - 1] == "gradual":
            # share of queries from the new ranking grows from 0 to 1 over half the phase
            before = rng.choice(orders[i - 1], size=QUERIES_PER_PHASE, p=zipf_weights)
            new_share = np.arange(QUERIES_PER_PHASE) / (QUERIES_PER_PHASE / 2)
            chosen = np.where(rng.random(QUERIES_PER_PHASE) < new_share, chosen, before)
        for c in chosen:
            candidates = cluster_to_q[c]
            if len(candidates) == 0:
                candidates = np.arange(len(query_embs))
            stream.append(int(rng.choice(candidates)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, np.array(stream, dtype=np.int32))
    return np.load(path)


def use_stream(ws, seed):
    """Copy of ws with the query stream of another seed (same index and queries)."""
    if seed == STREAM_SEED:
        return ws
    stream = make_stream(ws["query_embs"], ws["centroids"], seed=seed)
    probes = np.argsort(-(ws["query_embs"][stream] @ ws["centroids"].T), axis=1)[:, :NPROBE]
    return {**ws, "stream": stream, "probes": probes}


def load_workspace():
    """Load everything an experiment needs. Returns a dict."""
    centroids = np.load(find_file("centroids.npy")).astype(np.float32)
    query_embs = np.load(find_file("query_embeddings.npy")).astype(np.float32)
    with open(find_file("doc_ids.json"), "r") as f:
        doc_ids = [str(d) for d in json.load(f)]
    if MANIFEST is not None:   # prepare_dataset.py writes JSON (no pandas pickles)
        with open(find_file("queries.json"), "r", encoding="utf-8") as f:
            query_id_list = _query_ids(json.load(f))
        with open(find_file("qrels.json"), "r", encoding="utf-8") as f:
            qrels = _qrels_map(json.load(f))
    else:
        with open(find_file("queries.pkl"), "rb") as f:
            query_id_list = _query_ids(pickle.load(f))
        with open(find_file("qrels.pkl"), "rb") as f:
            qrels = _qrels_map(pickle.load(f))

    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-10
    query_embs /= np.linalg.norm(query_embs, axis=1, keepdims=True) + 1e-10

    part_files = sorted(glob.glob(f"{WORKSPACE}/**/partition_*.npz", recursive=True))
    part_path, part_mb = {}, {}
    for pf in part_files:
        cid = int(os.path.basename(pf).replace("partition_", "").replace(".npz", ""))
        part_path[cid] = pf
        part_mb[cid] = os.path.getsize(pf) / (1024 * 1024)

    if len(part_path) != len(centroids):
        raise RuntimeError(f"{WORKSPACE} has {len(part_path)} partition files but {len(centroids)} centroids")

    stream = make_stream(query_embs, centroids)
    # keep a copy of the stream next to the results it produced
    # (never over the committed stream of the original bundle in results/)
    src, dst = stream_path(len(centroids)), result_path("workload_stream.npy")
    if os.path.abspath(dst) not in (os.path.abspath(src), os.path.abspath(os.path.join("results", "workload_stream.npy"))):
        np.save(dst, stream)
    # nprobe partitions of every query in the stream (needed by the
    # controllers and by the static profiler)
    probes = np.argsort(-(query_embs[stream] @ centroids.T), axis=1)[:, :NPROBE]

    return {
        "centroids": centroids, "query_embs": query_embs, "doc_ids": doc_ids,
        "query_id_list": query_id_list, "qrels": qrels, "stream": stream,
        "probes": probes, "part_path": part_path, "part_mb": part_mb,
        "num_clusters": len(centroids), "total_mb": sum(part_mb.values()),
    }


# ---------------------------------------------------------------------------
# Placement helpers
# ---------------------------------------------------------------------------
def build_tier_map_by_size(scores, part_mb, ram_budget_mb, ssd_budget_mb):
    """Rank partitions by score (desc, tie -> id) and fill RAM, then SSD, by MB.

    A partition that does not fit in RAM is tried in SSD, then goes to S3.
    Budgets are in MB, so a configuration's footprint never exceeds them.
    """
    ranked = sorted(part_mb.keys(), key=lambda c: (-float(scores[c]), c))
    tmap, ram_used, ssd_used = {}, 0.0, 0.0
    for cid in ranked:
        size = part_mb[cid]
        if ram_used + size <= ram_budget_mb:
            tmap[cid] = "RAM"
            ram_used += size
        elif ssd_used + size <= ssd_budget_mb:
            tmap[cid] = "SSD"
            ssd_used += size
        else:
            tmap[cid] = "S3"
    return tmap


# ---------------------------------------------------------------------------
# Storage tiers
# ---------------------------------------------------------------------------
def parse_npz(src):
    with np.load(src) as data:
        embs, idxs = None, None
        for k in data.files:
            arr = data[k]
            if arr.ndim == 2:
                embs = arr.astype(np.float32)
            elif arr.ndim == 1:
                idxs = arr
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10
    return embs, idxs


class RequestLedger:
    """Counts object-storage HTTP requests (GET, PUT, LIST, DELETE, ...).

    Every request this process sends is counted. For profiles with a
    monthly_request_budget (oracle: the Always Free 50,000/month), a ledger
    file keeps the month's total across runs on this machine, and a request
    that would go over the budget raises an error unless ALLOW_OVER_BUDGET=1.
    The ledger only sees requests from this machine; the OCI console shows the
    tenancy's real usage.
    """

    def __init__(self, budget, path):
        self.budget = budget
        self.path = path
        self.run = 0
        self.lock = threading.Lock()
        self.month = time.strftime("%Y-%m")
        self.month_start = self._read()
        self._unsaved = 0
        self._registered = False

    def _read(self):
        try:
            with open(self.path, "r") as f:
                return int(json.load(f).get(time.strftime("%Y-%m"), 0))
        except (OSError, ValueError):
            return 0

    def month_total(self):
        return self.month_start + self.run

    def remaining(self):
        return None if self.budget is None else self.budget - self.month_total()

    def save(self):
        if self.budget is None or self.run == 0:
            return
        with self.lock:
            try:
                with open(self.path, "r") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = {}
            data[self.month] = self.month_total()
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, self.path)
            self._unsaved = 0

    def on_request(self, **kwargs):
        with self.lock:
            if self.budget is not None and not ALLOW_OVER_BUDGET and self.month_total() >= self.budget:
                raise RuntimeError(
                    f"Object-storage request budget reached: {self.month_total():,} of {self.budget:,} this month "
                    f"(ledger {self.path}). Set ALLOW_OVER_BUDGET=1 to continue (requests over the Always Free "
                    f"allowance are billed, or taken from trial credits).")
            self.run += 1
            self._unsaved += 1
        if self._unsaved >= 200:
            self.save()
        return None          # must return None, or botocore treats it as the response

    def report(self):
        if self.run == 0:
            return
        self.save()
        msg = f"Object-storage requests: {self.run:,} this run"
        if self.budget is not None:
            msg += f"; {self.month_total():,} of {self.budget:,} this month on this machine"
        print(msg, flush=True)


_budget = _S3_CFG.get("monthly_request_budget")
LEDGER = RequestLedger(int(_budget) if _budget else None,
                       os.environ.get("S3_LEDGER", os.path.join(os.path.expanduser("~"), ".zipf_rag_s3_requests.json")))
atexit.register(LEDGER.report)


def s3_key(cid):
    return f"{S3_PREFIX}partition_{cid:03d}.npz"


def list_keys(s3, prefix=S3_PREFIX):
    keys = set()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=S3_BUCKET, Prefix=prefix):
        keys.update(o["Key"] for o in page.get("Contents", []))
    return keys


def connect_s3(ws, upload_all=True):
    """Connect to the object store of the selected profile and upload partitions.

    Credentials are read from the environment variables the profile names
    (never from the config file). The local moto emulator is started only when
    the profile asks for it.
    """
    import boto3
    from botocore.config import Config

    access_key = os.environ.get(_S3_CFG["access_key_env"], _S3_CFG.get("default_access_key"))
    secret_key = os.environ.get(_S3_CFG["secret_key_env"], _S3_CFG.get("default_secret_key"))
    if not access_key or not secret_key:
        raise RuntimeError(
            f"Object-store credentials missing: set {_S3_CFG['access_key_env']} and "
            f"{_S3_CFG['secret_key_env']} for profile '{PROFILE_NAME}'.")
    if any(ch in S3_ENDPOINT + _S3_CFG["region"] + S3_BUCKET for ch in "<$"):
        raise RuntimeError(
            f"Object-store endpoint/region/bucket not set for profile '{PROFILE_NAME}': "
            f"endpoint={S3_ENDPOINT} region={_S3_CFG['region']} bucket={S3_BUCKET}. "
            f"For oracle, `source ~/oci.env` first (see oracle/oci.env.example).")

    # one connection per concurrent GET, or the extra ones are reopened every time
    cfg = {"max_pool_connections": max(16, NPROBE), "s3": {"addressing_style": _S3_CFG.get("addressing_style", "path")}}
    # boto3 >= 1.36 adds CRC checksum headers to every upload by default; some
    # S3-compatible stores (OCI's S3 Compatibility API among them) reject them.
    # Only send / check checksums when the operation requires it.
    try:
        client_cfg = Config(request_checksum_calculation="when_required",
                            response_checksum_validation="when_required", **cfg)
    except TypeError:  # older botocore without these options: nothing to turn off
        client_cfg = Config(**cfg)
    s3 = boto3.client(
        "s3", endpoint_url=S3_ENDPOINT,
        aws_access_key_id=access_key, aws_secret_access_key=secret_key,
        region_name=_S3_CFG["region"], config=client_cfg,
    )
    s3.meta.events.register("before-send.s3", LEDGER.on_request)
    if _S3_CFG.get("start_local_moto", False):
        try:
            s3.list_buckets()
        except Exception:
            subprocess.Popen(
                ["bash", "-c", "command -v moto_server >/dev/null && moto_server -H 127.0.0.1 -p 9000 "
                               "|| python3 -m moto.server -H 127.0.0.1 -p 9000"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            time.sleep(3)
    if _S3_CFG.get("create_bucket", False):
        try:
            s3.create_bucket(Bucket=S3_BUCKET)
        except Exception:
            pass
    if upload_all:
        existing = list_keys(s3)
        todo = [(cid, pf) for cid, pf in ws["part_path"].items() if s3_key(cid) not in existing]
        if todo:
            print(f"   Uploading {len(todo)} partitions to {S3_BUCKET}/{S3_PREFIX} (first run only)...", flush=True)
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda t: s3.upload_file(t[1], S3_BUCKET, s3_key(t[0])), todo))
    return s3


class TierStore:
    """Holds the current tier of every partition and reads / migrates them.

    S3 always keeps a durable copy of every partition, so a demotion to S3 is
    a delete from RAM/SSD and a promotion from S3 is one GET.
    """

    def __init__(self, ws, tier_map, s3=None):
        self.ws = ws
        self.tier_map = dict(tier_map)
        self.s3 = s3
        self.ram_cache = {}
        self.pool = ThreadPoolExecutor(max_workers=NPROBE) if PARALLEL_FETCH else None
        if s3 is None and any(t == "S3" for t in self.tier_map.values()):
            raise ValueError("tier_map uses S3 but no S3 client was given")
        os.makedirs(RAM_DIR, exist_ok=True)
        os.makedirs(SSD_DIR, exist_ok=True)
        self._sync_files()

    # -- placement -------------------------------------------------------
    def _fname(self, cid):
        return f"partition_{cid:03d}.npz"

    def _sync_files(self):
        """Make /mnt/ram and /mnt/ssd hold exactly the partitions of tier_map.

        Cleaning both directories first means results no longer depend on
        which experiment ran before (v1 left files behind between runs).
        """
        for d in (RAM_DIR, SSD_DIR):
            for f in glob.glob(os.path.join(d, "partition_*.npz")):
                os.remove(f)
        self.ram_cache.clear()
        for cid, tier in self.tier_map.items():
            if tier == "RAM":
                if RAM_FILE_COPY:
                    shutil.copy2(self.ws["part_path"][cid], os.path.join(RAM_DIR, self._fname(cid)))
                if RESIDENT_RAM:
                    self.ram_cache[cid] = parse_npz(self.ws["part_path"][cid])
            elif tier == "SSD":
                shutil.copy2(self.ws["part_path"][cid], os.path.join(SSD_DIR, self._fname(cid)))
        if SYNC_WRITES:
            os.sync()       # finish the copy before any query is timed

    def tier_mb(self):
        mb = {"RAM": 0.0, "SSD": 0.0, "S3": 0.0}
        for cid, tier in self.tier_map.items():
            mb[tier] += self.ws["part_mb"][cid]
        return mb["RAM"], mb["SSD"], mb["S3"]

    # -- reads -----------------------------------------------------------
    def _read_ram(self, cid):
        if RESIDENT_RAM:
            return self.ram_cache[cid]
        return parse_npz(os.path.join(RAM_DIR, self._fname(cid)))

    def _read_ssd(self, cid):
        path = os.path.join(SSD_DIR, self._fname(cid))
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            raw = os.read(fd, os.fstat(fd).st_size)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return parse_npz(io.BytesIO(raw))

    def _read_s3(self, cid):
        resp = self.s3.get_object(Bucket=S3_BUCKET, Key=s3_key(cid))
        return parse_npz(io.BytesIO(resp["Body"].read()))

    def _read(self, cid):
        tier = self.tier_map[cid]
        if tier == "RAM":
            embs, idxs = self._read_ram(cid)
        elif tier == "SSD":
            embs, idxs = self._read_ssd(cid)
        else:
            embs, idxs = self._read_s3(cid)
        return embs, idxs, tier

    def fetch(self, cids):
        """Read several partitions; concurrently if PARALLEL_FETCH."""
        cids = [int(c) for c in cids]
        if self.pool is None:
            return [self._read(c) for c in cids]
        return list(self.pool.map(self._read, cids))

    # -- migration -------------------------------------------------------
    def migrate(self, new_map):
        """Move partitions so placement matches new_map. Blocking.

        Returns dict(moved, moved_mb, s3_gets, ms).
        """
        t0 = time.perf_counter()
        moved, moved_mb, gets = 0, 0.0, 0
        written = []
        for cid in sorted(self.tier_map):
            old_t, new_t = self.tier_map[cid], new_map[cid]
            if old_t == new_t:
                continue
            fname = self._fname(cid)
            ram_p, ssd_p = os.path.join(RAM_DIR, fname), os.path.join(SSD_DIR, fname)

            if new_t in ("RAM", "SSD"):
                # local source of the data: the old tier's copy, if there is one
                if old_t == "SSD" and os.path.exists(ssd_p):
                    src = ssd_p
                elif old_t == "RAM":
                    # RAM -> SSD writes the in-memory partition out; when no tmpfs
                    # copy is kept, the workspace file holds the same bytes
                    src = ram_p if os.path.exists(ram_p) else self.ws["part_path"][cid]
                else:
                    src = None
                if src is None:   # promotion from object storage: one GET
                    resp = self.s3.get_object(Bucket=S3_BUCKET, Key=s3_key(cid))
                    src = io.BytesIO(resp["Body"].read())
                    gets += 1
                if new_t == "SSD" or RAM_FILE_COPY:
                    dst = ssd_p if new_t == "SSD" else ram_p
                    if isinstance(src, io.BytesIO):
                        with open(dst, "wb") as f:
                            f.write(src.getbuffer())
                    else:
                        shutil.copy2(src, dst)
                    if new_t == "SSD":
                        written.append(dst)
                if new_t == "RAM" and RESIDENT_RAM:
                    if isinstance(src, io.BytesIO):
                        src.seek(0)
                    self.ram_cache[cid] = parse_npz(src)
            # remove the old copy (S3 keeps the durable copy)
            if old_t == "RAM" and os.path.exists(ram_p):
                os.remove(ram_p)
            elif old_t == "SSD" and os.path.exists(ssd_p):
                os.remove(ssd_p)

            if old_t == "RAM":
                self.ram_cache.pop(cid, None)

            moved += 1
            moved_mb += self.ws["part_mb"][cid]

        if SYNC_WRITES:     # the move is done when the data is on the disk
            for p in written:
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        self.tier_map = dict(new_map)
        return {"moved": moved, "moved_mb": moved_mb, "s3_gets": gets,
                "ms": (time.perf_counter() - t0) * 1000.0}

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


# ---------------------------------------------------------------------------
# Query execution and summaries
# ---------------------------------------------------------------------------
def shift_detection(trigger_steps):
    """Match the steps where a controller reported drift to the shifts.

    delays: queries from each shift to the first trigger before the next shift
    (None = missed); extra: further triggers in those phases; false: triggers
    before the first shift. For a gradual shift the delay counts from the start
    of the ramp, and extra triggers can be the controller following the ramp.
    """
    ends = SHIFT_STEPS[1:] + [float("inf")]
    delays, extra = [], 0
    for start, end in zip(SHIFT_STEPS, ends):
        hits = [t for t in trigger_steps if start <= t < end]
        delays.append(hits[0] - start if hits else None)
        extra += max(len(hits) - 1, 0)
    return {"delays": delays, "extra": extra, "false": sum(t < DRIFT_AT for t in trigger_steps)}


def run_query(ws, store, step):
    """Run query number `step` of the stream against `store`."""
    q_idx = ws["stream"][step]
    q_vec = ws["query_embs"][q_idx]
    t0 = time.perf_counter()

    top_c = np.argsort(-(q_vec @ ws["centroids"].T))[:NPROBE]
    parts = store.fetch(top_c)
    hits = {"RAM": 0, "SSD": 0, "S3": 0}
    cand_scores, cand_idxs = [], []
    for embs, idxs, tier in parts:
        hits[tier] += 1
        cand_scores.append(embs @ q_vec)
        cand_idxs.append(idxs)
    all_scores = np.concatenate(cand_scores)
    all_idxs = np.concatenate(cand_idxs)
    top_local = np.argsort(-all_scores)[:TOP_K]
    retrieved = [ws["doc_ids"][int(all_idxs[i])] for i in top_local]

    service_ms = (time.perf_counter() - t0) * 1000.0
    rel = ws["qrels"].get(ws["query_id_list"][q_idx], set())
    recall = (len(set(retrieved) & rel) / len(rel)) if rel else np.nan
    return {
        "step": step,
        "window": step // 500,
        "phase_no": step // QUERIES_PER_PHASE,      # 0 = before the first shift, 1 = after it, ...
        "phase": "Pre-Drift" if step < DRIFT_AT else "Post-Drift",
        "latency_ms": service_ms,
        "service_ms": service_ms,
        "recall_10": recall,
        "ram_hits": hits["RAM"], "ssd_hits": hits["SSD"], "s3_hits": hits["S3"],
    }, top_c


def hit_pct(df):
    probes = len(df) * NPROBE
    return tuple(100.0 * df[c].sum() / probes for c in ("ram_hits", "ssd_hits", "s3_hits"))


def latency_lines(df, col="latency_ms"):
    pre, post = df[df["phase"] == "Pre-Drift"], df[df["phase"] == "Post-Drift"]

    def pct(x, q):
        return np.percentile(x, q) if len(x) else float("nan")
    out = [
        f"Mean / P50 Latency       : {df[col].mean():.2f} / {df[col].median():.2f} ms",
        f"Pre / Post-Drift Mean    : {pre[col].mean():.2f} / {post[col].mean():.2f} ms",
        f"P95 / P99 (All)          : {pct(df[col], 95):.2f} / {pct(df[col], 99):.2f} ms",
        f"P95 / P99 (Post-Drift)   : {pct(post[col], 95):.2f} / {pct(post[col], 99):.2f} ms",
    ]
    return out


# ---------------------------------------------------------------------------
# Cost-aware placement (Experiment 5)
# ---------------------------------------------------------------------------
def break_even_reads_per_month(size_mb):
    """Reads/month below which object storage is cheaper than SSD for a partition.

    SSD:    p_ssd * s
    Object: p_obj * s + get_price * r
    Object is cheaper when r < (p_ssd - p_obj) * s / get_price.
    """
    size_gb = size_mb / 1024.0
    get_price = S3_GET_PER_1000 / 1000.0
    return max(PRICES_PER_GB_MONTH["SSD"] - PRICES_PER_GB_MONTH["S3"], 0.0) * size_gb / get_price


def reads_per_month(share, queries_per_month=QUERIES_PER_MONTH):
    """Expected reads/month of each partition from its share of all probes."""
    return np.asarray(share, dtype=np.float64) * NPROBE * queries_per_month


def cost_aware_placement(share, part_mb, ram_budget_mb, queries_per_month=QUERIES_PER_MONTH):
    """Place partitions by RAM budget + SSD/object break-even.

    1. RAM: rank by reads per MB (latency saved per MB of RAM) and fill up to
       ram_budget_mb.
    2. Object storage: of the rest, partitions read less often than their
       break-even rate (cheaper on object storage than on SSD).
    3. SSD: everything else.

    `share` is each partition's estimated share of probes (sums to 1).
    Returns {cid: "RAM" | "SSD" | "S3"}.
    """
    reads = reads_per_month(share, queries_per_month)
    tmap, ram_used = {}, 0.0
    ranked = sorted(part_mb.keys(), key=lambda c: (-reads[c] / max(part_mb[c], 1e-9), c))
    for cid in ranked:
        if ram_used + part_mb[cid] <= ram_budget_mb:
            tmap[cid] = "RAM"
            ram_used += part_mb[cid]
    for cid in part_mb:
        if cid in tmap:
            continue
        tmap[cid] = "S3" if reads[cid] < break_even_reads_per_month(part_mb[cid]) else "SSD"
    return tmap


# ---------------------------------------------------------------------------
# Drift detection helpers (shared with Experiment 5; Exp 4 keeps its own copy)
# ---------------------------------------------------------------------------
def probe_dist(probe_rows, num_clusters):
    counts = np.bincount(np.asarray(probe_rows).ravel(), minlength=num_clusters).astype(np.float64)
    return counts / counts.sum()


def calibrate_tvd_threshold(ref_rows, num_clusters, window, rng, samples=2000, quantile=0.99, margin=1.2):
    """TVD threshold = no-drift TVD quantile x margin (bootstrap from ref_rows)."""
    ref_rows = np.asarray(ref_rows)
    n = len(ref_rows)
    tvds = np.empty(samples)
    for b in range(samples):
        ref_b = probe_dist(ref_rows[rng.integers(0, n, n)], num_clusters)
        win_b = probe_dist(ref_rows[rng.integers(0, n, window)], num_clusters)
        tvds[b] = 0.5 * np.abs(win_b - ref_b).sum()
    return float(np.quantile(tvds, quantile) * margin)
