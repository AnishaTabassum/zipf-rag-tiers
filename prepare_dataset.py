"""Build a dataset workspace of any size from BEIR Natural Questions (NQ).

Run this on your own computer (a GPU helps but is not needed). It replaces
step1 -> step2 -> step3 -> pack_for_cloud.py for datasets larger than the
original 100k, and works for any size up to the full NQ corpus
(2,681,468 passages).

    python prepare_dataset.py --preset nq-1m        # 1,000,000 passages, 1,000 partitions
    python prepare_dataset.py --preset nq-full      # all 2,681,468 passages, 2,048 partitions
    python prepare_dataset.py --name nq-500k --docs 500000 --partitions 500

Stages (all run by default, each one is skipped when its output exists, so an
interrupted run continues where it stopped; embedding resumes mid-way):

  download  data/nq.zip (BEIR NQ, ~490 MB; reused if step1 already fetched it)
  select    every passage that is a ground-truth answer of a test query, plus
            the first passages of the corpus up to --docs (same rule as step1)
  embed     all-MiniLM-L6-v2, mean pooling, L2-normalised, max 128 tokens
            (same model and settings as step2)
  cluster   spherical k-means into --partitions IVF partitions (k-means++ init,
            trained on a sample, then every passage assigned)
  evaluate  exact Recall@10 for nprobe = 1..64 and for exhaustive search; picks
            the smallest nprobe whose recall is >= --recall-target x exhaustive
  pack      datasets/<name>.tar (+ .sha256) to copy to the cloud VM

Output layout:
  datasets/<name>/build/       big intermediate files (embeddings, ids) - stay local
  datasets/<name>/workspace/   what the experiments need (WORKSPACE=...)
      manifest.json            sizes, nprobe, recall table
      data/                    centroids, query embeddings, queries, qrels, doc ids
      partitions/              partition_XXX.npz (vectors + global doc indices)
  datasets/<name>.tar          the workspace, packed

Requirements: pip install -r requirements-prep.txt
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile

import numpy as np

NQ_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip"
NQ_TOTAL_DOCS = 2_681_468
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BUILDER_VERSION = 1

PRESETS = {
    # name: (passages or None for all, partitions)
    "nq-100k": (100_000, 100),
    "nq-1m": (1_000_000, 1000),
    "nq-full": (None, 2048),
}
NPROBE_CANDIDATES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64]
STAGES = ["download", "select", "embed", "cluster", "evaluate", "pack"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------
def stage_download(args):
    zip_path = args.zip
    if os.path.exists(zip_path) and zipfile.is_zipfile(zip_path):
        log(f"download: {zip_path} already present ({os.path.getsize(zip_path) / 2**20:.0f} MB), skipping")
        return
    os.makedirs(os.path.dirname(zip_path) or ".", exist_ok=True)
    part = zip_path + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(NQ_URL, headers={"Range": f"bytes={have}-"} if have else {})
    log(f"download: fetching {NQ_URL}" + (f" (resuming at {have / 2**20:.0f} MB)" if have else ""))
    with urllib.request.urlopen(req) as resp:
        if have and resp.status != 206:      # server ignored the range: start over
            have = 0
        total = have + int(resp.headers.get("Content-Length", 0))
        with open(part, "ab" if have else "wb") as out:
            done, last = have, time.time()
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if time.time() - last > 5:
                    pct = 100.0 * done / total if total else 0
                    log(f"   {done / 2**20:.0f} / {total / 2**20:.0f} MB ({pct:.0f}%)")
                    last = time.time()
    if not zipfile.is_zipfile(part):
        raise RuntimeError(f"{part} is not a complete zip; run again to resume the download")
    os.replace(part, zip_path)
    log(f"download: saved {zip_path}")


# ---------------------------------------------------------------------------
# select
# ---------------------------------------------------------------------------
def stage_select(args, build):
    ids_path = os.path.join(build, "doc_ids.json")
    if os.path.exists(ids_path) and os.path.exists(os.path.join(build, "queries.json")):
        log("select: already done, skipping")
        return
    with zipfile.ZipFile(args.zip) as zf:
        qrels = {}
        with zf.open("nq/qrels/test.tsv") as f:
            header = True
            for raw in f:
                if header:
                    header = False
                    continue
                qid, did, score = raw.decode("utf-8").rstrip("\n").split("\t")
                if float(score) > 0:
                    qrels.setdefault(qid, []).append(did)
        needed = {d for ds in qrels.values() for d in ds}
        queries = []
        with zf.open("nq/queries.jsonl") as f:
            for raw in f:
                row = json.loads(raw)
                if str(row["_id"]) in qrels:
                    queries.append({"_id": str(row["_id"]), "text": row["text"]})
        log(f"select: {len(queries):,} test queries with {len(needed):,} ground-truth passages")

        target = args.docs if args.docs else NQ_TOTAL_DOCS
        max_filler = max(target - len(needed), 0)
        selected, seen, found, filler = [], set(), 0, 0
        with zf.open("nq/corpus.jsonl") as f:
            for i, raw in enumerate(f, start=1):
                did = str(json.loads(raw)["_id"])
                if did in seen:
                    continue
                if did in needed:
                    selected.append(did)
                    seen.add(did)
                    found += 1
                elif filler < max_filler:
                    selected.append(did)
                    seen.add(did)
                    filler += 1
                if i % 500_000 == 0:
                    log(f"   scanned {i:,} passages, kept {len(selected):,}")
                if args.docs and found == len(needed) and filler >= max_filler:
                    break
    if found < len(needed):
        log(f"   warning: {len(needed) - found} ground-truth passages not in corpus")
    save_json(os.path.join(build, "queries.json"), queries)
    save_json(os.path.join(build, "qrels.json"), qrels)
    save_json(ids_path, selected)
    log(f"select: kept {len(selected):,} passages ({found:,} ground truth + {filler:,} others)")


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------
class Encoder:
    def __init__(self, args):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        if args.device == "auto":
            if torch.cuda.is_available():
                dev = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                dev = "mps"
            else:
                dev = "cpu"
        else:
            dev = args.device
        self.device = torch.device(dev)
        log(f"embed: loading {MODEL_NAME} on {dev}")
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).to(self.device).eval()
        self.batch = args.batch_size
        self.max_len = args.max_length

    def encode(self, texts):
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), self.batch):
                enc = self.tok(texts[s:s + self.batch], padding=True, truncation=True,
                               max_length=self.max_len, return_tensors="pt").to(self.device)
                tok = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).expand(tok.size()).float()
                pooled = (tok * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype(np.float32))
        return np.vstack(out) if out else np.zeros((0, 384), np.float32)


def _iter_selected_texts(zip_path, selected_set):
    """Yield title + '. ' + text of selected passages, in corpus order."""
    with zipfile.ZipFile(zip_path) as zf, zf.open("nq/corpus.jsonl") as f:
        seen = set()
        for raw in f:
            row = json.loads(raw)
            did = str(row["_id"])
            if did in selected_set and did not in seen:
                seen.add(did)
                yield (row.get("title") or "") + ". " + (row.get("text") or "")


def stage_embed(args, build):
    ids = load_json(os.path.join(build, "doc_ids.json"))
    n = len(ids)
    emb_path = os.path.join(build, "doc_embeddings.npy")
    prog_path = os.path.join(build, "embed_progress.json")
    q_path = os.path.join(build, "query_embeddings.npy")
    done = load_json(prog_path)["done"] if os.path.exists(prog_path) else 0
    if os.path.exists(emb_path) and done >= n and os.path.exists(q_path):
        log("embed: already done, skipping")
        return

    if args.reuse_embeddings:
        src_build = os.path.join(args.reuse_embeddings, "build") if os.path.isdir(
            os.path.join(args.reuse_embeddings, "build")) else args.reuse_embeddings
        log(f"embed: copying vectors from {src_build}")
        src_ids = load_json(os.path.join(src_build, "doc_ids.json"))
        src_prog = load_json(os.path.join(src_build, "embed_progress.json"))["done"]
        if src_prog < len(src_ids):
            raise RuntimeError(f"{src_build} has not finished embedding")
        row_of = {d: i for i, d in enumerate(src_ids)}
        missing = [d for d in ids if d not in row_of]
        if missing:
            raise RuntimeError(f"{len(missing)} passages are not in {src_build}; build without --reuse-embeddings")
        src = np.load(os.path.join(src_build, "doc_embeddings.npy"), mmap_mode="r")
        dst = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float32, shape=(n, src.shape[1]))
        rows = np.fromiter((row_of[d] for d in ids), dtype=np.int64, count=n)
        for s in range(0, n, 100_000):
            dst[s:s + 100_000] = src[rows[s:s + 100_000]]
        dst.flush()
        del dst
        shutil.copy2(os.path.join(src_build, "query_embeddings.npy"), q_path)
        save_json(prog_path, {"done": n})
        log("embed: done (reused)")
        return

    enc = Encoder(args)
    if not os.path.exists(q_path):
        queries = load_json(os.path.join(build, "queries.json"))
        np.save(q_path, enc.encode([q["text"] or "" for q in queries]))
        log(f"embed: {len(queries):,} queries encoded")

    if os.path.exists(emb_path) and done > 0:
        mm = np.load(emb_path, mmap_mode="r+")
        log(f"embed: resuming at passage {done:,} of {n:,}")
    else:
        mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float32, shape=(n, 384))
        done = 0
        save_json(prog_path, {"done": 0})

    chunk = args.chunk
    texts, pos, t0, start_done = [], 0, time.time(), done
    for text in _iter_selected_texts(args.zip, set(ids)):
        if pos < done:            # already embedded in an earlier run
            pos += 1
            continue
        texts.append(text)
        pos += 1
        if len(texts) == chunk or pos == n:
            # sort by length inside the chunk: less padding, same vectors
            order = np.argsort([len(t) for t in texts])
            vecs = enc.encode([texts[i] for i in order])
            block = np.empty_like(vecs)
            block[order] = vecs
            mm[done:done + len(texts)] = block
            done += len(texts)
            texts = []
            mm.flush()
            save_json(prog_path, {"done": done})
            rate = (done - start_done) / max(time.time() - t0, 1e-6)
            log(f"   embedded {done:,}/{n:,} ({100.0 * done / n:.1f}%) | {rate:,.0f} passages/s | "
                f"ETA {(n - done) / max(rate, 1e-6) / 60:.0f} min")
    if done != n:
        raise RuntimeError(f"embedded {done} passages but {n} were selected; delete {build} and start over")
    del mm
    log("embed: done")


# ---------------------------------------------------------------------------
# cluster
# ---------------------------------------------------------------------------
def _assign(X, C, chunk=65536):
    out = np.empty(len(X), dtype=np.int32)
    for s in range(0, len(X), chunk):
        out[s:s + chunk] = np.argmax(np.asarray(X[s:s + chunk], dtype=np.float32) @ C.T, axis=1)
    return out


def spherical_kmeans(X, k, iters, sample, seed):
    """k-means++ init on a subset, Lloyd iterations on a sample (cosine)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    m = min(n, max(sample, 40 * k))
    idx = np.sort(rng.choice(n, size=m, replace=False))
    S = np.asarray(X[idx], dtype=np.float32)

    # k-means++ on (at most) 20 points per centroid
    sub = S[np.sort(rng.choice(m, size=min(m, 20 * k), replace=False))]
    C = np.empty((k, S.shape[1]), dtype=np.float32)
    C[0] = sub[rng.integers(len(sub))]
    d2 = np.clip(2.0 - 2.0 * (sub @ C[0]), 0.0, None)
    for c in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        C[c] = sub[rng.choice(len(sub), p=p)]
        d2 = np.minimum(d2, np.clip(2.0 - 2.0 * (sub @ C[c]), 0.0, None))
    log(f"cluster: k-means++ init done ({k} centroids from {len(sub):,} points)")

    for it in range(iters):
        a = _assign(S, C)
        order = np.argsort(a, kind="stable")
        counts = np.bincount(a, minlength=k)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        nonempty = counts > 0
        sums = np.zeros_like(C)
        sums[nonempty] = np.add.reduceat(S[order], starts[nonempty], axis=0)
        empty = np.where(~nonempty)[0]
        if len(empty):
            sums[empty] = S[rng.choice(m, size=len(empty), replace=False)]
        C = sums / (np.linalg.norm(sums, axis=1, keepdims=True) + 1e-12)
        if (it + 1) % 5 == 0 or it == iters - 1:
            log(f"   k-means iteration {it + 1}/{iters} ({len(empty)} empty clusters re-seeded)")
    return C.astype(np.float32)


def stage_cluster(args, build, ws):
    part_dir = os.path.join(ws, "partitions")
    data_dir = os.path.join(ws, "data")
    done_flag = os.path.join(build, "cluster_done.json")
    if os.path.exists(done_flag):
        log("cluster: already done, skipping")
        return
    X = np.load(os.path.join(build, "doc_embeddings.npy"), mmap_mode="r")
    k = args.partitions
    log(f"cluster: {len(X):,} vectors into {k} partitions")
    t0 = time.time()
    C = spherical_kmeans(X, k, args.kmeans_iters, args.kmeans_sample, args.seed)
    log("cluster: assigning every passage")
    a = _assign(X, C)
    counts = np.bincount(a, minlength=k)
    if (counts == 0).any():
        log(f"   {int((counts == 0).sum())} partitions are empty; they are kept as empty files")

    shutil.rmtree(part_dir, ignore_errors=True)
    os.makedirs(part_dir)
    os.makedirs(data_dir, exist_ok=True)
    order = np.argsort(a, kind="stable")          # rows ascending inside each partition
    starts = np.concatenate([[0], np.cumsum(counts)])
    for pid in range(k):
        rows = order[starts[pid]:starts[pid + 1]]
        np.savez(os.path.join(part_dir, f"partition_{pid:03d}.npz"),
                 vectors=np.asarray(X[rows], dtype=np.float32), doc_indices=rows.astype(np.int32))
        if (pid + 1) % 250 == 0:
            log(f"   wrote {pid + 1}/{k} partitions")
    np.save(os.path.join(data_dir, "centroids.npy"), C)
    np.save(os.path.join(build, "assignments.npy"), a)
    save_json(done_flag, {"seconds": time.time() - t0})
    log(f"cluster: done in {time.time() - t0:.0f}s; vectors per partition min {counts.min()}, "
        f"mean {counts.mean():.0f}, max {counts.max()}")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------
def ivf_recall_table(Q, rel_rows, X, assign, C, nprobes, k=10, chunk=16384):
    """Exact mean Recall@k of IVF search for each nprobe, and of exhaustive search.

    For every relevant passage d of query q, count the passages that score
    higher than d, split by the rank (for q) of the partition they live in.
    d is in the IVF top-k with nprobe p iff its own partition ranks < p and
    fewer than k higher-scoring passages live in partitions ranked < p.
    Returns (recall per nprobe, exhaustive recall).
    """
    # queries with the most relevant passages first, so that the queries that
    # have a j-th relevant passage are a prefix (a view, not a copy) below
    order = np.argsort([-len(r) for r in rel_rows], kind="stable")
    Q = Q[order]
    rel_rows = [rel_rows[i] for i in order]
    nq, K = len(Q), len(C)
    maxp = max(nprobes)
    rank = np.empty((nq, K), dtype=np.int32)
    rank[np.arange(nq)[:, None], np.argsort(-(Q @ C.T), axis=1)] = np.arange(K)[None, :]
    J = max(len(r) for r in rel_rows)
    rel = np.full((nq, J), -1, dtype=np.int64)
    for i, r in enumerate(rel_rows):
        rel[i, :len(r)] = r
    has = rel >= 0
    rel_score = np.full((nq, J), np.inf, dtype=np.float32)
    rel_score[has] = np.einsum("ij,ij->i", np.asarray(X[rel[has]], dtype=np.float32), Q[np.where(has)[0]])
    rel_rank = np.full((nq, J), K, dtype=np.int32)
    rel_rank[has] = rank[np.where(has)[0], assign[rel[has]]]

    hist = np.zeros((nq, J, maxp), dtype=np.int64)
    total = np.zeros((nq, J), dtype=np.int64)
    n = len(X)
    t0 = time.time()
    for s in range(0, n, chunk):
        S = Q @ np.asarray(X[s:s + chunk], dtype=np.float32).T             # (nq, c)
        R = rank[:, assign[s:s + chunk]]                                    # (nq, c)
        for j in range(J):
            m = int(has[:, j].sum())            # queries 0..m-1 have a j-th relevant passage
            M = S[:m] > rel_score[:m, j][:, None] + 1e-6   # margin: d must not count itself
            total[:m, j] += M.sum(axis=1)
            Rj = R[:m]
            ii, cc = np.nonzero(M & (Rj < maxp))
            if len(ii):
                key = ii * maxp + Rj[ii, cc]
                hist[:m, j] += np.bincount(key, minlength=m * maxp).reshape(m, maxp)
        if (s // chunk) % 20 == 0:
            log(f"   evaluated {min(s + chunk, n):,}/{n:,} passages ({time.time() - t0:.0f}s)")
    cum = np.cumsum(hist, axis=2)
    nrel = has.sum(axis=1)
    out = {}
    for p in nprobes:
        found = has & (rel_rank < p) & (cum[:, :, p - 1] < k)
        out[p] = float(np.mean(found.sum(axis=1) / nrel))
    exhaustive = float(np.mean((has & (total < k)).sum(axis=1) / nrel))
    return out, exhaustive


def stage_evaluate(args, build, ws):
    man_path = os.path.join(ws, "manifest.json")
    if os.path.exists(man_path) and args.nprobe == "auto":
        log("evaluate: manifest exists, skipping (delete it to re-evaluate)")
        return
    data_dir = os.path.join(ws, "data")
    ids = load_json(os.path.join(build, "doc_ids.json"))
    queries = load_json(os.path.join(build, "queries.json"))
    qrels = load_json(os.path.join(build, "qrels.json"))
    X = np.load(os.path.join(build, "doc_embeddings.npy"), mmap_mode="r")
    Qall = np.load(os.path.join(build, "query_embeddings.npy")).astype(np.float32)
    C = np.load(os.path.join(data_dir, "centroids.npy"))
    assign = np.load(os.path.join(build, "assignments.npy"))
    row_of = {d: i for i, d in enumerate(ids)}

    keep, rel_rows = [], []
    for i, q in enumerate(queries):
        r = sorted({row_of[d] for d in qrels.get(q["_id"], []) if d in row_of})
        if r:
            keep.append(i)
            rel_rows.append(r)
    Q = Qall[keep]
    nprobes = [p for p in NPROBE_CANDIDATES if p <= min(args.max_nprobe, len(C))]
    log(f"evaluate: Recall@10 over {len(Q):,} queries for nprobe {nprobes} and exhaustive search")
    table, exhaustive = ivf_recall_table(Q, rel_rows, X, assign, C, nprobes)

    part_mb = {}
    for f in os.listdir(os.path.join(ws, "partitions")):
        part_mb[int(f[len("partition_"):-len(".npz")])] = os.path.getsize(os.path.join(ws, "partitions", f)) / 2**20
    sizes = np.array([part_mb[c] for c in sorted(part_mb)])
    if args.nprobe == "auto":
        goal = args.recall_target * exhaustive
        ok = [p for p in nprobes if table[p] >= goal]
        nprobe = ok[0] if ok else nprobes[-1]
    else:
        nprobe = int(args.nprobe)
        if nprobe not in table:
            table.update(ivf_recall_table(Q, rel_rows, X, assign, C, [nprobe])[0])

    print("\n   nprobe | Recall@10 | of exhaustive | MB read per query (avg)")
    for p in sorted(table):
        mark = "  <- chosen" if p == nprobe else ""
        print(f"   {p:6d} | {table[p]:9.4f} | {100 * table[p] / exhaustive:12.1f}% | {p * sizes.mean():8.1f}{mark}")
    print(f"   exhaustive Recall@10 = {exhaustive:.4f}\n")

    # experiment inputs (JSON, so no pandas version issues between machines)
    shutil.copy2(os.path.join(build, "query_embeddings.npy"), os.path.join(data_dir, "query_embeddings.npy"))
    save_json(os.path.join(data_dir, "queries.json"), [{"_id": q["_id"]} for q in queries])
    save_json(os.path.join(data_dir, "qrels.json"), qrels)
    save_json(os.path.join(data_dir, "doc_ids.json"), ids)

    counts = np.bincount(assign, minlength=len(C))
    manifest = {
        "name": args.name,
        "source": "BEIR Natural Questions (test queries, qrels score > 0)",
        "builder_version": BUILDER_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": MODEL_NAME, "max_length": args.max_length, "dim": int(C.shape[1]),
        "n_docs": len(ids), "n_queries": len(queries), "n_queries_with_qrels": len(Q),
        "n_partitions": int(len(C)),
        "vectors_per_partition": {"min": int(counts.min()), "mean": float(counts.mean()), "max": int(counts.max())},
        "partition_mb": {"min": float(sizes.min()), "mean": float(sizes.mean()), "max": float(sizes.max())},
        "total_mb": float(sizes.sum()),
        "nprobe": int(nprobe),
        "nprobe_rule": (f"smallest nprobe with Recall@10 >= {args.recall_target} x exhaustive"
                        if args.nprobe == "auto" else "set by --nprobe"),
        "recall_at_10": {str(p): table[p] for p in sorted(table)},
        "exhaustive_recall_at_10": exhaustive,
        "kmeans": {"iters": args.kmeans_iters, "sample": args.kmeans_sample, "seed": args.seed},
    }
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log(f"evaluate: nprobe = {nprobe} (Recall@10 {table[nprobe]:.4f}, exhaustive {exhaustive:.4f}); "
        f"wrote {man_path}")


# ---------------------------------------------------------------------------
# pack
# ---------------------------------------------------------------------------
def stage_pack(args, ws, out_dir):
    tar_path = os.path.join(out_dir, f"{args.name}.tar")
    if not os.path.exists(os.path.join(ws, "manifest.json")):
        raise RuntimeError("no manifest.json: run the evaluate stage first")
    log(f"pack: writing {tar_path}")
    with tarfile.open(tar_path + ".tmp", "w") as tf:   # no compression: float vectors do not compress
        tf.add(ws, arcname=args.name)
    os.replace(tar_path + ".tmp", tar_path)
    h = hashlib.sha256()
    with open(tar_path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    with open(tar_path + ".sha256", "w", newline="\n") as f:
        f.write(f"{h.hexdigest()}  {os.path.basename(tar_path)}\n")
    log(f"pack: {tar_path} ({os.path.getsize(tar_path) / 2**30:.2f} GB), sha256 {h.hexdigest()[:16]}...")


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", choices=sorted(PRESETS), help="named size (sets --name, --docs, --partitions)")
    ap.add_argument("--name", help="dataset name (folder and tar name)")
    ap.add_argument("--docs", help="number of passages, or 'all'")
    ap.add_argument("--partitions", type=int, help="number of IVF partitions")
    ap.add_argument("--nprobe", default="auto", help="'auto' (default) or a number")
    ap.add_argument("--recall-target", type=float, default=0.95,
                    help="auto nprobe: fraction of exhaustive Recall@10 to reach (default 0.95)")
    ap.add_argument("--max-nprobe", type=int, default=64)
    ap.add_argument("--out", default="datasets", help="output folder (default datasets/)")
    ap.add_argument("--zip", default=os.path.join("data", "nq.zip"), help="BEIR nq.zip location")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=8192, help="passages per embedding checkpoint")
    ap.add_argument("--reuse-embeddings", help="dataset folder (e.g. datasets/nq-full) whose vectors to reuse")
    ap.add_argument("--kmeans-iters", type=int, default=20)
    ap.add_argument("--kmeans-sample", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", default=",".join(STAGES), help=f"comma list of {STAGES}")
    args = ap.parse_args(argv)

    if args.preset:
        docs, parts = PRESETS[args.preset]
        args.name = args.name or args.preset
        args.docs = args.docs or (str(docs) if docs else "all")
        args.partitions = args.partitions or parts
    if not (args.name and args.docs and args.partitions):
        ap.error("give --preset, or all of --name, --docs and --partitions")
    args.docs = None if str(args.docs).lower() in ("all", "full") else int(args.docs)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in stages:
        if s not in STAGES:
            ap.error(f"unknown stage {s!r}")

    root = os.path.join(args.out, args.name)
    build, ws = os.path.join(root, "build"), os.path.join(root, "workspace")
    os.makedirs(build, exist_ok=True)
    os.makedirs(ws, exist_ok=True)
    settings = {"docs": args.docs, "partitions": args.partitions, "max_length": args.max_length}
    spath = os.path.join(build, "settings.json")
    if os.path.exists(spath) and load_json(spath) != settings:
        sys.exit(f"{build} was built with {load_json(spath)}; use another --name or delete {root}")
    save_json(spath, settings)
    log(f"dataset {args.name}: {args.docs or 'all'} passages, {args.partitions} partitions -> {root}")

    t0 = time.time()
    if "download" in stages:
        stage_download(args)
    if "select" in stages:
        stage_select(args, build)
    if "embed" in stages:
        stage_embed(args, build)
    if "cluster" in stages:
        stage_cluster(args, build, ws)
    if "evaluate" in stages:
        stage_evaluate(args, build, ws)
    if "pack" in stages:
        stage_pack(args, ws, args.out)
    log(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
