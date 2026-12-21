# Original 100k pipeline (step1 -> step2 -> step3 -> pack_for_cloud.py -> GitHub release bundle).
# For other dataset sizes use prepare_dataset.py, which does all of these steps (see docs/ORACLE_WALKTHROUGH.md).
import os
import ssl
import json
import zipfile
import urllib.request
import pandas as pd

os.makedirs("data", exist_ok=True)
zip_path = "data/nq.zip"
url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip"

if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 10_000_000:
    print("1. Downloading Natural Questions (BEIR nq.zip, ~350 MB)...")
    ctx = ssl._create_unverified_context()
    with urllib.request.urlopen(url, context=ctx) as response, open(zip_path, "wb") as out_file:
        total_size = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 256  # 256 KB
        chunk_count = 0
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            chunk_count += 1
            if total_size > 0 and chunk_count % 80 == 0:
                pct = min(100.0, downloaded * 100.0 / total_size)
                print(f"   Downloaded {downloaded / (1024*1024):.1f} MB ({pct:.1f}%)")
    print("   Download complete!")

print("2. Reading queries and ground-truth labels (qrels) from zip...")
with zipfile.ZipFile(zip_path, "r") as zf:
    with zf.open("nq/qrels/test.tsv") as f:
        qrels_df = pd.read_csv(f, sep="\t")
    qrels_df = qrels_df[qrels_df["score"] > 0].reset_index(drop=True)

    valid_query_ids = set(qrels_df["query-id"].astype(str))
    needed_doc_ids = set(qrels_df["corpus-id"].astype(str))

    queries = []
    with zf.open("nq/queries.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if str(row["_id"]) in valid_query_ids:
                queries.append({"_id": str(row["_id"]), "text": row["text"]})
    queries_df = pd.DataFrame(queries)

    print(f"Loaded {len(queries_df)} queries needing {len(needed_doc_ids)} ground-truth documents.")
    print("3. Extracting all ground-truth docs + filler up to 100,000 docs...")

    target_total = 100_000
    max_filler = target_total - len(needed_doc_ids)

    kept_docs = []
    found_needed = set()
    filler_count = 0

    with zf.open("nq/corpus.jsonl") as f:
        for idx, line in enumerate(f, start=1):
            row = json.loads(line)
            doc_id = str(row["_id"])
            if doc_id in needed_doc_ids and doc_id not in found_needed:
                kept_docs.append({
                    "doc_id": doc_id,
                    "title": row.get("title", ""),
                    "text": row["text"]
                })
                found_needed.add(doc_id)
            elif filler_count < max_filler and doc_id not in needed_doc_ids:
                kept_docs.append({
                    "doc_id": doc_id,
                    "title": row.get("title", ""),
                    "text": row["text"]
                })
                filler_count += 1

            if idx % 250_000 == 0:
                print(f"   Scanned {idx:,} passages | Ground-truth found: {len(found_needed)}/{len(needed_doc_ids)}")

            if len(found_needed) == len(needed_doc_ids) and filler_count >= max_filler:
                print(f"   All {len(needed_doc_ids)} ground-truth docs found at passage {idx:,}! Stopping scan.")
                break

corpus_df = pd.DataFrame(kept_docs).drop_duplicates(subset=["doc_id"]).head(target_total)

corpus_df.to_pickle("data/corpus_100k.pkl")
queries_df.to_pickle("data/queries.pkl")
qrels_df.to_pickle("data/qrels.pkl")

print("\nDone!")
print(f"Saved documents: {len(corpus_df)}")
print(f"Saved queries:   {len(queries_df)}")
print(f"Saved qrels:     {len(qrels_df)}")