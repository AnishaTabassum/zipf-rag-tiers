# Original 100k pipeline (step1 -> step2 -> step3 -> pack_for_cloud.py -> GitHub release bundle).
# For other dataset sizes use prepare_dataset.py, which does all of these steps (see docs/ORACLE_WALKTHROUGH.md).
import os
import json
import zipfile
import pandas as pd

print("1. Extracting lightweight doc_id list...")
corpus_df = pd.read_pickle("data/corpus_100k.pkl")
doc_ids = corpus_df["doc_id"].astype(str).tolist()
with open("data/doc_ids.json", "w") as f:
    json.dump(doc_ids, f)

files_to_pack = [
    ("data/centroids.npy", "data/centroids.npy"),
    ("data/partitions_meta.pkl", "data/partitions_meta.pkl"),
    ("data/queries.pkl", "data/queries.pkl"),
    ("data/qrels.pkl", "data/qrels.pkl"),
    ("data/query_embeddings.npy", "data/query_embeddings.npy"),
    ("data/doc_ids.json", "data/doc_ids.json"),
]

for pid in range(100):
    src = f"storage/ssd/partition_{pid:03d}.npz"
    dst = f"partitions/partition_{pid:03d}.npz"
    if not os.path.exists(src):
        raise FileNotFoundError(f"Missing {src}")
    files_to_pack.append((src, dst))

bundle_path = "rag_cloud_bundle.zip"
print(f"2. Creating {bundle_path} with {len(files_to_pack)} files...")

with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_STORED) as zf:
    for src, dst in files_to_pack:
        zf.write(src, arcname=dst)

size_mb = os.path.getsize(bundle_path) / (1024 ** 2)
print(f"\nDone! Created {bundle_path} ({size_mb:.2f} MB)")