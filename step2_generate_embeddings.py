# Original 100k pipeline (step1 -> step2 -> step3 -> pack_for_cloud.py -> GitHub release bundle).
# For other dataset sizes use prepare_dataset.py, which does all of these steps (see docs/ORACLE_WALKTHROUGH.md).
import os
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 128
MAX_LENGTH = 128  # Covers title + core passage context efficiently on CPU

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("1. Loading saved dataset from data/...")
corpus_df = pd.read_pickle("data/corpus_100k.pkl")
queries_df = pd.read_pickle("data/queries.pkl")
print(f"   Loaded {len(corpus_df):,} documents and {len(queries_df):,} queries.")

print(f"2. Loading embedding model ({MODEL_NAME})...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)
model.eval()


def encode_texts(texts, label="texts"):
    all_embeddings = []
    total = len(texts)
    start_time = time.time()

    with torch.no_grad():
        for start_idx in range(0, total, BATCH_SIZE):
            batch = texts[start_idx : start_idx + BATCH_SIZE]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt"
            ).to(device)

            output = model(**encoded)
            token_embeddings = output.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)

            all_embeddings.append(normalized.cpu().numpy().astype(np.float32))

            processed = min(start_idx + BATCH_SIZE, total)
            if processed % 10_240 == 0 or processed == total:
                elapsed = time.time() - start_time
                rate = processed / max(elapsed, 1e-6)
                eta = (total - processed) / max(rate, 1e-6)
                print(f"   [{label}] {processed:,}/{total:,} ({processed*100/total:.1f}%) | "
                      f"Speed: {rate:.0f} docs/s | ETA: {eta:.0f}s")

    return np.vstack(all_embeddings)


print("3. Encoding queries...")
query_texts = queries_df["text"].fillna("").tolist()
query_embeddings = encode_texts(query_texts, label="Queries")
np.save("data/query_embeddings.npy", query_embeddings)

print("4. Encoding 100,000 documents (this takes ~3-5 minutes on CPU)...")
doc_texts = (
    corpus_df["title"].fillna("") + ". " + corpus_df["text"].fillna("")
).tolist()
doc_embeddings = encode_texts(doc_texts, label="Docs")
np.save("data/doc_embeddings.npy", doc_embeddings)

print("\nDone!")
print(f"Saved data/query_embeddings.npy -> shape {query_embeddings.shape}, size {query_embeddings.nbytes / (1024**2):.1f} MB")
print(f"Saved data/doc_embeddings.npy   -> shape {doc_embeddings.shape}, size {doc_embeddings.nbytes / (1024**2):.1f} MB")