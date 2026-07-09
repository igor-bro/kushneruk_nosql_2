import os
import re
from typing import List

import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"
BATCH_SIZE = 200

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")


def fixed_chunks(text: str, size: int = 120, overlap: int = 20) -> List[str]:
    words = text.split()
    chunks = []
    step = max(1, size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def semantic_chunks(text: str, max_words: int = 140) -> List[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks, current = [], []
    cur_len = 0
    for sent in sentences:
        sent_len = len(sent.split())
        if cur_len + sent_len > max_words and current:
            chunks.append(" ".join(current))
            current, cur_len = [sent], sent_len
        else:
            current.append(sent)
            cur_len += sent_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def ensure_index(name: str) -> None:
    existing = [i["name"] for i in pc.list_indexes()]
    if name not in existing:
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="dotproduct",
            spec=ServerlessSpec(
                cloud=os.getenv("PINECONE_CLOUD", "aws"),
                region=os.getenv("PINECONE_REGION", "us-east-1"),
            ),
        )


def build_chunks(top30: pd.DataFrame, strategy: str):
    items = []
    for _, row in top30.iterrows():
        text = str(row["abstract"])
        chunks = fixed_chunks(text) if strategy == "fixed" else semantic_chunks(text)
        for ci, ch in enumerate(chunks):
            items.append(
                {
                    "arxiv_id": str(row["id"]),
                    "title": str(row["title"]),
                    "chunk_text": ch,
                    "chunk_no": ci,
                    "year": int(row["year"]),
                    "category": str(row["category"]),
                }
            )
    return items


def upsert_chunks(index_name: str, items: list[dict], prefix: str) -> None:
    ensure_index(index_name)
    index = pc.Index(index_name)
    texts = [x["chunk_text"] for x in items]
    embs = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    for start in tqdm(range(0, len(items), BATCH_SIZE), desc=f"Upsert {index_name}"):
        vectors = []
        end = min(start + BATCH_SIZE, len(items))
        for i in range(start, end):
            md = items[i]
            vectors.append(
                {
                    "id": f"{prefix}_{i}",
                    "values": embs[i].tolist(),
                    "metadata": {
                        "arxiv_id": md["arxiv_id"],
                        "title": md["title"][:300],
                        "chunk_text": md["chunk_text"][:1200],
                        "chunk_no": md["chunk_no"],
                        "year": md["year"],
                        "category": md["category"],
                    },
                }
            )
        index.upsert(vectors=vectors)


def search_chunks(index_name: str, queries: list[str], top_k: int = 5) -> None:
    index = pc.Index(index_name)
    print(f"\n=== Пошук в {index_name} ===")
    for q in queries:
        qv = model.encode([q], normalize_embeddings=True)[0].tolist()
        res = index.query(vector=qv, top_k=top_k, include_metadata=True)
        print(f"\nQuery: {q}")
        for i, m in enumerate(res["matches"], start=1):
            md = m["metadata"]
            print(f"{i}. {md['title'][:80]} | chunk#{md['chunk_no']} | score={m['score']:.4f}")
            print(f"   {md['chunk_text'][:140]}...")


def main() -> None:
    top30 = df.assign(abs_len=df["abstract"].astype(str).str.split().str.len()).sort_values("abs_len", ascending=False).head(30)

    fixed_items = build_chunks(top30, "fixed")
    sem_items = build_chunks(top30, "semantic")

    print(f"Fixed chunks: {len(fixed_items)}")
    print(f"Semantic chunks: {len(sem_items)}")

    upsert_chunks(FIXED_INDEX, fixed_items, "fixed")
    upsert_chunks(SEMANTIC_INDEX, sem_items, "sem")

    test_queries = [
        "graph neural networks for chemistry",
        "black hole thermodynamics",
        "transformers for language understanding",
    ]
    search_chunks(FIXED_INDEX, test_queries)
    search_chunks(SEMANTIC_INDEX, test_queries)


if __name__ == "__main__":
    main()
