import re
from collections import defaultdict

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10

pc = Pinecone()
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def tok(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


corpus = (df["title"].astype(str) + " " + df["abstract"].astype(str)).tolist()
tokenized_corpus = [tok(x) for x in corpus]
bm25 = BM25Okapi(tokenized_corpus)


def bm25_search(query: str, top_k: int = TOP_K):
    scores = bm25.get_scores(tok(query))
    idx = np.argsort(-scores)[:top_k]
    return [(f"paper_{i}", float(scores[i])) for i in idx]


def vector_search(query: str, top_k: int = TOP_K):
    qv = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()
    res = index.query(vector=qv, top_k=top_k, include_metadata=True)
    return [(m["id"], float(m["score"])) for m in res["matches"]]


def rrf_fuse(rankings: list[list[tuple[str, float]]], k_rrf: int = 60, top_k: int = 5):
    score = defaultdict(float)
    for ranked in rankings:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            score[doc_id] += 1.0 / (k_rrf + rank)
    fused = sorted(score.items(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]


def row_by_doc_id(doc_id: str):
    idx = int(doc_id.split("_")[1])
    return df.iloc[idx]


def print_results(title: str, results):
    print(f"\n=== {title} ===")
    for i, (doc_id, score) in enumerate(results[:5], start=1):
        row = row_by_doc_id(doc_id)
        print(f"{i}. {row['title'][:90]} | {row['category']} | {row['year']} | score={score:.4f}")


def main() -> None:
    queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text",
    ]

    for q in queries:
        bm = bm25_search(q, top_k=TOP_K)
        vc = vector_search(q, top_k=TOP_K)
        hy = rrf_fuse([bm, vc], k_rrf=60, top_k=5)

        print(f"\n\n######## Query: {q} ########")
        print_results("BM25", bm)
        print_results("Vector (Pinecone)", vc)
        print_results("Hybrid RRF", hy)


if __name__ == "__main__":
    main()
