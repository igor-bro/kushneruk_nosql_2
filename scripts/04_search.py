import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone()
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)
embeddings = np.load("embeddings/embeddings.npy")


def encode_query(query: str) -> np.ndarray:
    return model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]


def print_pinecone_results(title: str, query: str, flt: dict | None = None) -> None:
    qv = encode_query(query).tolist()
    res = index.query(vector=qv, top_k=TOP_K, include_metadata=True, filter=flt)
    print(f"\n=== {title} ===")
    print(f"Query: {query}")
    for rank, m in enumerate(res["matches"], start=1):
        md = m["metadata"]
        print(
            f"{rank}. {md.get('title','')[:90]} | {md.get('category')} | {md.get('year')} | score={m['score']:.4f}"
        )
        print(f"   {md.get('abstract','')[:160]}...")


def top_local(query_vec: np.ndarray, metric: str, k: int = 5):
    if metric == "cosine":
        scores = embeddings @ query_vec
        idx = np.argsort(-scores)[:k]
        return idx, scores[idx]
    if metric == "dot":
        scores = embeddings @ query_vec
        idx = np.argsort(-scores)[:k]
        return idx, scores[idx]
    if metric == "l2":
        dists = np.linalg.norm(embeddings - query_vec, axis=1)
        idx = np.argsort(dists)[:k]
        return idx, dists[idx]
    raise ValueError("Unknown metric")


def print_local_metric(query: str, metric: str) -> None:
    qv = encode_query(query)
    idxs, vals = top_local(qv, metric, k=5)
    print(f"\n=== Local metric: {metric} ===")
    for rank, (i, v) in enumerate(zip(idxs, vals), start=1):
        row = df.iloc[int(i)]
        label = "dist" if metric == "l2" else "score"
        print(f"{rank}. {row['title'][:90]} | {row['category']} | {row['year']} | {label}={float(v):.4f}")


def main() -> None:
    q1 = "teaching machines to recognize objects in pictures"
    print_pinecone_results("Семантичний пошук", q1)

    q2 = "reinforcement learning"
    print_pinecone_results(
        "Пошук з фільтром: cs.LG за останні 5 років",
        q2,
        flt={"$and": [{"category": {"$eq": "cs.LG"}}, {"year": {"$gte": 2020}}]},
    )
    print_pinecone_results(
        "Пошук з фільтром: до 2015 року",
        q2,
        flt={"year": {"$lte": 2015}},
    )

    for metric in ["cosine", "dot", "l2"]:
        print_local_metric(q1, metric)


if __name__ == "__main__":
    main()
