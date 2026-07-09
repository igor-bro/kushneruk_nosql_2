import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200


def ensure_index(pc: Pinecone) -> None:
    existing = [i["name"] for i in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric="dotproduct",
            spec=ServerlessSpec(
                cloud=os.getenv("PINECONE_CLOUD", "aws"),
                region=os.getenv("PINECONE_REGION", "us-east-1"),
            ),
        )


def main() -> None:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    ensure_index(pc)
    index = pc.Index(INDEX_NAME)

    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    embs = np.load(INPUT_EMBEDDINGS)

    if len(df) != len(embs):
        raise ValueError(f"Розміри не збігаються: df={len(df)} vs embeddings={len(embs)}")

    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Upsert у Pinecone"):
        end = min(start + BATCH_SIZE, len(df))
        vectors = []
        for i in range(start, end):
            row = df.iloc[i]
            vectors.append(
                {
                    "id": f"paper_{i}",
                    "values": embs[i].tolist(),
                    "metadata": {
                        "arxiv_id": str(row["id"]),
                        "title": str(row["title"])[:300],
                        "abstract": str(row["abstract"])[:500],
                        "authors": str(row["authors"])[:200],
                        "year": int(row["year"]),
                        "category": str(row["category"]),
                    },
                }
            )
        index.upsert(vectors=vectors)

    stats = index.describe_index_stats()
    total = stats.get("total_vector_count", "unknown")
    print(f"Завантаження завершено. Векторів в індексі: {total}")


if __name__ == "__main__":
    main()
