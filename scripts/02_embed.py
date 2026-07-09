import os
import sys
import time
from datetime import datetime

# Небуферизований вивід — повідомлення з'являються одразу
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def main() -> None:
    log("Старт 02_embed.py")

    log("Імпорт numpy і pandas...")
    import numpy as np
    import pandas as pd

    log("Імпорт sentence_transformers (завантажує torch — на WSL+/mnt/d це 2–5 хв, зачекайте)...")
    t0 = time.time()
    from sentence_transformers import SentenceTransformer

    log(f"Залежності завантажено за {time.time() - t0:.1f} с")

    log(f"Читаємо {INPUT_FILE}...")
    df = pd.read_parquet(INPUT_FILE)
    texts = (df["title"].astype(str) + " [SEP] " + df["abstract"].astype(str)).tolist()
    log(f"Підготовлено текстів: {len(texts)}")

    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    if os.path.isdir(cache_dir):
        log(f"Кеш HuggingFace: {cache_dir} (модель може вже бути локально)")

    log(f"Завантаження моделі {MODEL_NAME}...")
    t1 = time.time()
    model = SentenceTransformer(MODEL_NAME)
    log(f"Модель готова за {time.time() - t1:.1f} с")

    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    log(f"Ембеддинг: {len(texts)} текстів, batch={BATCH_SIZE}, ~{total_batches} батчів (CPU: 30–90 хв)")
    t2 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    log(f"Ембеддинг завершено за {(time.time() - t2) / 60:.1f} хв")

    os.makedirs("embeddings", exist_ok=True)
    log(f"Зберігаємо {OUTPUT_FILE}...")
    np.save(OUTPUT_FILE, embeddings)

    log(f"Кількість текстів: {len(texts)}")
    log(f"Форма ембеддингів: {embeddings.shape}")
    log(f"Розмірність: {embeddings.shape[1]}")
    log(f"Норма першого вектора: {np.linalg.norm(embeddings[0]):.6f}")
    log(f"Готово: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
