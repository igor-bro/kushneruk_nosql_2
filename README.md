# arXiv Semantic Hybrid Search

Semantic and hybrid retrieval over a subset of arXiv papers. Papers are embedded with **SPECTER2** (`allenai/specter2_base`) via [sentence-transformers](https://www.sbert.net/), indexed in **Pinecone**, and queried with dense search, abstract chunking, and a **BM25 + reciprocal rank fusion (RRF)** hybrid ranker.

Author: **Igor Kushneruk**

---

## Pipeline

1. **Data prep** (`scripts/01_prepare_data.py`) — read `data/arxiv-metadata-oai-snapshot.json`, keep the first 10 000 papers with title and abstract, write `data/arxiv_subset.parquet`.
2. **Embeddings** (`scripts/02_embed.py`) — encode `title [SEP] abstract` with `allenai/specter2_base`, `normalize_embeddings=True`, batch size 64 → `embeddings/embeddings.npy` (shape `(N, 768)`).
3. **Pinecone load** (`scripts/03_load_to_pinecone.py`) — create index `arxiv-papers` (dim 768, metric `dotproduct`) and upsert vectors with metadata (`arxiv_id`, `title`, `abstract`, `authors`, `year`, `category`).
4. **Semantic search** (`scripts/04_search.py`) — query Pinecone; optional metadata filters; compare local cosine / dot / L2 rankings on normalized embeddings.
5. **Chunking** (`scripts/05_chunking.py`) — on the 30 longest abstracts: fixed windows (120 words, overlap 20) vs sentence-aware semantic chunks (max 140 words); indexes `arxiv-chunks-fixed` and `arxiv-chunks-semantic`.
6. **Hybrid search** (`scripts/06_hybrid_search.py`) — BM25 (`rank_bm25.BM25Okapi`) over title+abstract, dense Pinecone retrieval, fuse with RRF (`k=60`).

```mermaid
flowchart LR
  A[arXiv metadata JSON] --> B[Prepare subset parquet]
  B --> C[SPECTER2 embeddings]
  C --> D[Pinecone index arxiv-papers]
  D --> E[Semantic search + filters]
  B --> F[Fixed / semantic chunking]
  F --> G[Chunk indexes]
  D --> H[Hybrid search]
  B --> H
  H --> I[BM25]
  H --> J[Vector]
  I --> K[RRF fuse]
  J --> K
```

---

## Tech stack

| Component | Choice (as used in code) |
| --- | --- |
| Embedding model | `allenai/specter2_base` via `sentence-transformers` |
| Vector DB | Pinecone serverless (`PINECONE_CLOUD` / `PINECONE_REGION`) |
| Similarity in index | `dotproduct` (embeddings L2-normalized) |
| Lexical retrieval | `rank-bm25` (`BM25Okapi`) |
| Fusion | Reciprocal rank fusion, `k_rrf=60` |
| Data | Kaggle [Cornell-University/arxiv](https://www.kaggle.com/datasets/Cornell-University/arxiv) metadata snapshot |
| Other | `pandas`, `numpy`, `pyarrow`, `python-dotenv`, `tqdm` |

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On CPU-only machines you may install a CPU build of PyTorch first, then the rest of `requirements.txt`:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Copy environment placeholders and set your key:

```bash
cp .env.example .env
# edit .env — set PINECONE_API_KEY
```

Download the arXiv metadata snapshot (Kaggle CLI) and place it under `data/`:

```bash
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
# expect: data/arxiv-metadata-oai-snapshot.json
```

Run the pipeline in order:

```bash
python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

Embedding 10 000 papers on CPU can take a long time (on the order of tens of minutes to over an hour, depending on hardware).

---

## Configuration

Variables (see `.env.example`):

| Variable | Purpose | Default in code |
| --- | --- | --- |
| `PINECONE_API_KEY` | Pinecone API key (required) | — |
| `PINECONE_CLOUD` | Serverless cloud | `aws` |
| `PINECONE_REGION` | Serverless region | `us-east-1` |

Do not commit `.env`. Generated artifacts `data/` and `embeddings/` are gitignored.

---

## Example queries and results

Captured from a run against the 10 000-paper subset (mostly 2007 metadata in that slice). Scores and rankings depend on the subset and index state.

### Semantic search (`04_search.py`)

Query: `teaching machines to recognize objects in pictures`

| Rank | Title (truncated) | Category | Score |
| --- | --- | --- | --- |
| 1 | Capturing knots in polymers | cond-mat.soft | 0.8288 |
| 2 | Symbolic sensors : one solution to the numerical-symbolic interface | physics.ins-det | 0.8263 |
| 3 | The Mathematics | math.HO | 0.8256 |

Filter `cs.LG` and `year >= 2020` returned no hits on this subset (papers are from 2007). Filter `year <= 2015` for `reinforcement learning` returned candidates such as *Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa* (cs.MA).

Local cosine and dot product top-5 matched on normalized embeddings; L2 used distance instead of similarity score.

### Chunk search (`05_chunking.py`)

On that run: **117** fixed chunks, **90** semantic chunks (30 longest abstracts). Example queries: `graph neural networks for chemistry`, `black hole thermodynamics`, `transformers for language understanding` — results differ between `arxiv-chunks-fixed` and `arxiv-chunks-semantic` (see script output when you re-run).

### Hybrid RRF (`06_hybrid_search.py`)

| Query | BM25 top-1 | Vector top-1 | Hybrid (RRF) top-1 |
| --- | --- | --- | --- |
| BERT fine-tuning | A New Measure of Fine Tuning (hep-ph) | Misere quotients for impartial games (math.CO) | A New Measure of Fine Tuning (hep-ph) |
| Yann LeCun convolutional networks | On Punctured Pragmatic Space-Time Codes (cs.IT) | Multilayer Perceptron with Functional Inputs (math.ST) | Optimization in Gradient Networks (cond-mat.stat-mech) |
| making computers understand human emotions from text | On the Development of Text Input Method (cs.CL) | Opinion Dynamics and Sociophysics (physics.soc-ph) | On the Development of Text Input Method (cs.CL) |

BM25 favors exact term matches; dense retrieval favors paraphrase-style similarity; RRF blends both ranked lists.

---

## Project structure

```
.
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── data/                          # gitignored — place arxiv-metadata-oai-snapshot.json here
├── embeddings/                    # gitignored — embeddings.npy
└── scripts/
    ├── 01_prepare_data.py
    ├── 02_embed.py
    ├── 03_load_to_pinecone.py
    ├── 04_search.py
    ├── 05_chunking.py
    └── 06_hybrid_search.py
```

---

## Ideas for improvement

- Larger or stratified subsets (by year / category) instead of the first 10 000 JSON lines.
- Evaluation harness (nDCG / Recall@k) with labeled queries.
- SPECTER2 adapters or domain-specific fine-tuning for retrieval.
- Pinecone hybrid / sparse vectors instead of a local BM25 corpus.
- Chunking over full text (when available), not only abstracts.
- Batch re-indexing and idempotent upserts keyed by `arxiv_id`.
- Lightweight demo UI (query box + side-by-side BM25 / vector / RRF).
- CI that lint-checks scripts without calling Pinecone or downloading the full dump.
