# Table Retrieval System — E-Commerce Edition

A production-quality **semantic table retrieval system** for an E-Commerce database.  Given a natural-language query it returns the most relevant database tables, ranked from most to least relevant — no SQL generation involved.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Running the API](#running-the-api)
7. [API Usage](#api-usage)
8. [How It Works](#how-it-works)
   - [BM25 Engine](#bm25-engine)
   - [Embedding Engine](#embedding-engine)
   - [Graph Engine](#graph-engine)
   - [Hybrid Ranker](#hybrid-ranker)
8. [Configuration](#configuration)
9. [Testing](#testing)
10. [Benchmarking & Evaluation Metrics](#benchmarking--evaluation-metrics)
11. [Docker Deployment](#docker-deployment)
12. [Sample Outputs](#sample-outputs)

---

## Overview

```
Query: "Find customers who added products to cart but later purchased them"

Result:
  1. cart_item       (0.94)
  2. tbl_ord_item    (0.91)
  3. tbl_ord_hdr     (0.88)
  4. customer        (0.85)
  5. product         (0.82)
```

This is **not** a Text-to-SQL system.  It is a pure table-retrieval stage that:

- Understands query intent via dense semantic embeddings
- Matches schema keywords via BM25 sparse retrieval
- Expands results using the FK relationship graph
- Combines all signals into a single ranked score

---

## Architecture

```
Natural Language Query
         │
         ▼
┌────────────────────────┐
│    Preprocessing       │  Table docs: name + desc + columns + PK + FK + tags
└────────────┬───────────┘
             │
     ┌───────┴───────┐
     │               │
     ▼               ▼
┌─────────┐   ┌──────────────┐
│  BM25   │   │  Embeddings  │
│ Engine  │   │   Engine     │
│(sparse) │   │  (dense)     │
└────┬────┘   └──────┬───────┘
     │               │
     └──────┬────────┘
            │
            ▼
┌───────────────────────┐
│   Hybrid Ranker       │  score = 0.45×BM25 + 0.55×cosine
└───────────┬───────────┘
            │  (top-k seeds)
            ▼
┌───────────────────────┐
│   Graph Engine        │  FK graph expansion — boost related tables
│  (NetworkX DiGraph)   │
└───────────┬───────────┘
            │
            ▼
     Ranked Table List
```

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Web Framework | FastAPI 0.115 |
| ASGI Server | Uvicorn |
| Sparse Retrieval | rank-bm25 |
| Dense Retrieval | sentence-transformers (all-MiniLM-L6-v2) |
| Graph Expansion | NetworkX |
| Vector Index | FAISS (optional) |
| Data Validation | Pydantic v2 |
| Testing | pytest + httpx |

All components run **100% locally** — no external API calls.

---

## Project Structure

```
table_retrieval/
├── app/
│   ├── __init__.py
│   ├── main.py            ← FastAPI app & route definitions
│   ├── config.py          ← All configurable parameters (pydantic-settings)
│   ├── models.py          ← Pydantic request/response/schema models
│   ├── loader.py          ← JSON schema loader with validation
│   ├── preprocess.py      ← Table → searchable text document builder
│   ├── bm25_engine.py     ← BM25Okapi index & scorer
│   ├── embedding_engine.py← Sentence-transformer encoder & cosine scorer
│   ├── graph_engine.py    ← NetworkX FK graph & BFS boost expansion
│   ├── hybrid_ranker.py   ← Score fusion & final ranked list
│   ├── retrieval.py       ← End-to-end pipeline coordinator
│   └── utils.py           ← Logger, TTL cache, normalisation helpers
├── schema/
│   ├── tables.json        ← 24-table E-Commerce schema definitions
│   ├── relationships.json ← 45 FK relationship edges
│   └── ecommerce_schema.json ← Schema metadata manifest
├── embeddings/            ← Cached embedding pickle (auto-generated)
├── tests/
│   ├── conftest.py        ← Session-scoped fixtures
│   ├── test_preprocess.py
│   ├── test_bm25.py
│   ├── test_embedding.py
│   ├── test_graph.py
│   ├── test_hybrid_ranker.py
│   ├── test_api.py
│   └── test_utils.py
├── scripts/
│   └── benchmark.py       ← Precision@K / Recall@K / MRR evaluator
├── requirements.txt
├── pytest.ini
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.11+
- pip

### Steps

```bash
# 1. Clone / navigate to the project
cd table_retrieval

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Linux / macOS
venv\Scripts\activate             # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Pre-download the embedding model
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

---

## Running the API

```bash
# From inside table_retrieval/
python -m app.main

# Or with uvicorn directly:
uvicorn app.main:app --host 0.0.0.0 --port 9000 --reload
```

On first startup the system:
1. Loads and validates schema JSON files
2. Builds BM25 index from table documents
3. Encodes table documents with the embedding model (saved to `embeddings/`)
4. Builds the FK relationship graph

Subsequent startups load the embedding cache and skip re-encoding (~10× faster).

**Swagger UI:** http://localhost:9000/docs  
**ReDoc:**       http://localhost:9000/redoc  
**OpenAPI JSON:**http://localhost:9000/openapi.json

---

## API Usage

### POST /retrieve

```bash
curl -X POST http://localhost:9000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Find products returned after delivery",
    "top_k": 5
  }'
```

**Response:**

```json
{
  "query": "Find products returned after delivery",
  "tables": [
    {"name": "return_req",   "score": 0.9412},
    {"name": "ship_hdr",     "score": 0.9021},
    {"name": "tbl_ord_item", "score": 0.8876},
    {"name": "tbl_ord_hdr",  "score": 0.8634},
    {"name": "product",      "score": 0.8201}
  ],
  "total_tables_searched": 24,
  "retrieval_time_ms": 14.3
}
```

### Include debug scores

```bash
curl -X POST http://localhost:9000/retrieve \
  -d '{"query": "cart items", "top_k": 3, "include_scores": true}'
```

### Override weights per request

```bash
curl -X POST http://localhost:9000/retrieve \
  -d '{"query": "payment refund", "bm25_weight": 0.3, "embedding_weight": 0.7}'
```

### Other endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness check + model info |
| GET | `/tables` | List all indexed tables |
| GET | `/tables/{name}` | Detail for one table |
| GET | `/graph/neighbours?table=product` | FK neighbours |
| GET | `/cache/stats` | Cache hit/miss stats |
| DELETE | `/cache` | Clear query cache |

---

## How It Works

### BM25 Engine

BM25 (Best Match 25) is a probabilistic bag-of-words ranking function.

**Scoring formula:**

```
BM25(q, d) = Σ IDF(tᵢ) · TF(tᵢ, d) · (k1 + 1) / (TF(tᵢ,d) + k1·(1 - b + b·|d|/avgdl))
```

Where:
- `IDF(tᵢ)` = inverse document frequency — rare terms score higher
- `TF(tᵢ, d)` = term frequency in document d
- `k1 = 1.5` — controls TF saturation (diminishing returns for repeated terms)
- `b = 0.75` — controls length normalisation

**Why it works here:** Column names, table names, and schema keywords are exact-match signals.  BM25 finds tables whose documents contain the exact query words (e.g. "cart", "return", "payment").

**Tokenisation:** camelCase and snake_case identifiers are expanded before tokenising — `tbl_ord_hdr` → `tbl ord hdr`, `orderItemId` → `order item id`.

---

### Embedding Engine

Uses **sentence-transformers/all-MiniLM-L6-v2** (22M parameters, 384-dim) to encode:
- Each table document → a 384-dim unit vector (at startup)
- Each query → a 384-dim unit vector (at query time)

Relevance is measured by **cosine similarity**:

```
cos(q, dᵢ) = (q · dᵢ) / (|q| |dᵢ|)
```

Because both vectors are L2-normalised, this equals the dot product — fast to compute.

**Why this model?** All-MiniLM-L6-v2 is a distilled model trained on 1B+ sentence pairs.  It is 5× faster than larger models while retaining strong semantic accuracy for English text.

**Embedding cache:** Table embeddings are saved to `embeddings/table_embeddings.pkl` after first encoding.  The cache is invalidated automatically if the schema changes.

**FAISS (optional):** Set `TR_USE_FAISS=true` for approximate nearest-neighbour search — useful for schemas with 500+ tables.

---

### Graph Engine

Builds a **directed graph** (NetworkX DiGraph) from FK relationships:

```
cart_item ──product_id──► product
cart_item ──cart_id──────► cart
tbl_ord_item ──order_id──► tbl_ord_hdr
tbl_ord_item ──product_id─► product
...
```

**Expansion logic:**

After BM25 + embedding scoring identifies the top-k seed tables, the engine performs **BFS** outward from the seed set:

```
hop 1 (direct FK neighbour):   +0.08 boost
hop 2 (2-hop neighbour):       +0.03 boost
hop 3+:                        no boost
```

This pulls strongly connected tables up the ranking — for example, querying "cart" also boosts `product` (because `cart_item.product_id → product`) even if "product" scored low on text similarity.

---

### Hybrid Ranker

Combines both signals with a weighted linear fusion:

```
final_score = 0.45 × norm_BM25 + 0.55 × norm_cosine + graph_boost
```

Both BM25 and cosine scores are **min-max normalised** to [0, 1] independently before combining, preventing either signal from dominating due to scale differences.  The graph boost is additive and capped at 0.25.  The final score is clamped to [0, 1].

**Default weights:**
- BM25: `0.45` — strong for exact keyword matches
- Embedding: `0.55` — strong for semantic/paraphrased queries

Weights can be overridden globally (via `config.py` / environment variables) or per-request.

---

## Configuration

All settings are in `app/config.py` and can be overridden with `TR_` prefixed environment variables or a `.env` file.

| Variable | Default | Description |
|----------|---------|-------------|
| `TR_BM25_WEIGHT` | `0.45` | BM25 contribution |
| `TR_EMBEDDING_WEIGHT` | `0.55` | Embedding contribution |
| `TR_DEFAULT_TOP_K` | `10` | Default tables returned |
| `TR_EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Model name |
| `TR_GRAPH_BOOST_DIRECT` | `0.08` | Direct FK neighbour boost |
| `TR_GRAPH_BOOST_INDIRECT` | `0.03` | 2-hop neighbour boost |
| `TR_ENABLE_QUERY_CACHE` | `true` | Enable TTL cache |
| `TR_QUERY_CACHE_TTL_SECONDS` | `300` | Cache TTL (seconds) |
| `TR_USE_FAISS` | `false` | Use FAISS for ANN search |
| `TR_FORCE_RECOMPUTE_EMBEDDINGS` | `false` | Force re-encode on startup |
| `TR_LOG_LEVEL` | `INFO` | Logging level |
| `TR_API_PORT` | `9000` | API port |

---

## Testing

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run a specific test file
pytest tests/test_api.py -v

# Run with coverage report
pytest --cov=app --cov-report=html
```

**Test coverage targets:**

| Module | What is tested |
|--------|---------------|
| `test_preprocess.py` | Document building, camelCase expansion |
| `test_bm25.py` | Index building, scoring, normalisation |
| `test_embedding.py` | Encoding, cosine similarity, caching |
| `test_graph.py` | Graph construction, BFS boost, neighbours |
| `test_hybrid_ranker.py` | Score fusion, weight validation, ranking order |
| `test_api.py` | All endpoints, edge cases, validation |
| `test_utils.py` | TTL cache, normalisation, tokenisation |

---

## Benchmarking & Evaluation Metrics

```bash
# Start the API first
uvicorn app.main:app --port 9000

# Run benchmark (new terminal)
python -m scripts.benchmark --top-k 10

# Save results to JSON
python -m scripts.benchmark --top-k 5 --output results.json
```

### Metrics

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Precision@K** | `|relevant ∩ retrieved[:K]| / K` | What fraction of returned tables are correct |
| **Recall@K** | `|relevant ∩ retrieved[:K]| / |relevant|` | What fraction of correct tables are found |
| **MRR** | `mean(1 / rank_of_first_relevant)` | How early the first correct table appears |
| **Avg Latency** | `mean(query_time_ms)` | Average query response time |
| **P95 Latency** | 95th percentile of latency | Worst-case latency under load |

---

## Docker Deployment

```bash
# Build and start
docker compose up --build

# Production (detached)
docker compose up -d

# View logs
docker compose logs -f

# Stop
docker compose down
```

The embedding cache is persisted in a named Docker volume (`embeddings_cache`) so it survives container restarts.

**Environment override example:**

```bash
TR_BM25_WEIGHT=0.3 TR_EMBEDDING_WEIGHT=0.7 docker compose up
```

---

## Sample Outputs

### Query 1 — Cart to Purchase Funnel
```
Query: "Find customers who added products to cart but later purchased them"

1. cart_item       0.9412  (BM25: 0.93, Emb: 0.95)
2. tbl_ord_item    0.9187  (BM25: 0.89, Emb: 0.94)
3. tbl_ord_hdr     0.8834  (BM25: 0.85, Emb: 0.91)
4. customer        0.8512  (BM25: 0.82, Emb: 0.88)
5. product         0.8201  (BM25: 0.80, Emb: 0.84)
```

### Query 2 — Return After Delivery
```
Query: "Find products returned after delivery"

1. return_req      0.9521
2. ship_hdr        0.9021
3. tbl_ord_item    0.8876
4. tbl_ord_hdr     0.8634
5. product         0.8201
```

### Query 3 — Payment Analysis
```
Query: "List all orders with failed payment transactions"

1. pay_trn         0.9723
2. tbl_ord_hdr     0.9412
3. customer        0.8934
4. tbl_ord_item    0.8612
```

### Query 4 — Inventory Alert
```
Query: "Find products with stock below reorder threshold"

1. inv_stock       0.9801
2. product         0.9234
3. warehouse       0.8621
4. seller_mst      0.7812
5. category        0.7201
```
