"""
Central configuration for the Table Retrieval System.
All tuneable parameters live here — change once, applied everywhere.
"""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # ── Project paths ──────────────────────────────────────────────────────────
    schema_dir: Path = BASE_DIR / "schema"
    embeddings_dir: Path = BASE_DIR / "embeddings"
    tables_file: str = "tables.json"
    relationships_file: str = "relationships.json"

    # ── Embedding model ────────────────────────────────────────────────────────
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache_file: str = "table_embeddings.pkl"
    embedding_batch_size: int = 32
    force_recompute_embeddings: bool = False

    # ── FAISS index ────────────────────────────────────────────────────────────
    use_faiss: bool = False          # set True for large schemas (>500 tables)
    faiss_index_file: str = "faiss.index"
    faiss_nlist: int = 10            # IVF clusters — tune for dataset size

    # ── Hybrid scoring weights ─────────────────────────────────────────────────
    bm25_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    embedding_weight: float = Field(default=0.55, ge=0.0, le=1.0)

    # ── Graph expansion ────────────────────────────────────────────────────────
    graph_boost_direct: float = 0.07     # boost for direct FK neighbours
    graph_boost_indirect: float = 0.02   # boost for 2-hop neighbours
    graph_max_hop: int = 2               # max graph traversal depth
    graph_penalty_unrelated: float = 0.0 # future use — penalise isolated tables

    # ── Retrieval defaults ─────────────────────────────────────────────────────
    default_top_k: int = 10
    max_top_k: int = 50
    score_threshold: float = 0.0          # absolute min score (0 = disabled)
    score_min_fraction: float = 0.34      # keep tables scoring >= top * fraction
    max_relevant_tables: int = 12         # hard cap after threshold filtering

    # ── BM25 tokenisation ──────────────────────────────────────────────────────
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # ── Caching ────────────────────────────────────────────────────────────────
    enable_query_cache: bool = True
    query_cache_ttl_seconds: int = 300   # 5 minutes
    query_cache_max_size: int = 512

    # ── API ────────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_title: str = "Table Retrieval API"
    api_version: str = "1.0.0"
    api_description: str = (
        "Production-quality semantic table retrieval system for E-Commerce databases. "
        "Given a natural language query, returns the most relevant database tables "
        "ranked by a hybrid BM25 + embedding + graph-expansion score."
    )
    debug: bool = False

    # ── Logging ────────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

    model_config = SettingsConfigDict(
        env_prefix="TR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Derived helpers ────────────────────────────────────────────────────────
    @property
    def tables_path(self) -> Path:
        return self.schema_dir / self.tables_file

    @property
    def relationships_path(self) -> Path:
        return self.schema_dir / self.relationships_file

    @property
    def embedding_cache_path(self) -> Path:
        return self.embeddings_dir / self.embedding_cache_file

    @property
    def faiss_index_path(self) -> Path:
        return self.embeddings_dir / self.faiss_index_file

    def validate_weights(self) -> None:
        total = round(self.bm25_weight + self.embedding_weight, 6)
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                f"bm25_weight ({self.bm25_weight}) + embedding_weight "
                f"({self.embedding_weight}) must sum to 1.0, got {total}"
            )


settings = Settings()
