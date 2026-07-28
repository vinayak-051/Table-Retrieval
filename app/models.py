"""
Pydantic models for API request/response contracts and internal data structures.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field, field_validator


# ── Schema data models ─────────────────────────────────────────────────────────

class ForeignKey(BaseModel):
    """Represents a single foreign-key reference."""
    column: str
    ref_table: str
    ref_column: str


class TableSchema(BaseModel):
    """Parsed representation of a single database table."""
    name: str
    description: str
    columns: list[str] = Field(default_factory=list)
    primary_keys: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKey] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def name_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Table name cannot be empty")
        return v.strip().lower()


class Relationship(BaseModel):
    """Represents a FK relationship edge in the schema graph."""
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    relationship_type: str = "many_to_one"


# ── Scored result models ───────────────────────────────────────────────────────

class TableScore(BaseModel):
    """A table and its final composite retrieval score."""
    name: str
    score: float = Field(..., ge=0.0, le=1.0)
    bm25_score: float | None = None
    embedding_score: float | None = None
    graph_boost: float | None = None

    class Config:
        json_schema_extra = {
            "example": {
                "name": "tbl_ord_hdr",
                "score": 0.91,
                "bm25_score": 0.88,
                "embedding_score": 0.93,
                "graph_boost": 0.08,
            }
        }


class IntermediateScores(BaseModel):
    """Debug payload showing per-engine raw scores for a query (not exposed by default)."""
    table_name: str
    raw_bm25: float
    raw_embedding: float
    normalised_bm25: float
    normalised_embedding: float
    graph_boost: float
    final_score: float


# ── API request / response models ─────────────────────────────────────────────

class RetrieveRequest(BaseModel):
    """Request body for POST /retrieve."""
    query: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Natural language query describing the data operation",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of tables to return",
    )
    include_scores: bool = Field(
        default=False,
        description="Include per-engine debug scores in response",
    )
    bm25_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override BM25 weight (must sum to 1 with embedding_weight)",
    )
    embedding_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override embedding weight (must sum to 1 with bm25_weight)",
    )
    score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Min absolute score to include a table. None = auto (gap detection).",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        return v.strip()

    class Config:
        json_schema_extra = {
            "example": {
                "query": "Find customers who added products to cart but later purchased them",
                "top_k": 5,
                "include_scores": False,
            }
        }


class RetrieveResponse(BaseModel):
    """Response body for POST /retrieve."""
    query: str
    tables: list[str]
    total_tables_searched: int
    retrieval_time_ms: float
    debug_scores: list[IntermediateScores] | None = None

    class Config:
        json_schema_extra = {
            "example": {
                "query": "Find customers who added products to cart but later purchased them",
                "tables": [
                    "cart_item",
                    "tbl_ord_item",
                    "tbl_ord_hdr",
                    "customer",
                    "product",
                ],
                "total_tables_searched": 19,
                "retrieval_time_ms": 12.4,
            }
        }


# ── Health / info models ───────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    total_tables: int
    embedding_model: str
    cache_enabled: bool


class TableInfoResponse(BaseModel):
    """Summary of all loaded tables."""
    total: int
    tables: list[dict[str, Any]]
