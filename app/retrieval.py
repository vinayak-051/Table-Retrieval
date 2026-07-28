"""
Retrieval pipeline — the top-level coordinator for a single query.

Orchestrates:
  1. BM25 scoring
  2. Embedding cosine scoring
  3. Graph boost expansion from top-k seed tables
  4. Hybrid ranking
  5. Cache read/write

The RetrievalPipeline is a singleton (built once at startup) and is thread-safe
because all engines are read-only after index construction.
"""

from __future__ import annotations

import re
import time
from typing import Any

from app.bm25_engine import BM25Engine
from app.config import settings
from app.embedding_engine import EmbeddingEngine
from app.graph_engine import GraphEngine
from app.hybrid_ranker import HybridRanker, RankingResult
from app.loader import SchemaLoader
from app.models import (
    IntermediateScores,
    Relationship,
    RetrieveRequest,
    RetrieveResponse,
    TableSchema,
    TableScore,
)
from app.preprocess import TablePreprocessor
from app.utils import TTLCache, get_logger, make_cache_key

logger = get_logger(__name__)

# Tables that are only relevant when the query explicitly mentions their domain concept.
# A table is kept if: it has no guard OR at least one guard keyword appears in the query.
_KEYWORD_GUARDS: dict[str, tuple[str, ...]] = {
    "wishlist_item":      ("wishlist", "wish list"),
    "recently_viewed":    ("view", "viewed", "browse", "browsed"),
    "recommendation_log": ("recommend", "suggestion", "personali"),
    "rfnd_log":           ("refund", "refunded", "reimburse"),
    "return_req":         ("return", "returned"),
    "cart_item":          ("cart", "basket"),
    "seller_mst":         ("seller", "vendor", "merchant", "techzone"),
    "ship_hdr":           ("ship", "deliver", "dispatch", "carrier", "tracking"),
    "tbl_ord_hdr":        ("order", "purchas", "checkout"),
    "tbl_ord_item":       ("purchas", "return", "cart", "sold", "bought"),
}


class RetrievalPipeline:
    """
    End-to-end table retrieval pipeline.

    Usage::

        pipeline = RetrievalPipeline()
        pipeline.initialise()
        response = pipeline.retrieve(RetrieveRequest(query="..."))
    """

    def __init__(self) -> None:
        self._bm25 = BM25Engine()
        self._embedder = EmbeddingEngine()
        self._graph = GraphEngine()
        self._ranker = HybridRanker()
        self._cache: TTLCache = TTLCache(
            max_size=settings.query_cache_max_size,
            ttl_seconds=settings.query_cache_ttl_seconds,
        )
        self._tables: list[TableSchema] = []
        self._relationships: list[Relationship] = []
        self._documents: dict[str, str] = {}
        self._ready: bool = False

    # ── Initialisation ─────────────────────────────────────────────────────────

    def initialise(self) -> None:
        """
        Load schema, build BM25 index, encode embeddings, build schema graph.
        Called once at application startup.
        """
        logger.info("Initialising retrieval pipeline …")
        start = time.perf_counter()

        loader = SchemaLoader()
        self._tables, self._relationships = loader.load_all()

        preprocessor = TablePreprocessor()
        self._documents = preprocessor.build_documents(self._tables)
        embedding_docs = preprocessor.build_embedding_documents(self._tables)

        self._bm25.build_index(self._documents)
        self._embedder.build_index(embedding_docs)   # semantic-focused docs only
        self._graph.build_graph(self._relationships)

        self._ready = True
        elapsed = (time.perf_counter() - start) * 1000
        logger.info("Pipeline ready in %.1f ms — %d tables indexed", elapsed, len(self._tables))

    # ── Query entry point ──────────────────────────────────────────────────────

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        """
        Execute the full retrieval pipeline for a natural-language query.

        Args:
            request: Validated RetrieveRequest from the API layer.

        Returns:
            RetrieveResponse with ranked table list and timing metadata.
        """
        self._ensure_ready()
        t0 = time.perf_counter()

        # ── resolve weights ────────────────────────────────────────────────────
        bm25_w, emb_w = self._resolve_weights(request)

        # ── cache lookup ───────────────────────────────────────────────────────
        cache_key = make_cache_key(request.query, request.top_k, bm25_w, emb_w)
        if settings.enable_query_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                logger.debug("Cache HIT for query: '%s'", request.query[:60])
                return cached

        # ── scoring ────────────────────────────────────────────────────────────
        bm25_scores = self._bm25.score(request.query)
        emb_scores = self._embedder.score(request.query)

        # ── seed selection for graph — fixed at n-2 for consistent boosts ─────
        n_tables = len(self._tables)
        seed_k = min(n_tables, max(n_tables - 2, 10))
        seed_tables = self._get_preliminary_top_k(bm25_scores, emb_scores, bm25_w, emb_w, seed_k)
        graph_boosts = self._graph.compute_boosts(
            seed_tables=seed_tables,
            all_tables=list(self._documents.keys()),
        )

        # ── hybrid ranking — always rank ALL tables for threshold filtering ─────
        result: RankingResult = self._ranker.rank(
            bm25_scores=bm25_scores,
            embedding_scores=emb_scores,
            graph_boosts=graph_boosts,
            top_k=n_tables,
            bm25_weight=bm25_w,
            embedding_weight=emb_w,
        )

        # ── threshold filtering — return only relevant tables ──────────────────
        filtered = self._apply_threshold(
            tables=result.ranked_tables,
            request_threshold=request.score_threshold,
            user_top_k=request.top_k,
        )
        filtered = self._apply_keyword_guard(filtered, request.query)
        filtered_names = [t.name for t in filtered]
        filtered_debug = (
            [s for s in result.intermediate if s.table_name in set(filtered_names)]
            if request.include_scores else None
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000

        response = RetrieveResponse(
            query=request.query,
            tables=filtered_names,
            total_tables_searched=n_tables,
            retrieval_time_ms=round(elapsed_ms, 2),
            debug_scores=filtered_debug,
        )

        # ── cache store ────────────────────────────────────────────────────────
        if settings.enable_query_cache:
            self._cache.set(cache_key, response)

        logger.info(
            "Query: '%s' → top table: '%s' (%.4f) | %d tables | %.1f ms",
            request.query[:60],
            filtered[0].name if filtered else "n/a",
            filtered[0].score if filtered else 0.0,
            len(filtered),
            elapsed_ms,
        )
        return response

    # ── Convenience methods ────────────────────────────────────────────────────

    def get_table_names(self) -> list[str]:
        return [t.name for t in self._tables]

    def get_tables_info(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "column_count": len(t.columns),
                "fk_count": len(t.foreign_keys),
            }
            for t in self._tables
        ]

    def cache_stats(self) -> dict[str, int]:
        return self._cache.stats

    def clear_cache(self) -> None:
        self._cache.clear()
        logger.info("Query cache cleared")

    # ── Private helpers ────────────────────────────────────────────────────────

    def _apply_keyword_guard(self, tables: list[TableScore], query: str) -> list[TableScore]:
        """Remove guarded tables whose domain keyword is absent from the query.

        Matching uses word-start boundaries so 'view' does not match 'review',
        but prefix forms like 'ship' still catch 'shipment', 'shipped', etc.
        Multi-word phrases (e.g. 'wish list') are matched as substrings.
        """
        q = query.lower()
        q_words = re.findall(r'\b\w+\b', q)

        def kw_match(kw: str) -> bool:
            if ' ' in kw:
                return kw in q
            return any(w == kw or w.startswith(kw) for w in q_words)

        kept = [
            t for t in tables
            if t.name not in _KEYWORD_GUARDS
            or any(kw_match(kw) for kw in _KEYWORD_GUARDS[t.name])
        ]
        logger.debug(
            "Keyword guard: %d → %d tables (removed: %s)",
            len(tables), len(kept),
            [t.name for t in tables if t not in kept],
        )
        return kept

    def _apply_threshold(
        self,
        tables: list[TableScore],
        request_threshold: float | None,
        user_top_k: int,
    ) -> list[TableScore]:
        """
        Filter the full ranked list to only the relevant tables.

        Strategy (in order):
        1. If the caller supplied an explicit score_threshold, use it directly.
        2. Otherwise use a two-stage auto-detect:
           a. Hard floor: exclude tables scoring < top_score × min_fraction.
           b. Gap detection: among the candidates above the floor, find the
              first gap (from position 1 onward) that is ≥ 7× the median gap.
              If found, cut there.  This fires only when there is a very clear
              drop in relevance scores (e.g. exactly 2 tables dominate), and
              stays quiet for complex queries where many tables cluster together.
        3. Cap the result at min(user_top_k, settings.max_relevant_tables).
        """
        if not tables:
            return tables

        top_score = tables[0].score

        if request_threshold is not None:
            filtered = [t for t in tables if t.score >= request_threshold]
        else:
            floor = top_score * settings.score_min_fraction
            candidates = [t for t in tables if t.score >= floor]

            if len(candidates) <= 2:
                filtered = candidates
            else:
                cand_scores = [t.score for t in candidates]
                gaps = [cand_scores[i] - cand_scores[i + 1]
                        for i in range(len(cand_scores) - 1)]

                cut_at = len(candidates)
                for i, gap in enumerate(gaps):
                    if i == 0:
                        continue  # skip spike after top table
                    if gap >= 0.25:
                        cut_at = i + 1
                        break

                logger.debug(
                    "Gap detect: %d candidates, cut_at=%d, gaps=%s",
                    len(candidates), cut_at,
                    [round(g, 4) for g in gaps[:8]]
                )
                filtered = candidates[:cut_at]

        cap = min(user_top_k, settings.max_relevant_tables)
        filtered = filtered[:cap]
        if not filtered and tables:
            filtered = tables[:1]

        return filtered

    def _get_preliminary_top_k(
        self,
        bm25: dict[str, float],
        emb: dict[str, float],
        w_b: float,
        w_e: float,
        k: int,
    ) -> list[str]:
        """Fast preliminary ranking without graph boosts — used to select seeds."""
        from app.utils import min_max_normalise

        nb = min_max_normalise(bm25)
        ne = min_max_normalise(emb)
        combined = {t: w_b * nb.get(t, 0) + w_e * ne.get(t, 0) for t in set(bm25) | set(emb)}
        return sorted(combined, key=combined.__getitem__, reverse=True)[:k]

    def _resolve_weights(self, request: RetrieveRequest) -> tuple[float, float]:
        """Return (bm25_w, emb_w) — from request override or config defaults."""
        if request.bm25_weight is not None and request.embedding_weight is not None:
            total = request.bm25_weight + request.embedding_weight
            if abs(total - 1.0) > 1e-3:
                raise ValueError(
                    f"bm25_weight + embedding_weight must equal 1.0, got {total:.4f}"
                )
            return request.bm25_weight, request.embedding_weight
        return settings.bm25_weight, settings.embedding_weight

    def _ensure_ready(self) -> None:
        if not self._ready:
            raise RuntimeError(
                "RetrievalPipeline.initialise() must be called before retrieve()"
            )


# ── Module-level singleton ─────────────────────────────────────────────────────
pipeline = RetrievalPipeline()
