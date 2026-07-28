"""
Unit tests for the BM25Engine.
"""

from __future__ import annotations

import pytest

from app.bm25_engine import BM25Engine


class TestBM25Engine:
    def test_index_built(self, bm25_engine: BM25Engine):
        assert bm25_engine._bm25 is not None

    def test_table_names_populated(self, bm25_engine: BM25Engine):
        assert len(bm25_engine.table_names) > 0

    def test_score_returns_all_tables(self, bm25_engine: BM25Engine):
        scores = bm25_engine.score("customer orders")
        assert set(scores.keys()) == set(bm25_engine.table_names)

    def test_score_returns_floats(self, bm25_engine: BM25Engine):
        scores = bm25_engine.score("product price")
        assert all(isinstance(v, float) for v in scores.values())

    def test_relevant_table_scores_higher(self, bm25_engine: BM25Engine):
        scores = bm25_engine.score("shopping cart items added by customer")
        assert scores["cart_item"] > scores.get("return_req", 0)

    def test_order_query_ranks_order_table(self, bm25_engine: BM25Engine):
        scores = bm25_engine.score("order purchase transaction checkout")
        top_tables = sorted(scores, key=scores.__getitem__, reverse=True)[:3]
        assert "tbl_ord_hdr" in top_tables or "tbl_ord_item" in top_tables

    def test_normalised_scores_in_range(self, bm25_engine: BM25Engine):
        scores = bm25_engine.score_normalised("product catalog")
        for v in scores.values():
            assert 0.0 <= v <= 1.0, f"Normalised score out of range: {v}"

    def test_empty_query_does_not_crash(self, bm25_engine: BM25Engine):
        # After tokenisation an empty query yields all zeros
        scores = bm25_engine.score("   ")
        assert all(v == 0.0 for v in scores.values())

    def test_unbuilt_engine_raises(self):
        engine = BM25Engine()
        with pytest.raises(RuntimeError, match="build_index"):
            engine.score("test query")

    def test_empty_documents_raises(self):
        engine = BM25Engine()
        with pytest.raises(ValueError):
            engine.build_index({})
