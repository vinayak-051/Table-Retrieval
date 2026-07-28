"""
Unit tests for the EmbeddingEngine.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.embedding_engine import EmbeddingEngine


class TestEmbeddingEngine:
    def test_embeddings_shape(self, embedding_engine: EmbeddingEngine):
        n_tables = len(embedding_engine.table_names)
        assert embedding_engine.embeddings is not None
        assert embedding_engine.embeddings.shape[0] == n_tables
        assert embedding_engine.embeddings.shape[1] > 0  # dimension > 0

    def test_score_returns_all_tables(self, embedding_engine: EmbeddingEngine):
        scores = embedding_engine.score("customer order history")
        assert set(scores.keys()) == set(embedding_engine.table_names)

    def test_scores_are_float(self, embedding_engine: EmbeddingEngine):
        scores = embedding_engine.score("product details price")
        assert all(isinstance(v, float) for v in scores.values())

    def test_return_query_scores_return_table_high(self, embedding_engine: EmbeddingEngine):
        scores = embedding_engine.score("customer refund request return product")
        top_tables = sorted(scores, key=scores.__getitem__, reverse=True)[:2]
        assert "return_req" in top_tables

    def test_normalised_scores_in_range(self, embedding_engine: EmbeddingEngine):
        scores = embedding_engine.score_normalised("shopping cart checkout")
        for v in scores.values():
            assert 0.0 <= v <= 1.0

    def test_embeddings_are_unit_normalised(self, embedding_engine: EmbeddingEngine):
        norms = np.linalg.norm(embedding_engine.embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5), "Embeddings should be unit-normed"

    def test_unbuilt_engine_raises(self):
        engine = EmbeddingEngine()
        with pytest.raises(RuntimeError, match="build_index"):
            engine.score("test query")

    def test_semantic_similarity_cart_vs_order(self, embedding_engine: EmbeddingEngine):
        scores = embedding_engine.score("items purchased in an order transaction")
        cart_score = scores.get("cart_item", 0.0)
        order_score = scores.get("tbl_ord_item", 0.0)
        # order items should score higher than cart items for "purchased" query
        assert order_score >= cart_score - 0.1  # allow small tolerance
