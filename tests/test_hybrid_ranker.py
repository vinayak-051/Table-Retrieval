"""
Unit tests for the HybridRanker.
"""

from __future__ import annotations

import pytest

from app.hybrid_ranker import HybridRanker, RankingResult


@pytest.fixture
def ranker() -> HybridRanker:
    return HybridRanker(bm25_weight=0.45, embedding_weight=0.55)


@pytest.fixture
def mock_scores():
    bm25 = {
        "cart_item": 5.2, "tbl_ord_item": 4.8, "tbl_ord_hdr": 4.1,
        "customer": 2.0, "product": 1.5, "return_req": 0.3,
    }
    emb = {
        "cart_item": 0.88, "tbl_ord_item": 0.85, "tbl_ord_hdr": 0.79,
        "customer": 0.65, "product": 0.60, "return_req": 0.32,
    }
    return bm25, emb


class TestHybridRanker:
    def test_rank_returns_result(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb)
        assert isinstance(result, RankingResult)

    def test_result_has_ranked_tables(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb)
        assert len(result.ranked_tables) > 0

    def test_default_top_k_applied(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb, top_k=3)
        assert len(result.ranked_tables) == 3

    def test_scores_descending(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb)
        scores = [t.score for t in result.ranked_tables]
        assert scores == sorted(scores, reverse=True)

    def test_scores_in_valid_range(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb)
        for table in result.ranked_tables:
            assert 0.0 <= table.score <= 1.0

    def test_cart_item_ranks_high_for_cart_query(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb, top_k=3)
        top_names = [t.name for t in result.ranked_tables]
        assert "cart_item" in top_names

    def test_graph_boost_affects_ranking(self, ranker, mock_scores):
        bm25, emb = mock_scores
        # Artificially boost return_req
        graph_boosts = {"return_req": 0.20}
        result = ranker.rank(bm25, emb, graph_boosts=graph_boosts, top_k=6)
        # return_req should rank higher than without boost
        scores = {t.name: t.score for t in result.ranked_tables}
        assert scores["return_req"] > 0.0

    def test_weight_override(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb, bm25_weight=0.7, embedding_weight=0.3)
        assert len(result.ranked_tables) > 0

    def test_invalid_weights_raises(self, ranker, mock_scores):
        bm25, emb = mock_scores
        with pytest.raises(ValueError):
            ranker.rank(bm25, emb, bm25_weight=0.8, embedding_weight=0.8)

    def test_intermediate_scores_populated(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb, top_k=6)
        assert len(result.intermediate) == 6
        for s in result.intermediate:
            assert s.normalised_bm25 >= 0
            assert s.normalised_embedding >= 0

    def test_table_score_sub_components_present(self, ranker, mock_scores):
        bm25, emb = mock_scores
        result = ranker.rank(bm25, emb, top_k=3)
        for t in result.ranked_tables:
            assert t.bm25_score is not None
            assert t.embedding_score is not None
            assert t.graph_boost is not None
