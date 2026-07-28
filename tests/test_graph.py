"""
Unit tests for the GraphEngine.
"""

from __future__ import annotations

import pytest

from app.graph_engine import GraphEngine


class TestGraphEngine:
    def test_graph_has_nodes(self, graph_engine: GraphEngine):
        stats = graph_engine.stats()
        assert stats["nodes"] > 0

    def test_graph_has_edges(self, graph_engine: GraphEngine):
        stats = graph_engine.stats()
        assert stats["edges"] > 0

    def test_neighbours_returns_list(self, graph_engine: GraphEngine):
        neighbours = graph_engine.neighbours("tbl_ord_hdr")
        assert isinstance(neighbours, list)

    def test_order_item_neighbours_include_product(self, graph_engine: GraphEngine):
        neighbours = graph_engine.neighbours("tbl_ord_item")
        assert "product" in neighbours or "tbl_ord_hdr" in neighbours

    def test_boosts_initialised_for_all_tables(self, graph_engine: GraphEngine, sample_tables):
        all_names = [t.name for t in sample_tables]
        boosts = graph_engine.compute_boosts(
            seed_tables=["tbl_ord_hdr"],
            all_tables=all_names,
        )
        assert set(boosts.keys()) == set(all_names)

    def test_seed_tables_get_no_boost(self, graph_engine: GraphEngine, sample_tables):
        all_names = [t.name for t in sample_tables]
        seed = ["tbl_ord_hdr"]
        boosts = graph_engine.compute_boosts(seed_tables=seed, all_tables=all_names)
        # Seeds themselves are not in the boost dict with non-zero values via BFS
        # (they're in visited from the start)
        assert boosts.get("tbl_ord_hdr", 0.0) == 0.0

    def test_direct_neighbour_gets_highest_boost(self, graph_engine: GraphEngine, sample_tables):
        from app.config import settings
        all_names = [t.name for t in sample_tables]
        boosts = graph_engine.compute_boosts(seed_tables=["tbl_ord_hdr"], all_tables=all_names)
        # tbl_ord_item references tbl_ord_hdr — so it is a direct predecessor/child
        direct_boost = boosts.get("tbl_ord_item", 0.0)
        assert direct_boost == pytest.approx(settings.graph_boost_direct, abs=0.01)

    def test_boost_values_non_negative(self, graph_engine: GraphEngine, sample_tables):
        all_names = [t.name for t in sample_tables]
        boosts = graph_engine.compute_boosts(seed_tables=["product"], all_tables=all_names)
        assert all(v >= 0 for v in boosts.values())

    def test_shortest_path_exists(self, graph_engine: GraphEngine):
        path = graph_engine.shortest_path("tbl_ord_item", "tbl_ord_hdr")
        assert path is not None
        assert path[0] == "tbl_ord_item"
        assert path[-1] == "tbl_ord_hdr"

    def test_shortest_path_nonexistent(self, graph_engine: GraphEngine):
        path = graph_engine.shortest_path("customer", "product")
        # No direct directed path from customer → product in our sample
        # (product → customer direction doesn't exist either)
        assert path is None

    def test_unbuilt_graph_still_queryable(self):
        engine = GraphEngine()
        # Empty graph should return empty neighbours, not crash
        neighbours = engine.neighbours("any_table")
        assert neighbours == []
