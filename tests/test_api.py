"""
Integration tests for the FastAPI endpoints.
Uses TestClient so the full pipeline is exercised end-to-end.
"""

from __future__ import annotations

import pytest


class TestHealthEndpoint:
    def test_health_returns_200(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200

    def test_health_status_ok(self, api_client):
        data = api_client.get("/health").json()
        assert data["status"] == "ok"

    def test_health_contains_total_tables(self, api_client):
        data = api_client.get("/health").json()
        assert data["total_tables"] > 0

    def test_health_contains_model_name(self, api_client):
        data = api_client.get("/health").json()
        assert "all-MiniLM" in data["embedding_model"]


class TestRetrieveEndpoint:
    def test_retrieve_returns_200(self, api_client):
        resp = api_client.post("/retrieve", json={"query": "find customer orders"})
        assert resp.status_code == 200

    def test_retrieve_response_has_tables(self, api_client):
        resp = api_client.post("/retrieve", json={"query": "product catalog"})
        data = resp.json()
        assert "tables" in data
        assert len(data["tables"]) > 0

    def test_retrieve_response_has_query_echoed(self, api_client):
        query = "customer refund requests"
        data = api_client.post("/retrieve", json={"query": query}).json()
        assert data["query"] == query

    def test_retrieve_top_k_respected(self, api_client):
        data = api_client.post("/retrieve", json={"query": "order", "top_k": 3}).json()
        assert len(data["tables"]) <= 3

    def test_retrieve_scores_descending(self, api_client):
        data = api_client.post("/retrieve", json={"query": "customer cart items"}).json()
        scores = [t["score"] for t in data["tables"]]
        assert scores == sorted(scores, reverse=True)

    def test_retrieve_scores_in_range(self, api_client):
        data = api_client.post("/retrieve", json={"query": "order payment"}).json()
        for t in data["tables"]:
            assert 0.0 <= t["score"] <= 1.0

    def test_retrieve_include_scores_true(self, api_client):
        data = api_client.post(
            "/retrieve", json={"query": "return refund", "include_scores": True}
        ).json()
        assert data.get("debug_scores") is not None
        assert len(data["debug_scores"]) > 0

    def test_retrieve_include_scores_false_default(self, api_client):
        data = api_client.post("/retrieve", json={"query": "return refund"}).json()
        assert data.get("debug_scores") is None

    def test_retrieve_cart_query_returns_cart_item(self, api_client):
        data = api_client.post(
            "/retrieve",
            json={"query": "products added to shopping cart before purchase"},
        ).json()
        top_names = [t["name"] for t in data["tables"][:5]]
        assert "cart_item" in top_names

    def test_retrieve_return_query_returns_return_req(self, api_client):
        data = api_client.post(
            "/retrieve",
            json={"query": "customer refund return request after delivery"},
        ).json()
        top_names = [t["name"] for t in data["tables"][:5]]
        assert "return_req" in top_names

    def test_retrieve_empty_query_returns_422(self, api_client):
        resp = api_client.post("/retrieve", json={"query": "  "})
        assert resp.status_code == 422

    def test_retrieve_top_k_too_large_returns_422(self, api_client):
        resp = api_client.post("/retrieve", json={"query": "test", "top_k": 999})
        assert resp.status_code == 422

    def test_retrieve_custom_weights(self, api_client):
        data = api_client.post(
            "/retrieve",
            json={
                "query": "customer orders",
                "bm25_weight": 0.6,
                "embedding_weight": 0.4,
            },
        ).json()
        assert len(data["tables"]) > 0

    def test_retrieve_contains_timing(self, api_client):
        data = api_client.post("/retrieve", json={"query": "order items"}).json()
        assert "retrieval_time_ms" in data
        assert data["retrieval_time_ms"] >= 0


class TestTablesEndpoint:
    def test_list_tables_returns_200(self, api_client):
        resp = api_client.get("/tables")
        assert resp.status_code == 200

    def test_list_tables_total(self, api_client):
        data = api_client.get("/tables").json()
        assert data["total"] > 0

    def test_get_specific_table(self, api_client):
        resp = api_client.get("/tables/customer")
        assert resp.status_code == 200
        assert resp.json()["name"] == "customer"

    def test_get_nonexistent_table_returns_404(self, api_client):
        resp = api_client.get("/tables/nonexistent_xyz")
        assert resp.status_code == 404


class TestCacheEndpoint:
    def test_cache_stats_returns_dict(self, api_client):
        data = api_client.get("/cache/stats").json()
        assert "hits" in data
        assert "misses" in data
        assert "size" in data

    def test_cache_clear_returns_ok(self, api_client):
        data = api_client.delete("/cache").json()
        assert data["status"] == "cache cleared"
