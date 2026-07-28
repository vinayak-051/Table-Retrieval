"""
Unit tests for utility functions.
"""

from __future__ import annotations

import time

import pytest

from app.utils import (
    TTLCache,
    camel_to_tokens,
    clean_text,
    make_cache_key,
    min_max_normalise,
    softmax_normalise,
    tokenise,
)


class TestCamelToTokens:
    def test_snake_case(self):
        assert camel_to_tokens("order_item_id") == "order item id"

    def test_camel_case(self):
        result = camel_to_tokens("orderItemId")
        assert "order" in result
        assert "item" in result

    def test_all_lowercase_passthrough(self):
        assert "product" in camel_to_tokens("product")


class TestCleanText:
    def test_removes_punctuation(self):
        result = clean_text("Hello, World!")
        assert "," not in result
        assert "!" not in result

    def test_lowercase(self):
        result = clean_text("CUSTOMER ORDER")
        assert result == result.lower()

    def test_collapses_spaces(self):
        result = clean_text("too   many   spaces")
        assert "  " not in result


class TestTokenise:
    def test_returns_list(self):
        tokens = tokenise("customer order")
        assert isinstance(tokens, list)

    def test_filters_short_tokens(self):
        tokens = tokenise("a b customer")
        assert "a" not in tokens
        assert "b" not in tokens
        assert "customer" in tokens

    def test_camel_case_expanded(self):
        tokens = tokenise("orderItemId")
        assert "order" in tokens


class TestMinMaxNormalise:
    def test_max_maps_to_one(self):
        scores = {"a": 0.0, "b": 5.0, "c": 10.0}
        norm = min_max_normalise(scores)
        assert norm["c"] == pytest.approx(1.0)

    def test_min_maps_to_zero(self):
        scores = {"a": 0.0, "b": 5.0, "c": 10.0}
        norm = min_max_normalise(scores)
        assert norm["a"] == pytest.approx(0.0)

    def test_all_same_returns_half(self):
        scores = {"a": 3.0, "b": 3.0, "c": 3.0}
        norm = min_max_normalise(scores)
        assert all(v == pytest.approx(0.5) for v in norm.values())

    def test_empty_dict_returns_empty(self):
        assert min_max_normalise({}) == {}


class TestSoftmaxNormalise:
    def test_sums_to_one(self):
        scores = {"a": 1.0, "b": 2.0, "c": 3.0}
        norm = softmax_normalise(scores)
        assert sum(norm.values()) == pytest.approx(1.0, abs=1e-6)

    def test_highest_score_maps_to_highest_prob(self):
        scores = {"a": 0.5, "b": 2.0}
        norm = softmax_normalise(scores)
        assert norm["b"] > norm["a"]


class TestTTLCache:
    def test_set_and_get(self):
        cache = TTLCache(max_size=10, ttl_seconds=60)
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

    def test_miss_returns_none(self):
        cache = TTLCache(max_size=10, ttl_seconds=60)
        assert cache.get("missing") is None

    def test_ttl_expiry(self):
        cache = TTLCache(max_size=10, ttl_seconds=1)
        cache.set("key", "val")
        time.sleep(1.1)
        assert cache.get("key") is None

    def test_max_size_eviction(self):
        cache = TTLCache(max_size=3, ttl_seconds=60)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        cache.set("d", 4)   # should evict "a" (oldest)
        assert cache.get("a") is None
        assert cache.get("d") == 4

    def test_stats_tracks_hits_and_misses(self):
        cache = TTLCache(max_size=10, ttl_seconds=60)
        cache.set("k", "v")
        cache.get("k")   # hit
        cache.get("x")   # miss
        stats = cache.stats
        assert stats["hits"] >= 1
        assert stats["misses"] >= 1

    def test_clear(self):
        cache = TTLCache(max_size=10, ttl_seconds=60)
        cache.set("k", "v")
        cache.clear()
        assert cache.get("k") is None


class TestMakeCacheKey:
    def test_same_inputs_same_key(self):
        k1 = make_cache_key("query", 5, 0.45, 0.55)
        k2 = make_cache_key("query", 5, 0.45, 0.55)
        assert k1 == k2

    def test_different_query_different_key(self):
        k1 = make_cache_key("query A", 5, 0.45, 0.55)
        k2 = make_cache_key("query B", 5, 0.45, 0.55)
        assert k1 != k2

    def test_key_is_string(self):
        k = make_cache_key("q", 5, 0.45, 0.55)
        assert isinstance(k, str)
        assert len(k) == 64  # SHA-256 hex
