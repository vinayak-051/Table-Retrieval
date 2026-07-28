"""
Shared pytest fixtures for the Table Retrieval test suite.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.bm25_engine import BM25Engine
from app.config import settings
from app.embedding_engine import EmbeddingEngine
from app.graph_engine import GraphEngine
from app.hybrid_ranker import HybridRanker
from app.loader import SchemaLoader
from app.models import ForeignKey, Relationship, TableSchema
from app.preprocess import TablePreprocessor


# ── Minimal schema fixtures ────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def sample_tables() -> list[TableSchema]:
    """A small representative set of tables for fast unit tests."""
    return [
        TableSchema(
            name="customer",
            description="Stores registered customer profiles and contact information",
            columns=["customer_id", "email", "first_name", "last_name", "is_active"],
            primary_keys=["customer_id"],
            foreign_keys=[],
            tags=["user", "buyer", "account"],
        ),
        TableSchema(
            name="product",
            description="Stores product catalog with pricing and category assignments",
            columns=["product_id", "name", "price", "seller_id", "category_id"],
            primary_keys=["product_id"],
            foreign_keys=[
                ForeignKey(column="seller_id", ref_table="seller", ref_column="seller_id"),
                ForeignKey(column="category_id", ref_table="category", ref_column="category_id"),
            ],
            tags=["item", "catalog", "sku"],
        ),
        TableSchema(
            name="cart_item",
            description="Stores individual products added to a customer shopping cart before checkout",
            columns=["cart_item_id", "cart_id", "product_id", "quantity", "unit_price"],
            primary_keys=["cart_item_id"],
            foreign_keys=[
                ForeignKey(column="cart_id", ref_table="cart", ref_column="cart_id"),
                ForeignKey(column="product_id", ref_table="product", ref_column="product_id"),
            ],
            tags=["basket", "add to cart", "pre-purchase"],
        ),
        TableSchema(
            name="tbl_ord_hdr",
            description="Stores order header master records including customer, status, total amounts and delivery date",
            columns=["order_id", "customer_id", "order_status", "total_amount", "order_date"],
            primary_keys=["order_id"],
            foreign_keys=[
                ForeignKey(column="customer_id", ref_table="customer", ref_column="customer_id"),
            ],
            tags=["purchase", "transaction", "checkout", "invoice"],
        ),
        TableSchema(
            name="tbl_ord_item",
            description="Stores individual line items within an order with quantity and pricing details",
            columns=["order_item_id", "order_id", "product_id", "quantity", "line_total"],
            primary_keys=["order_item_id"],
            foreign_keys=[
                ForeignKey(column="order_id", ref_table="tbl_ord_hdr", ref_column="order_id"),
                ForeignKey(column="product_id", ref_table="product", ref_column="product_id"),
            ],
            tags=["line item", "order detail", "purchased item"],
        ),
        TableSchema(
            name="return_req",
            description="Stores customer return and refund requests for delivered orders including return reason and refund status",
            columns=["return_id", "order_id", "customer_id", "return_reason", "refund_amount"],
            primary_keys=["return_id"],
            foreign_keys=[
                ForeignKey(column="order_id", ref_table="tbl_ord_hdr", ref_column="order_id"),
                ForeignKey(column="customer_id", ref_table="customer", ref_column="customer_id"),
            ],
            tags=["refund", "exchange", "reversal", "RMA"],
        ),
    ]


@pytest.fixture(scope="session")
def sample_relationships() -> list[Relationship]:
    return [
        Relationship(from_table="cart_item", from_column="product_id", to_table="product", to_column="product_id"),
        Relationship(from_table="tbl_ord_item", from_column="order_id", to_table="tbl_ord_hdr", to_column="order_id"),
        Relationship(from_table="tbl_ord_item", from_column="product_id", to_table="product", to_column="product_id"),
        Relationship(from_table="tbl_ord_hdr", from_column="customer_id", to_table="customer", to_column="customer_id"),
        Relationship(from_table="return_req", from_column="order_id", to_table="tbl_ord_hdr", to_column="order_id"),
        Relationship(from_table="return_req", from_column="customer_id", to_table="customer", to_column="customer_id"),
    ]


@pytest.fixture(scope="session")
def preprocessed_documents(sample_tables: list[TableSchema]) -> dict[str, str]:
    preprocessor = TablePreprocessor()
    return preprocessor.build_documents(sample_tables)


@pytest.fixture(scope="session")
def bm25_engine(preprocessed_documents: dict[str, str]) -> BM25Engine:
    engine = BM25Engine()
    engine.build_index(preprocessed_documents)
    return engine


@pytest.fixture(scope="session")
def embedding_engine(preprocessed_documents: dict[str, str]) -> EmbeddingEngine:
    engine = EmbeddingEngine()
    engine.build_index(preprocessed_documents)
    return engine


@pytest.fixture(scope="session")
def graph_engine(sample_relationships: list[Relationship]) -> GraphEngine:
    engine = GraphEngine()
    engine.build_graph(sample_relationships)
    return engine


@pytest.fixture(scope="session")
def hybrid_ranker() -> HybridRanker:
    return HybridRanker()


@pytest.fixture(scope="session")
def api_client():
    """TestClient using the real app with pipeline initialised."""
    from app.main import app
    with TestClient(app) as client:
        yield client
