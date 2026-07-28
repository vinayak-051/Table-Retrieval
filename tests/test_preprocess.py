"""
Unit tests for the TablePreprocessor.
"""

from __future__ import annotations

import pytest

from app.models import ForeignKey, TableSchema
from app.preprocess import TablePreprocessor


@pytest.fixture
def preprocessor() -> TablePreprocessor:
    return TablePreprocessor()


@pytest.fixture
def simple_table() -> TableSchema:
    return TableSchema(
        name="product",
        description="Stores product catalog with pricing",
        columns=["product_id", "name", "price", "seller_id"],
        primary_keys=["product_id"],
        foreign_keys=[
            ForeignKey(column="seller_id", ref_table="seller", ref_column="seller_id")
        ],
        tags=["item", "catalog"],
    )


class TestTablePreprocessor:
    def test_build_documents_returns_dict(self, preprocessor, sample_tables):
        docs = preprocessor.build_documents(sample_tables)
        assert isinstance(docs, dict)

    def test_all_tables_present(self, preprocessor, sample_tables):
        docs = preprocessor.build_documents(sample_tables)
        assert set(docs.keys()) == {t.name for t in sample_tables}

    def test_document_contains_table_name(self, preprocessor, simple_table):
        doc = preprocessor.build_document(simple_table)
        assert "product" in doc.lower()

    def test_document_contains_description(self, preprocessor, simple_table):
        doc = preprocessor.build_document(simple_table)
        assert "catalog" in doc.lower()

    def test_document_contains_columns(self, preprocessor, simple_table):
        doc = preprocessor.build_document(simple_table)
        assert "price" in doc.lower()
        assert "seller_id" in doc.lower()

    def test_document_contains_primary_key(self, preprocessor, simple_table):
        doc = preprocessor.build_document(simple_table)
        assert "Primary Keys" in doc

    def test_document_contains_foreign_key(self, preprocessor, simple_table):
        doc = preprocessor.build_document(simple_table)
        assert "seller" in doc.lower()

    def test_document_contains_tags(self, preprocessor, simple_table):
        doc = preprocessor.build_document(simple_table)
        assert "catalog" in doc.lower()

    def test_camel_case_expansion(self, preprocessor):
        table = TableSchema(
            name="orderItemDetail",
            description="Order item details",
            columns=["orderItemId", "orderId"],
            primary_keys=["orderItemId"],
            foreign_keys=[],
        )
        doc = preprocessor.build_document(table)
        # camelCase should be expanded to space-separated words
        assert "order" in doc.lower()
        assert "item" in doc.lower()

    def test_empty_table_does_not_crash(self, preprocessor):
        table = TableSchema(
            name="empty_table",
            description="",
            columns=[],
            primary_keys=[],
            foreign_keys=[],
        )
        doc = preprocessor.build_document(table)
        assert "empty_table" in doc.lower()
