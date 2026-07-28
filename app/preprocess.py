"""
Preprocessor — converts structured TableSchema objects into rich text documents
suitable for both BM25 tokenisation and sentence-embedding.

Each document follows a template that weights important fields (name, description,
columns, PK, FK, tags) and expands camelCase / snake_case identifiers into
readable words so the embedding model can leverage semantic context.
"""

from __future__ import annotations

from app.models import TableSchema
from app.utils import camel_to_tokens, get_logger

logger = get_logger(__name__)


class TablePreprocessor:
    """
    Converts a list of TableSchema objects into searchable text documents.

    The produced document for each table packs:
      - Table name (expanded)
      - Description (verbatim — already natural language)
      - Column names (expanded, repeated for weight)
      - Primary key names
      - Foreign key columns and their referenced tables/columns
      - Domain tags

    Design note: the table name and description are repeated at the top and bottom
    to give the embedding model a stronger anchor on the table's core purpose.
    """

    def build_documents(self, tables: list[TableSchema]) -> dict[str, str]:
        """
        Build full keyword-stuffed documents for BM25 indexing.

        Returns:
            Mapping of table_name → document string (full, with columns/FKs/tags)
        """
        documents: dict[str, str] = {}
        for table in tables:
            doc = self._build_single(table)
            documents[table.name] = doc
            logger.debug("Built BM25 document for table '%s' (%d chars)", table.name, len(doc))

        logger.info("Preprocessed %d BM25 table documents", len(documents))
        return documents

    def build_embedding_documents(self, tables: list[TableSchema]) -> dict[str, str]:
        """
        Build semantically-focused documents for dense embedding.

        Uses only the table name, description, and tags — NOT column names or FK
        references — so the embedding captures the table's PURPOSE rather than
        incidentally matching through generic FK tokens like 'customer' or 'product'
        that appear in almost every table document.

        Returns:
            Mapping of table_name → embedding document string
        """
        documents: dict[str, str] = {}
        for table in tables:
            doc = self._build_embedding_single(table)
            documents[table.name] = doc
            logger.debug("Built embedding document for table '%s' (%d chars)", table.name, len(doc))

        logger.info("Preprocessed %d embedding table documents", len(documents))
        return documents

    # ── Internal builder ───────────────────────────────────────────────────────

    def _build_single(self, table: TableSchema) -> str:
        parts: list[str] = []

        # 1. Table name — raw and human-expanded
        name_expanded = camel_to_tokens(table.name)
        parts.append(f"Table: {table.name} | {name_expanded}")

        # 2. Description — most informative signal for embedding
        if table.description:
            parts.append(f"Description: {table.description}")

        # 3. Columns — expand camelCase/snake_case identifiers
        if table.columns:
            col_tokens = " | ".join(
                f"{col} ({camel_to_tokens(col)})" for col in table.columns
            )
            parts.append(f"Columns: {col_tokens}")

        # 4. Primary keys
        if table.primary_keys:
            pk_str = " | ".join(table.primary_keys)
            parts.append(f"Primary Keys: {pk_str}")

        # 5. Foreign keys — also encode referenced table to signal relationships
        if table.foreign_keys:
            fk_parts = []
            for fk in table.foreign_keys:
                fk_expanded = camel_to_tokens(fk.column)
                ref_expanded = camel_to_tokens(fk.ref_table)
                fk_parts.append(
                    f"{fk.column} ({fk_expanded}) references "
                    f"{fk.ref_table} ({ref_expanded}).{fk.ref_column}"
                )
            parts.append("Foreign Keys: " + " | ".join(fk_parts))

        # 6. Domain tags — short keywords, good for BM25 exact matches
        if table.tags:
            parts.append(f"Tags: {' '.join(table.tags)}")

        # 7. Repeat name + description at end (semantic anchor)
        parts.append(f"Summary: {name_expanded} — {table.description}")

        return "\n".join(parts)

    # ── Convenience single-table variants ─────────────────────────────────────

    def build_document(self, table: TableSchema) -> str:
        """Build full BM25 document for a single table."""
        return self._build_single(table)

    def build_embedding_document(self, table: TableSchema) -> str:
        """Build embedding-focused document for a single table."""
        return self._build_embedding_single(table)

    # ── Embedding-specific document builder ────────────────────────────────────

    def _build_embedding_single(self, table: TableSchema) -> str:
        """
        Build a semantically dense document for sentence-transformer encoding.

        Includes only table name, description, and tags.  Column names, FK
        references, and PKs are intentionally excluded because they pollute the
        embedding with generic tokens ('customer', 'product', 'id') that are
        present in nearly every table and cause false-positive cosine similarity
        for unrelated queries.
        """
        name_expanded = camel_to_tokens(table.name)
        parts: list[str] = []

        # Table name (identity anchor)
        parts.append(f"{table.name} ({name_expanded})")

        # Description — primary semantic signal
        if table.description:
            parts.append(table.description)

        # Tags — exact retrieval keywords unique to this table's domain
        if table.tags:
            parts.append(" ".join(table.tags))

        return ". ".join(parts)
