"""
Schema loader — reads tables.json and relationships.json from disk,
validates them with Pydantic, and returns typed objects.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import settings
from app.models import ForeignKey, Relationship, TableSchema
from app.utils import get_logger

logger = get_logger(__name__)


class SchemaLoader:
    """
    Loads and validates the e-commerce schema from JSON files.

    Usage::

        loader = SchemaLoader()
        tables = loader.load_tables()
        relationships = loader.load_relationships()
    """

    def __init__(
        self,
        tables_path: Path | None = None,
        relationships_path: Path | None = None,
    ) -> None:
        self._tables_path = tables_path or settings.tables_path
        self._relationships_path = relationships_path or settings.relationships_path

    # ── Public methods ─────────────────────────────────────────────────────────

    def load_tables(self) -> list[TableSchema]:
        """Parse and validate all table definitions."""
        raw: list[dict[str, Any]] = self._read_json(self._tables_path)
        tables: list[TableSchema] = []

        for entry in raw:
            try:
                fks = [
                    ForeignKey(**fk)
                    for fk in entry.get("foreign_keys", [])
                ]
                table = TableSchema(
                    name=entry["name"],
                    description=entry.get("description", ""),
                    columns=entry.get("columns", []),
                    primary_keys=entry.get("primary_keys", []),
                    foreign_keys=fks,
                    tags=entry.get("tags", []),
                )
                tables.append(table)
            except Exception as exc:
                logger.warning("Skipping malformed table entry '%s': %s", entry.get("name", "?"), exc)

        logger.info("Loaded %d table definitions from %s", len(tables), self._tables_path)
        return tables

    def load_relationships(self) -> list[Relationship]:
        """Parse and validate all FK relationship edges."""
        raw: list[dict[str, Any]] = self._read_json(self._relationships_path)
        relationships: list[Relationship] = []

        for entry in raw:
            try:
                rel = Relationship(**entry)
                relationships.append(rel)
            except Exception as exc:
                logger.warning("Skipping malformed relationship %s: %s", entry, exc)

        logger.info(
            "Loaded %d relationships from %s", len(relationships), self._relationships_path
        )
        return relationships

    def load_all(self) -> tuple[list[TableSchema], list[Relationship]]:
        """Convenience: load tables and relationships together."""
        return self.load_tables(), self.load_relationships()

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _read_json(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(f"Schema file not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array in {path}, got {type(data).__name__}")
        return data
