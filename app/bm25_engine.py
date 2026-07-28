"""
BM25 retrieval engine.

Wraps rank-bm25's BM25Okapi with custom tokenisation that handles
camelCase / snake_case identifiers common in database schemas.

BM25 (Best Match 25) is a probabilistic ranking function that scores documents
by term frequency (TF) — dampened by document length — and inverse document
frequency (IDF).  The k1 and b parameters control TF saturation and
length normalisation respectively.
"""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from app.config import settings
from app.utils import get_logger, min_max_normalise, tokenise

logger = get_logger(__name__)


class BM25Engine:
    """
    Builds a BM25 index over table documents and scores queries against it.

    The index is built once at startup from the preprocessed document strings.
    Scoring is O(V) where V is the vocabulary size — effectively instant for
    schemas up to thousands of tables.

    Attributes:
        table_names: Ordered list of table names (maps score index → name).
        _bm25: Underlying BM25Okapi instance.
    """

    def __init__(self) -> None:
        self.table_names: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []

    # ── Index construction ─────────────────────────────────────────────────────

    def build_index(self, documents: dict[str, str]) -> None:
        """
        Build the BM25 index from a mapping of table_name → document text.

        Args:
            documents: Preprocessed text document per table name.
        """
        if not documents:
            raise ValueError("Cannot build BM25 index from empty document set")

        self.table_names = list(documents.keys())
        self._tokenized_corpus = [tokenise(doc) for doc in documents.values()]

        self._bm25 = BM25Okapi(
            self._tokenized_corpus,
            k1=settings.bm25_k1,
            b=settings.bm25_b,
        )
        logger.info(
            "BM25 index built — %d tables, vocabulary size ~%d",
            len(self.table_names),
            len(self._bm25.idf),
        )

    # ── Scoring ────────────────────────────────────────────────────────────────

    def score(self, query: str) -> dict[str, float]:
        """
        Score all indexed tables against the query.

        Args:
            query: Raw natural-language query string.

        Returns:
            Mapping of table_name → raw BM25 score (unnormalised).
        """
        self._ensure_built()
        query_tokens = tokenise(query)
        if not query_tokens:
            logger.warning("BM25 received empty token list after tokenisation")
            return {name: 0.0 for name in self.table_names}

        raw_scores: list[float] = self._bm25.get_scores(query_tokens).tolist()  # type: ignore[attr-defined]
        return dict(zip(self.table_names, raw_scores))

    def score_normalised(self, query: str) -> dict[str, float]:
        """Score and normalise to [0, 1] using min-max scaling."""
        return min_max_normalise(self.score(query))

    # ── Introspection helpers ──────────────────────────────────────────────────

    def top_terms(self, table_name: str, n: int = 10) -> list[tuple[str, float]]:
        """Return the n highest-IDF tokens in a table's document (for debugging)."""
        self._ensure_built()
        idx = self.table_names.index(table_name)
        tokens = self._tokenized_corpus[idx]
        idf = self._bm25.idf  # type: ignore[attr-defined]
        scored = {t: idf.get(t, 0.0) for t in set(tokens)}
        return sorted(scored.items(), key=lambda x: x[1], reverse=True)[:n]

    # ── Private ────────────────────────────────────────────────────────────────

    def _ensure_built(self) -> None:
        if self._bm25 is None:
            raise RuntimeError("BM25Engine.build_index() must be called before scoring")
