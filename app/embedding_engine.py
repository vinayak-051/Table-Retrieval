"""
Semantic embedding engine.

Uses sentence-transformers/all-MiniLM-L6-v2 (22M params, 384-dim) to encode
table documents and queries into dense vectors.  Cosine similarity between
query and document vectors provides the semantic relevance score.

Embeddings are cached to disk (pickle) so the model only encodes table documents
once.  FAISS is optionally used for approximate nearest-neighbour search on
large schemas (>500 tables).

The engine is fully self-contained — no external API calls are made.
"""

from __future__ import annotations

# ── SSL bypass for corporate networks ─────────────────────────────────────────
# Hugging Face hub uses httpx which may fail SSL verification on networks with
# SSL inspection proxies. Patch both Client variants to disable verification.
import ssl as _ssl
import warnings as _warnings
_warnings.filterwarnings("ignore", category=Warning)
_ssl._create_default_https_context = _ssl._create_unverified_context  # type: ignore[attr-defined]
try:
    import httpx as _httpx
    _OrigClient = _httpx.Client
    _OrigAsync  = _httpx.AsyncClient

    class _NoSSL(_OrigClient):
        def __init__(self, *a, **kw):
            kw["verify"] = False
            super().__init__(*a, **kw)

    class _NoSSLAsync(_OrigAsync):
        def __init__(self, *a, **kw):
            kw["verify"] = False
            super().__init__(*a, **kw)

    _httpx.Client = _NoSSL          # type: ignore[assignment]
    _httpx.AsyncClient = _NoSSLAsync  # type: ignore[assignment]
except Exception:
    pass
# ──────────────────────────────────────────────────────────────────────────────

import pickle
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings
from app.utils import get_logger, min_max_normalise

logger = get_logger(__name__)

# Optional FAISS import — graceful degradation if not installed
try:
    import faiss  # type: ignore[import]
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False
    logger.debug("FAISS not installed — falling back to numpy cosine similarity")


class EmbeddingEngine:
    """
    Dense vector search engine for table retrieval.

    Encodes each table document once at startup, then for every query encodes
    it on-the-fly and computes cosine similarity against the table matrix.

    Attributes:
        table_names: Ordered list of table names (maps row index → name).
        embeddings:  (N, D) float32 matrix of table embeddings.
    """

    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None
        self.table_names: list[str] = []
        self.embeddings: NDArray[np.float32] | None = None
        self._faiss_index: object | None = None   # faiss.IndexFlatIP

    # ── Index construction ─────────────────────────────────────────────────────

    def build_index(self, documents: dict[str, str]) -> None:
        """
        Encode table documents and build the similarity index.

        Loads cached embeddings if available and `force_recompute` is False.

        Args:
            documents: Mapping of table_name → preprocessed text document.
        """
        if not documents:
            raise ValueError("Cannot build embedding index from empty document set")

        self.table_names = list(documents.keys())
        docs = list(documents.values())

        cache_path = settings.embedding_cache_path
        settings.embeddings_dir.mkdir(parents=True, exist_ok=True)

        if cache_path.exists() and not settings.force_recompute_embeddings:
            self.embeddings = self._load_cache(cache_path, docs)

        if self.embeddings is None:
            logger.info(
                "Encoding %d table documents with '%s' …",
                len(docs),
                settings.embedding_model_name,
            )
            model = self._get_model()
            self.embeddings = model.encode(
                docs,
                batch_size=settings.embedding_batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,   # unit-norm → dot product == cosine
            ).astype(np.float32)

            self._save_cache(cache_path, self.embeddings, self.table_names, docs)
            logger.info("Embeddings saved to %s", cache_path)

        logger.info(
            "Embedding index ready — %d tables, dim=%d",
            len(self.table_names),
            self.embeddings.shape[1],
        )

        if settings.use_faiss and _FAISS_AVAILABLE:
            self._build_faiss_index()

    # ── Scoring ────────────────────────────────────────────────────────────────

    def score(self, query: str) -> dict[str, float]:
        """
        Compute cosine similarity between the query and every table.

        Returns:
            Mapping of table_name → cosine similarity in [−1, 1].
            (Negative values rarely occur with normalised embeddings.)
        """
        self._ensure_built()
        q_vec = self._encode_query(query)

        if settings.use_faiss and _FAISS_AVAILABLE and self._faiss_index is not None:
            return self._faiss_score(q_vec)

        # numpy path (default)
        sims: NDArray[np.float32] = cosine_similarity(q_vec, self.embeddings)[0]
        return dict(zip(self.table_names, sims.tolist()))

    def score_normalised(self, query: str) -> dict[str, float]:
        """Score and normalise to [0, 1] using min-max scaling."""
        return min_max_normalise(self.score(query))

    # ── FAISS helpers ──────────────────────────────────────────────────────────

    def _build_faiss_index(self) -> None:
        """Build an inner-product FAISS index (vectors are already unit-normed)."""
        dim = self.embeddings.shape[1]  # type: ignore[union-attr]
        index = faiss.IndexFlatIP(dim)
        index.add(self.embeddings)  # type: ignore[arg-type]
        self._faiss_index = index
        logger.info("FAISS IndexFlatIP built (%d vectors, dim=%d)", len(self.table_names), dim)

    def _faiss_score(self, q_vec: NDArray[np.float32]) -> dict[str, float]:
        sims, indices = self._faiss_index.search(q_vec, len(self.table_names))  # type: ignore[union-attr]
        scores = {self.table_names[int(i)]: float(s) for s, i in zip(sims[0], indices[0])}
        return scores

    # ── Model ──────────────────────────────────────────────────────────────────

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading sentence-transformer model '%s' …", settings.embedding_model_name)
            self._model = SentenceTransformer(settings.embedding_model_name)
        return self._model

    def _encode_query(self, query: str) -> NDArray[np.float32]:
        model = self._get_model()
        return model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

    # ── Cache helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _save_cache(
        path: Path,
        embeddings: NDArray[np.float32],
        table_names: list[str],
        docs: list[str],
    ) -> None:
        payload = {
            "embeddings": embeddings,
            "table_names": table_names,
            "doc_hashes": [hash(d) for d in docs],
            "model": settings.embedding_model_name,
        }
        with open(path, "wb") as fh:
            pickle.dump(payload, fh)

    def _load_cache(
        self, path: Path, current_docs: list[str]
    ) -> NDArray[np.float32] | None:
        try:
            with open(path, "rb") as fh:
                payload: dict = pickle.load(fh)

            # Invalidate cache on model change, table count change, or doc change
            if payload.get("model") != settings.embedding_model_name:
                logger.info("Embedding cache invalidated — model changed")
                return None
            if payload.get("table_names") != self.table_names:
                logger.info("Embedding cache invalidated — table list changed")
                return None
            if payload.get("doc_hashes") != [hash(d) for d in current_docs]:
                logger.info("Embedding cache invalidated — documents changed")
                return None

            logger.info("Loaded embeddings from cache (%s)", path)
            return payload["embeddings"]
        except Exception as exc:
            logger.warning("Failed to load embedding cache: %s", exc)
            return None

    # ── Private guard ──────────────────────────────────────────────────────────

    def _ensure_built(self) -> None:
        if self.embeddings is None:
            raise RuntimeError(
                "EmbeddingEngine.build_index() must be called before scoring"
            )
