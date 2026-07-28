"""
Hybrid ranker — combines BM25, embedding, and graph signals into a single score.

Scoring formula:
    final_score = w_bm25 * norm_bm25 + w_emb * norm_emb + graph_boost

Both BM25 and embedding scores are independently min-max normalised to [0, 1]
before combining, ensuring neither dominates due to scale differences.
The graph boost is an additive term (≤0.25) from the graph engine.
The final score is clamped to [0, 1].

Default weights:  BM25 = 0.45,  Embedding = 0.55
(can be overridden per-request via the API or globally via config).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import settings
from app.models import IntermediateScores, TableScore
from app.utils import get_logger, min_max_normalise

logger = get_logger(__name__)


@dataclass
class RankingResult:
    """Output of a single ranking pass."""
    ranked_tables: list[TableScore]
    intermediate: list[IntermediateScores]


class HybridRanker:
    """
    Combines BM25, embedding cosine, and graph boost signals.

    Instances are stateless — weight overrides are passed per `rank()` call.
    """

    def __init__(
        self,
        bm25_weight: float = settings.bm25_weight,
        embedding_weight: float = settings.embedding_weight,
    ) -> None:
        self._default_bm25_w = bm25_weight
        self._default_emb_w = embedding_weight

    # ── Main ranking method ────────────────────────────────────────────────────

    def rank(
        self,
        bm25_scores: dict[str, float],
        embedding_scores: dict[str, float],
        graph_boosts: dict[str, float] | None = None,
        top_k: int = settings.default_top_k,
        bm25_weight: float | None = None,
        embedding_weight: float | None = None,
    ) -> RankingResult:
        """
        Produce a ranked list of tables from per-engine score dicts.

        Args:
            bm25_scores:       Raw BM25 scores (table_name → float).
            embedding_scores:  Raw cosine similarities (table_name → float).
            graph_boosts:      Additive boosts from the graph engine (optional).
            top_k:             Number of top tables to return.
            bm25_weight:       Override default BM25 weight.
            embedding_weight:  Override default embedding weight.

        Returns:
            RankingResult containing ranked TableScore list + debug intermediates.
        """
        w_bm25 = bm25_weight if bm25_weight is not None else self._default_bm25_w
        w_emb = embedding_weight if embedding_weight is not None else self._default_emb_w
        self._validate_weights(w_bm25, w_emb)

        all_tables = set(bm25_scores) | set(embedding_scores)
        boosts = graph_boosts or {}

        # Normalise each signal independently
        norm_bm25 = min_max_normalise(bm25_scores)
        norm_emb = min_max_normalise(embedding_scores)

        ranked: list[TableScore] = []
        debug_list: list[IntermediateScores] = []

        for table in all_tables:
            nb = norm_bm25.get(table, 0.0)
            ne = norm_emb.get(table, 0.0)
            boost = boosts.get(table, 0.0)
            final = min(w_bm25 * nb + w_emb * ne + boost, 1.0)

            ranked.append(
                TableScore(
                    name=table,
                    score=round(final, 6),
                    bm25_score=round(nb, 6),
                    embedding_score=round(ne, 6),
                    graph_boost=round(boost, 6),
                )
            )
            debug_list.append(
                IntermediateScores(
                    table_name=table,
                    raw_bm25=round(bm25_scores.get(table, 0.0), 6),
                    raw_embedding=round(embedding_scores.get(table, 0.0), 6),
                    normalised_bm25=round(nb, 6),
                    normalised_embedding=round(ne, 6),
                    graph_boost=round(boost, 6),
                    final_score=round(final, 6),
                )
            )

        ranked.sort(key=lambda x: x.score, reverse=True)
        debug_list.sort(key=lambda x: x.final_score, reverse=True)

        logger.debug(
            "Ranking complete — top table: '%s' (%.4f)",
            ranked[0].name if ranked else "n/a",
            ranked[0].score if ranked else 0.0,
        )
        return RankingResult(
            ranked_tables=ranked[:top_k],
            intermediate=debug_list[:top_k],
        )

    # ── Private ────────────────────────────────────────────────────────────────

    @staticmethod
    def _validate_weights(w_bm25: float, w_emb: float) -> None:
        total = w_bm25 + w_emb
        if abs(total - 1.0) > 1e-3:
            raise ValueError(
                f"Weights must sum to 1.0 — got bm25={w_bm25}, emb={w_emb} (sum={total:.4f})"
            )
