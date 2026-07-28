"""
Schema graph engine.

Builds a directed graph (DiGraph) from FK relationships where:
  - Nodes  = table names
  - Edges  = A → B means "A has a FK that references B"

Once a hybrid score identifies the top-k candidate tables (seeds), the graph
engine traverses the neighbourhood and applies additive boosts to related
tables, pulling strongly connected tables up the ranking even if they scored
poorly on text similarity alone.

Boost logic:
  - Direct neighbour (hop=1)    : graph_boost_direct
  - 2-hop neighbour (hop=2)     : graph_boost_indirect
  - Tables already in seed set  : no additional boost (avoid double-counting)
"""

from __future__ import annotations

from collections import deque

import networkx as nx

from app.config import settings
from app.models import Relationship
from app.utils import get_logger

logger = get_logger(__name__)


class GraphEngine:
    """
    FK-relationship graph for structural table expansion.

    After BM25 + embedding scoring identifies promising tables, this engine
    promotes related tables by traversing the schema graph outward from the
    seed set, applying diminishing boosts per hop.
    """

    def __init__(self) -> None:
        self._graph: nx.DiGraph = nx.DiGraph()

    # ── Index construction ─────────────────────────────────────────────────────

    def build_graph(self, relationships: list[Relationship]) -> None:
        """
        Build the directed graph from FK relationship objects.

        Args:
            relationships: List of validated Relationship objects.
        """
        self._graph.clear()
        for rel in relationships:
            self._graph.add_edge(
                rel.from_table,
                rel.to_table,
                from_column=rel.from_column,
                to_column=rel.to_column,
                rel_type=rel.relationship_type,
            )

        logger.info(
            "Schema graph built — %d nodes, %d edges",
            self._graph.number_of_nodes(),
            self._graph.number_of_edges(),
        )

    # ── Graph expansion ────────────────────────────────────────────────────────

    def compute_boosts(
        self,
        seed_tables: list[str],
        all_tables: list[str],
        max_hop: int | None = None,
    ) -> dict[str, float]:
        """
        BFS outward from `seed_tables` to compute additive score boosts.

        The boost decays per hop:
          hop-1 → settings.graph_boost_direct
          hop-2 → settings.graph_boost_indirect
          hop-3+ → 0 (ignored)

        Args:
            seed_tables: Tables already selected as top candidates.
            all_tables:  Full list of table names (to initialise boost dict).
            max_hop:     Override max traversal depth (default: settings.graph_max_hop).

        Returns:
            Mapping of table_name → additive boost score.
        """
        max_hop = max_hop if max_hop is not None else settings.graph_max_hop
        boosts: dict[str, float] = {t: 0.0 for t in all_tables}
        seed_set = set(seed_tables)

        hop_boost = {
            1: settings.graph_boost_direct,
            2: settings.graph_boost_indirect,
        }

        # BFS
        visited: set[str] = set(seed_tables)
        queue: deque[tuple[str, int]] = deque((t, 0) for t in seed_tables)

        while queue:
            current, depth = queue.popleft()
            if depth >= max_hop:
                continue

            neighbours = set(self._graph.successors(current)) | set(
                self._graph.predecessors(current)
            )

            for neighbour in neighbours:
                hop = depth + 1
                if neighbour not in seed_set and neighbour in boosts:
                    boost_val = hop_boost.get(hop, 0.0)
                    boosts[neighbour] = min(boosts[neighbour] + boost_val, 0.25)

                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append((neighbour, hop))

        applied = {k: v for k, v in boosts.items() if v > 0}
        logger.debug("Graph boosts applied to %d tables from %d seeds", len(applied), len(seed_tables))
        return boosts

    # ── Graph introspection ────────────────────────────────────────────────────

    def neighbours(self, table: str) -> list[str]:
        """Return all direct neighbours (both directions) of a table."""
        succs = list(self._graph.successors(table))
        preds = list(self._graph.predecessors(table))
        return list(set(succs + preds))

    def shortest_path(self, source: str, target: str) -> list[str] | None:
        """Return the shortest directed path between two tables, or None."""
        try:
            return nx.shortest_path(self._graph, source=source, target=target)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def get_table_centrality(self) -> dict[str, float]:
        """Return degree centrality for each table (useful for debugging)."""
        return nx.degree_centrality(self._graph)

    def stats(self) -> dict[str, int]:
        return {
            "nodes": self._graph.number_of_nodes(),
            "edges": self._graph.number_of_edges(),
        }
