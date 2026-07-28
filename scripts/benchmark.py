"""
Benchmark and evaluation script for the Table Retrieval System.

Runs a battery of labelled test queries, measures:
  - Precision@K
  - Recall@K
  - MRR (Mean Reciprocal Rank)
  - Average retrieval latency

Usage:
    # From the table_retrieval/ directory:
    python -m scripts.benchmark
    python -m scripts.benchmark --top-k 5 --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

import requests

# ── Ground-truth test queries ──────────────────────────────────────────────────
# Format: {"query": str, "relevant_tables": list[str]}
# relevant_tables are the expected tables; order does not matter for recall/precision.

EVAL_QUERIES: list[dict[str, Any]] = [
    # ── Assessment Q2 ──────────────────────────────────────────────────────────
    {
        "query": "Show all products sold by seller TechZone",
        "relevant_tables": ["seller_mst", "product"],
    },
    # ── Assessment Q3 ──────────────────────────────────────────────────────────
    {
        "query": "List all orders where a coupon was applied during checkout",
        "relevant_tables": ["tbl_ord_hdr", "coupon"],
    },
    # ── Assessment Q4 ──────────────────────────────────────────────────────────
    {
        "query": "Find customers who have saved products to their wishlist",
        "relevant_tables": ["wishlist_item", "customer", "product"],
    },
    # ── Assessment Q5 ──────────────────────────────────────────────────────────
    {
        "query": "Show products that customers returned after they had already been delivered",
        "relevant_tables": ["return_req", "ship_hdr", "tbl_ord_item", "product"],
    },
    # ── Assessment Q6 ──────────────────────────────────────────────────────────
    {
        "query": "Find customers who received refunds for returned products",
        "relevant_tables": ["rfnd_log", "return_req", "customer"],
    },
    # ── Assessment Q7 ──────────────────────────────────────────────────────────
    {
        "query": "List sellers whose products have received reviews with ratings below 2",
        "relevant_tables": ["seller_mst", "review", "product"],
    },
    # ── Assessment Q8 ──────────────────────────────────────────────────────────
    {
        "query": "Find customers who added products to their cart but later purchased the same products",
        "relevant_tables": ["cart_item", "tbl_ord_item", "tbl_ord_hdr", "customer", "product"],
    },
    # ── Assessment Q9 ──────────────────────────────────────────────────────────
    {
        "query": "Identify products that were returned refunded and later purchased again by the same customer",
        "relevant_tables": ["return_req", "rfnd_log", "tbl_ord_item", "tbl_ord_hdr", "customer", "product"],
    },
    # ── Assessment Q10 ─────────────────────────────────────────────────────────
    {
        "query": "Find customers who purchased products from different sellers received shipments from multiple warehouses returned at least one item and whose refund has not yet been processed",
        "relevant_tables": ["customer", "tbl_ord_hdr", "tbl_ord_item", "seller_mst", "ship_hdr", "warehouse", "return_req", "rfnd_log"],
    },
    # ── Assessment Q11 ─────────────────────────────────────────────────────────
    {
        "query": "Identify customers who viewed a product multiple times added it to their wishlist later purchased it using a coupon submitted a low-rated review returned the product but have not yet received a refund",
        "relevant_tables": ["recently_viewed", "wishlist_item", "coupon", "tbl_ord_hdr", "tbl_ord_item", "review", "return_req", "rfnd_log", "customer", "product"],
    },
    # ── Additional general queries ─────────────────────────────────────────────
    {
        "query": "Show customers who have placed orders but have not completed payment",
        "relevant_tables": ["pay_trn", "tbl_ord_hdr", "customer"],
    },
    {
        "query": "Find products that are currently out of stock",
        "relevant_tables": ["inv_stock", "product", "warehouse"],
    },
    {
        "query": "List customers who purchased products but never submitted a review",
        "relevant_tables": ["review", "tbl_ord_item", "tbl_ord_hdr", "customer", "product"],
    },
    {
        "query": "Get the top selling products by category",
        "relevant_tables": ["product", "tbl_ord_item", "category"],
    },
    {
        "query": "Track shipment status for a delivered order",
        "relevant_tables": ["ship_hdr", "tbl_ord_hdr", "customer"],
    },
    {
        "query": "Find all payment transactions that failed",
        "relevant_tables": ["pay_trn", "tbl_ord_hdr", "customer"],
    },
    {
        "query": "Get seller performance metrics including total sales and ratings",
        "relevant_tables": ["seller_mst", "tbl_ord_item", "review"],
    },
    {
        "query": "List all addresses registered to customers",
        "relevant_tables": ["cust_addr", "customer"],
    },
    {
        "query": "Get all active coupons with their discount types and expiry dates",
        "relevant_tables": ["coupon"],
    },
    {
        "query": "Find products recently viewed or browsed by customers",
        "relevant_tables": ["recently_viewed", "product", "customer"],
    },
]


# ── Metrics ────────────────────────────────────────────────────────────────────

def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    top_k = retrieved[:k]
    hits = sum(1 for t in top_k if t in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    top_k = set(retrieved[:k])
    hits = sum(1 for t in relevant if t in top_k)
    return hits / len(relevant) if relevant else 0.0


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    for rank, table in enumerate(retrieved, start=1):
        if table in relevant:
            return 1.0 / rank
    return 0.0


# ── Benchmarker ────────────────────────────────────────────────────────────────

class Benchmarker:
    def __init__(self, base_url: str, top_k: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.top_k = top_k
        self.session = requests.Session()

    def _retrieve(self, query: str) -> tuple[list[str], float]:
        """Call /retrieve and return (table_names, latency_ms)."""
        payload = {"query": query, "top_k": self.top_k}
        t0 = time.perf_counter()
        resp = self.session.post(f"{self.base_url}/retrieve", json=payload, timeout=30)
        latency_ms = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        data = resp.json()
        raw = data["tables"]
        tables = [t if isinstance(t, str) else t["name"] for t in raw]
        return tables, latency_ms

    def run(self) -> dict[str, Any]:
        results = []
        latencies: list[float] = []

        print(f"\n{'='*70}")
        print(f"  TABLE RETRIEVAL BENCHMARK  |  top_k={self.top_k}  |  {len(EVAL_QUERIES)} queries")
        print(f"{'='*70}\n")

        for i, item in enumerate(EVAL_QUERIES, 1):
            query = item["query"]
            relevant = item["relevant_tables"]

            try:
                retrieved, latency = self._retrieve(query)
            except Exception as exc:
                print(f"[{i:02d}] ERROR: {exc}")
                continue

            latencies.append(latency)
            p_k = precision_at_k(retrieved, relevant, self.top_k)
            r_k = recall_at_k(retrieved, relevant, self.top_k)
            rr = reciprocal_rank(retrieved, relevant)

            results.append({"precision": p_k, "recall": r_k, "rr": rr, "latency_ms": latency})

            # Pretty print per-query result
            hit_mark = "OK" if rr > 0 else "MISS"
            print(
                f"[{i:02d}] {hit_mark}  P@{self.top_k}={p_k:.2f}  "
                f"R@{self.top_k}={r_k:.2f}  RR={rr:.2f}  "
                f"{latency:6.1f}ms\n"
                f"     Q: {query[:65]}\n"
                f"     Retrieved : {retrieved[:5]}\n"
                f"     Relevant  : {relevant}\n"
            )

        if not results:
            print("No results — is the server running?")
            return {}

        avg_p = statistics.mean(r["precision"] for r in results)
        avg_r = statistics.mean(r["recall"] for r in results)
        mrr = statistics.mean(r["rr"] for r in results)
        avg_lat = statistics.mean(latencies)
        p95_lat = sorted(latencies)[int(len(latencies) * 0.95)]

        summary = {
            f"Precision@{self.top_k}": round(avg_p, 4),
            f"Recall@{self.top_k}": round(avg_r, 4),
            "MRR": round(mrr, 4),
            "Avg_latency_ms": round(avg_lat, 2),
            "P95_latency_ms": round(p95_lat, 2),
            "queries_evaluated": len(results),
        }

        print(f"\n{'='*70}")
        print("  SUMMARY")
        print(f"{'='*70}")
        for k, v in summary.items():
            print(f"  {k:<25} {v}")
        print(f"{'='*70}\n")

        return summary


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the Table Retrieval API")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--top-k", type=int, default=10, help="Number of tables to retrieve")
    parser.add_argument("--output", help="Save results to a JSON file")
    args = parser.parse_args()

    bench = Benchmarker(base_url=args.url, top_k=args.top_k)
    summary = bench.run()

    if args.output and summary:
        with open(args.output, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
