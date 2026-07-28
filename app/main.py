"""
FastAPI application entry point.

Endpoints:
  POST /retrieve          — main table retrieval endpoint
  GET  /health            — liveness check
  GET  /tables            — list all indexed tables
  GET  /tables/{name}     — details for one table
  GET  /graph/neighbours  — neighbours in the schema graph
  GET  /cache/stats       — query cache statistics
  DELETE /cache           — clear query cache

The pipeline singleton is initialised once in the lifespan context manager,
making all startup work (model loading, embedding encoding, index building)
happen before the first request is served.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import settings
from app.models import (
    HealthResponse,
    RetrieveRequest,
    RetrieveResponse,
    TableInfoResponse,
)
from app.retrieval import pipeline
from app.utils import get_logger

logger = get_logger(__name__)

# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting up — initialising retrieval pipeline …")
    t0 = time.perf_counter()
    pipeline.initialise()
    elapsed = (time.perf_counter() - t0) * 1000
    logger.info("Startup complete in %.1f ms", elapsed)
    yield
    logger.info("Shutting down")


# ── Application factory ────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description=settings.api_description,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _register_routes(app)
    return app


# ── Route registration ─────────────────────────────────────────────────────────

def _register_routes(app: FastAPI) -> None:

    # ── UI ─────────────────────────────────────────────────────────────────────
    _UI_PATH = Path(__file__).parent / "ui.html"

    @app.get("/", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        return FileResponse(_UI_PATH, media_type="text/html")

    # ── Core retrieval ──────────────────────────────────────────────────────────
    @app.post(
        "/retrieve",
        response_model=RetrieveResponse,
        summary="Retrieve relevant tables for a natural-language query",
        tags=["Retrieval"],
        responses={
            200: {"description": "Ranked list of relevant tables"},
            422: {"description": "Validation error in request body"},
            500: {"description": "Internal server error"},
        },
    )
    async def retrieve(request: RetrieveRequest) -> RetrieveResponse:
        """
        Given a natural-language query describing a data operation,
        return the most relevant database tables ranked by hybrid score.

        The score is computed as:
        ```
        score = 0.45 × BM25_norm + 0.55 × cosine_similarity + graph_boost
        ```

        Both BM25 and cosine scores are min-max normalised to [0, 1].
        Graph boost adds up to 0.08 for direct FK neighbours of top tables.
        """
        try:
            return pipeline.retrieve(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception as exc:
            logger.exception("Unexpected error during retrieval: %s", exc)
            raise HTTPException(status_code=500, detail="Internal retrieval error")

    # ── Health check ────────────────────────────────────────────────────────────
    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Service health check",
        tags=["Operations"],
    )
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=settings.api_version,
            total_tables=len(pipeline.get_table_names()),
            embedding_model=settings.embedding_model_name,
            cache_enabled=settings.enable_query_cache,
        )

    # ── Table listing ───────────────────────────────────────────────────────────
    @app.get(
        "/tables",
        response_model=TableInfoResponse,
        summary="List all indexed tables",
        tags=["Schema"],
    )
    async def list_tables() -> TableInfoResponse:
        tables = pipeline.get_tables_info()
        return TableInfoResponse(total=len(tables), tables=tables)

    # ── Table detail ────────────────────────────────────────────────────────────
    @app.get(
        "/tables/{table_name}",
        summary="Get details for a specific table",
        tags=["Schema"],
    )
    async def get_table(table_name: str) -> dict[str, Any]:
        tables = pipeline.get_tables_info()
        for t in tables:
            if t["name"] == table_name.lower():
                return t
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found")

    # ── Graph neighbours ────────────────────────────────────────────────────────
    @app.get(
        "/graph/neighbours",
        summary="Get FK neighbours of a table in the schema graph",
        tags=["Schema"],
    )
    async def graph_neighbours(
        table: str = Query(..., description="Table name to look up")
    ) -> dict[str, Any]:
        neighbours = pipeline._graph.neighbours(table)
        if not neighbours and table not in pipeline.get_table_names():
            raise HTTPException(status_code=404, detail=f"Table '{table}' not in graph")
        return {"table": table, "neighbours": neighbours, "count": len(neighbours)}

    # ── Cache stats ─────────────────────────────────────────────────────────────
    @app.get(
        "/cache/stats",
        summary="Query cache hit/miss statistics",
        tags=["Operations"],
    )
    async def cache_stats() -> dict[str, Any]:
        return pipeline.cache_stats()

    # ── Cache clear ─────────────────────────────────────────────────────────────
    @app.delete(
        "/cache",
        summary="Clear the query result cache",
        tags=["Operations"],
    )
    async def clear_cache() -> dict[str, str]:
        pipeline.clear_cache()
        return {"status": "cache cleared"}


# ── App singleton ──────────────────────────────────────────────────────────────
app = create_app()


# ── Dev server entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=settings.log_level.upper(), format=settings.log_format)
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
