"""
src/api/main.py — FastAPI Application Entry Point
==================================================
Configures and launches the FastAPI application with:
- Structured logging (stdlib logging with custom formatter)
- CORS middleware
- Exception handlers
- Swagger UI / ReDoc documentation
- Lifespan event handler for startup/shutdown tasks
"""

import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.config import get_settings
from src.services.vector_store import get_vector_store

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------

def configure_logging(log_level: str = "INFO") -> None:
    """
    Configure structured logging using Python's standard library.

    Sets up a readable timestamped format for all loggers and suppresses
    noise from verbose third-party libraries.

    Args:
        log_level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    level = getattr(logging, log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
        stream=sys.stdout,
        force=True,
    )

    # Suppress noisy third-party loggers
    for noisy_logger in ["httpx", "httpcore", "chromadb", "urllib3"]:
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Application Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan context manager for startup and shutdown tasks.

    On startup:
        - Configures logging.
        - Initialises the vector store and ingests the knowledge base.

    On shutdown:
        - Logs graceful shutdown message.
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    logger = logging.getLogger(__name__)
    logger.info(
        "Starting %s v%s [%s]",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    logger.info("LLM provider: %s | Model: %s", settings.llm_provider, settings.active_model)

    # Initialise vector store (will ingest knowledge base if needed)
    try:
        logger.info("Initialising vector store...")
        vs = get_vector_store()
        stats = vs.get_collection_stats()
        logger.info(
            "Vector store ready. Collection: '%s' | Documents: %d",
            stats["collection_name"],
            stats["document_count"],
        )
    except Exception as exc:
        logger.error("Vector store initialisation failed: %s", exc)
        logger.warning("Starting without knowledge base. RAG will return empty results.")

    logger.info(
        "API server ready on http://%s:%d | Docs: http://%s:%d/docs",
        settings.api_host,
        settings.api_port,
        settings.api_host,
        settings.api_port,
    )

    yield  # Application runs here

    logger.info("Shutting down %s...", settings.app_name)


# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application instance.

    Returns:
        FastAPI: Configured application instance.
    """
    settings = get_settings()

    app = FastAPI(
        title="🤖 Multi-Agent Log Analyzer",
        description=(
            "An AI-powered incident response system that uses a multi-agent LangGraph "
            "pipeline to analyze application logs, query a RAG knowledge base, and "
            "generate actionable root-cause analysis with step-by-step fix instructions.\n\n"
            "## Agents\n"
            "1. **Log Parser Agent** — Extracts structured error context from raw logs\n"
            "2. **RAG Search Agent** — Retrieves relevant fixes from the knowledge base\n"
            "3. **Fix Generator Agent** — Synthesizes a complete incident resolution report\n\n"
            "## Quick Start\n"
            "POST raw log text to `/api/v1/analyze-log` to get started."
        ),
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        contact={
            "name": "Multi-Agent Log Analyzer",
            "url": "https://github.com/your-username/multi-agent-log-analyzer",
        },
        license_info={
            "name": "MIT License",
            "url": "https://opensource.org/licenses/MIT",
        },
    )

    # -------------------------------------------------------------------------
    # CORS Middleware
    # -------------------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if not settings.is_production else [],
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
    )

    # -------------------------------------------------------------------------
    # Global Exception Handler
    # -------------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Catch-all handler for unhandled exceptions."""
        logger = logging.getLogger(__name__)
        logger.exception("Unhandled exception on %s %s: %s", request.method, request.url, exc)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Internal server error. Please check server logs.",
                "path": str(request.url),
            },
        )

    # -------------------------------------------------------------------------
    # Include Routes
    # -------------------------------------------------------------------------
    app.include_router(router)

    return app


# ---------------------------------------------------------------------------
# Application Instance
# ---------------------------------------------------------------------------

app = create_app()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "src.api.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=cfg.environment == "development",
        log_level=cfg.log_level.lower(),
    )
