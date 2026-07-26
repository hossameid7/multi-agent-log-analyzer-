"""
src/api/routes.py — FastAPI Route Definitions
==============================================
Defines all API endpoints for the multi-agent log analyzer.

Endpoints:
    GET  /health               — Health check
    POST /api/v1/analyze-log   — Analyze log text or uploaded log file
    GET  /api/v1/kb/stats      — Knowledge base statistics
    POST /api/v1/kb/reload     — Reload knowledge base into vector store
"""

import logging
import time
from io import BytesIO
from typing import Annotated, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.agents.fix_generator_agent import IncidentAnalysisReport
from src.agents.orchestrator import run_analysis
from src.config import get_settings
from src.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter()
settings = get_settings()


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class AnalyzeLogRequest(BaseModel):
    """Request body for the analyze-log endpoint (JSON mode)."""

    log_text: str = Field(
        description="Raw log text to analyze",
        min_length=10,
        examples=[
            "2024-01-15 14:23:01 ERROR [PostgreSQL] FATAL: sorry, too many clients already\n"
            "DETAIL: connection pool exhausted at 100/100 connections"
        ],
    )


class HealthResponse(BaseModel):
    """Response model for the health check endpoint."""

    status: str
    app_name: str
    version: str
    environment: str
    vector_db_ready: bool
    llm_provider: str
    timestamp: float


class AnalysisResponse(BaseModel):
    """Response wrapper for the log analysis endpoint."""

    success: bool
    analysis_time_seconds: float
    report: Optional[IncidentAnalysisReport]
    error: Optional[str] = None


class KBStatsResponse(BaseModel):
    """Response model for knowledge base statistics."""

    collection_name: str
    document_count: int
    embedding_model: str
    persistence_dir: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Returns the current health status of the API service.",
    tags=["System"],
)
async def health_check() -> HealthResponse:
    """
    Perform a health check on the API and its dependencies.

    Returns:
        HealthResponse: Current system health status.
    """
    vector_db_ready = False
    try:
        vs = get_vector_store()
        stats = vs.get_collection_stats()
        vector_db_ready = stats["document_count"] >= 0
    except Exception as exc:
        logger.warning("Health check: VectorDB not ready: %s", exc)

    return HealthResponse(
        status="healthy",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        vector_db_ready=vector_db_ready,
        llm_provider=settings.llm_provider,
        timestamp=time.time(),
    )


@router.post(
    "/api/v1/analyze-log",
    response_model=AnalysisResponse,
    summary="Analyze Log (JSON)",
    description=(
        "Accepts raw log text as JSON and runs the full multi-agent analysis pipeline. "
        "Returns a structured incident report with root cause, fix steps, and commands."
    ),
    tags=["Analysis"],
    status_code=status.HTTP_200_OK,
)
async def analyze_log_json(request: AnalyzeLogRequest) -> AnalysisResponse:
    """
    Run multi-agent log analysis on JSON-submitted log text.

    Args:
        request: AnalyzeLogRequest containing the raw log text.

    Returns:
        AnalysisResponse: The full incident analysis report.

    Raises:
        HTTPException 422: If the log text is empty or too short.
        HTTPException 500: If the analysis pipeline fails.
    """
    return await _run_analysis_pipeline(request.log_text)


@router.post(
    "/api/v1/analyze-log/upload",
    response_model=AnalysisResponse,
    summary="Analyze Log (File Upload)",
    description=(
        "Accepts a .log file upload and runs the full multi-agent analysis pipeline. "
        "Supports plain text log files up to 10MB."
    ),
    tags=["Analysis"],
    status_code=status.HTTP_200_OK,
)
async def analyze_log_upload(
    file: Annotated[UploadFile, File(description="Log file to analyze (.log, .txt)")],
) -> AnalysisResponse:
    """
    Run multi-agent log analysis on an uploaded log file.

    Args:
        file: Uploaded log file (text/plain or .log extension).

    Returns:
        AnalysisResponse: The full incident analysis report.

    Raises:
        HTTPException 400: If the file is empty, too large, or unreadable.
        HTTPException 500: If the analysis pipeline fails.
    """
    # Validate file size (10MB limit)
    MAX_SIZE = 10 * 1024 * 1024  # 10 MB
    content = await file.read()

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(content) > MAX_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Maximum size is {MAX_SIZE // (1024*1024)}MB.",
        )

    try:
        log_text = content.decode("utf-8")
    except UnicodeDecodeError:
        try:
            log_text = content.decode("latin-1")
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File encoding not supported. Please upload a UTF-8 text file.",
            )

    logger.info(
        "Received log file upload: '%s' (%d bytes)", file.filename, len(content)
    )
    return await _run_analysis_pipeline(log_text, source=file.filename)


@router.get(
    "/api/v1/kb/stats",
    response_model=KBStatsResponse,
    summary="Knowledge Base Statistics",
    description="Returns statistics about the current vector database knowledge base.",
    tags=["Knowledge Base"],
)
async def get_kb_stats() -> KBStatsResponse:
    """
    Return current knowledge base vector store statistics.

    Returns:
        KBStatsResponse: Collection name, document count, and configuration.

    Raises:
        HTTPException 503: If the vector store is not accessible.
    """
    try:
        vs = get_vector_store()
        stats = vs.get_collection_stats()
        return KBStatsResponse(**stats)
    except Exception as exc:
        logger.error("Failed to get KB stats: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        )


@router.post(
    "/api/v1/kb/reload",
    summary="Reload Knowledge Base",
    description="Force re-ingestion of the knowledge base Markdown files into the vector store.",
    tags=["Knowledge Base"],
)
async def reload_knowledge_base() -> JSONResponse:
    """
    Trigger a force-reload of the knowledge base into ChromaDB.

    Clears all existing vectors and re-ingests from the knowledge base directory.

    Returns:
        JSONResponse: Number of chunks ingested.

    Raises:
        HTTPException 500: If ingestion fails.
    """
    try:
        vs = get_vector_store()
        count = vs.ingest_knowledge_base(force_reload=True)
        return JSONResponse(
            content={"success": True, "chunks_ingested": count, "message": "Knowledge base reloaded successfully."}
        )
    except Exception as exc:
        logger.error("Failed to reload knowledge base: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Knowledge base reload failed: {exc}",
        )


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

async def _run_analysis_pipeline(log_text: str, source: str = "api") -> AnalysisResponse:
    """
    Execute the multi-agent analysis pipeline and handle errors gracefully.

    Args:
        log_text: Raw log text to analyze.
        source: Source identifier for logging (e.g., 'api', filename).

    Returns:
        AnalysisResponse: Successful analysis or error response.
    """
    start_time = time.monotonic()

    logger.info(
        "Starting analysis pipeline. Source: '%s', Log length: %d chars",
        source,
        len(log_text),
    )

    try:
        report = run_analysis(raw_log=log_text)
        elapsed = round(time.monotonic() - start_time, 3)

        logger.info(
            "Analysis complete in %.3fs. Error type: %s, Urgency: %s",
            elapsed,
            report.error_type,
            report.urgency,
        )

        return AnalysisResponse(
            success=True,
            analysis_time_seconds=elapsed,
            report=report,
        )

    except ValueError as exc:
        elapsed = round(time.monotonic() - start_time, 3)
        logger.warning("Analysis input validation error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )

    except RuntimeError as exc:
        elapsed = round(time.monotonic() - start_time, 3)
        logger.error("Analysis pipeline runtime error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {exc}",
        )

    except Exception as exc:
        elapsed = round(time.monotonic() - start_time, 3)
        logger.exception("Unexpected error during analysis: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred. Please check server logs.",
        )
