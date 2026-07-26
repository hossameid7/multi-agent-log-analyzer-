"""
tests/test_api.py — FastAPI API Tests
======================================
Integration tests for the FastAPI endpoints.

Uses pytest-asyncio and the FastAPI TestClient to test all routes.
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.agents.fix_generator_agent import FixStep, IncidentAnalysisReport
from src.api.main import create_app

# ---------------------------------------------------------------------------
# Test Application & Client
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    """Create a FastAPI TestClient with mocked dependencies."""
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Sample Data
# ---------------------------------------------------------------------------

SAMPLE_REPORT = IncidentAnalysisReport(
    incident_id="INC-20240115-abcdef12",
    error_type="PostgreSQLConnectionPoolExhausted",
    severity="CRITICAL",
    affected_services=["postgresql", "app-server"],
    root_cause_summary="PostgreSQL max_connections limit reached due to connection leaks.",
    confidence_level="HIGH",
    fix_steps=[
        FixStep(
            step_number=1,
            description="Kill idle connections",
            command='psql -U postgres -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = \'idle\';"',
            expected_outcome="Connections freed",
        )
    ],
    primary_command='psql -U postgres -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = \'idle\';"',
    preventive_measures=["Deploy PgBouncer", "Monitor connection pool usage"],
    estimated_impact="Complete outage for all database-dependent services",
    urgency="IMMEDIATE",
    rag_sources_used=["common_fixes.md"],
)

SAMPLE_LOG_TEXT = (
    "2024-01-15 14:23:01 ERROR [PostgreSQL] "
    "FATAL: sorry, too many clients already\n"
    "DETAIL: connection pool exhausted at 100/100 connections"
)


# ---------------------------------------------------------------------------
# Health Check Tests
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    """Tests for the GET /health endpoint."""

    @patch("src.api.routes.get_vector_store")
    def test_health_returns_200(self, mock_get_vs, client):
        """Test that health check returns HTTP 200."""
        mock_vs = MagicMock()
        mock_vs.get_collection_stats.return_value = {
            "collection_name": "test",
            "document_count": 10,
            "embedding_model": "all-MiniLM-L6-v2",
            "persistence_dir": "./data/chroma_db",
        }
        mock_get_vs.return_value = mock_vs

        response = client.get("/health")

        assert response.status_code == 200

    @patch("src.api.routes.get_vector_store")
    def test_health_response_structure(self, mock_get_vs, client):
        """Test that health response contains required fields."""
        mock_vs = MagicMock()
        mock_vs.get_collection_stats.return_value = {
            "collection_name": "test",
            "document_count": 5,
            "embedding_model": "all-MiniLM-L6-v2",
            "persistence_dir": "./data/chroma_db",
        }
        mock_get_vs.return_value = mock_vs

        response = client.get("/health")
        data = response.json()

        assert "status" in data
        assert "app_name" in data
        assert "version" in data
        assert "vector_db_ready" in data
        assert "llm_provider" in data
        assert data["status"] == "healthy"

    @patch("src.api.routes.get_vector_store")
    def test_health_when_vector_store_fails(self, mock_get_vs, client):
        """Test health check still returns 200 when vector store is unavailable."""
        mock_get_vs.side_effect = Exception("DB connection failed")

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["vector_db_ready"] is False


# ---------------------------------------------------------------------------
# Analyze Log (JSON) Endpoint Tests
# ---------------------------------------------------------------------------

class TestAnalyzeLogJsonEndpoint:
    """Tests for POST /api/v1/analyze-log."""

    @patch("src.api.routes.run_analysis")
    def test_analyze_log_returns_200(self, mock_run_analysis, client):
        """Test that valid log text returns HTTP 200."""
        mock_run_analysis.return_value = SAMPLE_REPORT

        response = client.post(
            "/api/v1/analyze-log",
            json={"log_text": SAMPLE_LOG_TEXT},
        )

        assert response.status_code == 200

    @patch("src.api.routes.run_analysis")
    def test_analyze_log_response_structure(self, mock_run_analysis, client):
        """Test that response contains expected fields."""
        mock_run_analysis.return_value = SAMPLE_REPORT

        response = client.post(
            "/api/v1/analyze-log",
            json={"log_text": SAMPLE_LOG_TEXT},
        )
        data = response.json()

        assert data["success"] is True
        assert "report" in data
        assert "analysis_time_seconds" in data
        assert data["report"]["error_type"] == "PostgreSQLConnectionPoolExhausted"

    @patch("src.api.routes.run_analysis")
    def test_analyze_log_report_contains_fix_steps(self, mock_run_analysis, client):
        """Test that the report contains fix steps."""
        mock_run_analysis.return_value = SAMPLE_REPORT

        response = client.post(
            "/api/v1/analyze-log",
            json={"log_text": SAMPLE_LOG_TEXT},
        )
        data = response.json()

        assert len(data["report"]["fix_steps"]) > 0
        step = data["report"]["fix_steps"][0]
        assert "description" in step
        assert "step_number" in step

    def test_analyze_log_rejects_empty_text(self, client):
        """Test that empty log_text returns HTTP 422."""
        response = client.post(
            "/api/v1/analyze-log",
            json={"log_text": ""},
        )

        assert response.status_code == 422

    def test_analyze_log_rejects_missing_field(self, client):
        """Test that missing log_text field returns HTTP 422."""
        response = client.post(
            "/api/v1/analyze-log",
            json={},
        )

        assert response.status_code == 422

    @patch("src.api.routes.run_analysis")
    def test_analyze_log_handles_runtime_error(self, mock_run_analysis, client):
        """Test that RuntimeError from pipeline returns HTTP 500."""
        mock_run_analysis.side_effect = RuntimeError("Pipeline failed")

        response = client.post(
            "/api/v1/analyze-log",
            json={"log_text": SAMPLE_LOG_TEXT},
        )

        assert response.status_code == 500

    @patch("src.api.routes.run_analysis")
    def test_analyze_log_handles_value_error(self, mock_run_analysis, client):
        """Test that ValueError from pipeline returns HTTP 422."""
        mock_run_analysis.side_effect = ValueError("Log is too short")

        response = client.post(
            "/api/v1/analyze-log",
            json={"log_text": SAMPLE_LOG_TEXT},
        )

        assert response.status_code == 422

    @patch("src.api.routes.run_analysis")
    def test_analyze_log_returns_analysis_time(self, mock_run_analysis, client):
        """Test that response includes analysis time measurement."""
        mock_run_analysis.return_value = SAMPLE_REPORT

        response = client.post(
            "/api/v1/analyze-log",
            json={"log_text": SAMPLE_LOG_TEXT},
        )
        data = response.json()

        assert isinstance(data["analysis_time_seconds"], float)
        assert data["analysis_time_seconds"] >= 0


# ---------------------------------------------------------------------------
# Analyze Log (File Upload) Endpoint Tests
# ---------------------------------------------------------------------------

class TestAnalyzeLogUploadEndpoint:
    """Tests for POST /api/v1/analyze-log/upload."""

    @patch("src.api.routes.run_analysis")
    def test_upload_log_file_returns_200(self, mock_run_analysis, client):
        """Test that valid log file upload returns HTTP 200."""
        mock_run_analysis.return_value = SAMPLE_REPORT

        log_content = SAMPLE_LOG_TEXT.encode("utf-8")
        response = client.post(
            "/api/v1/analyze-log/upload",
            files={"file": ("test.log", log_content, "text/plain")},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_upload_empty_file_returns_400(self, client):
        """Test that empty file upload returns HTTP 400."""
        response = client.post(
            "/api/v1/analyze-log/upload",
            files={"file": ("empty.log", b"", "text/plain")},
        )

        assert response.status_code == 400

    @patch("src.api.routes.run_analysis")
    def test_upload_txt_file_accepted(self, mock_run_analysis, client):
        """Test that .txt files are accepted."""
        mock_run_analysis.return_value = SAMPLE_REPORT

        response = client.post(
            "/api/v1/analyze-log/upload",
            files={"file": ("server.txt", SAMPLE_LOG_TEXT.encode(), "text/plain")},
        )

        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Knowledge Base Endpoints Tests
# ---------------------------------------------------------------------------

class TestKnowledgeBaseEndpoints:
    """Tests for KB stats and reload endpoints."""

    @patch("src.api.routes.get_vector_store")
    def test_kb_stats_returns_200(self, mock_get_vs, client):
        """Test that KB stats endpoint returns HTTP 200."""
        mock_vs = MagicMock()
        mock_vs.get_collection_stats.return_value = {
            "collection_name": "log_knowledge_base",
            "document_count": 42,
            "embedding_model": "all-MiniLM-L6-v2",
            "persistence_dir": "./data/chroma_db",
        }
        mock_get_vs.return_value = mock_vs

        response = client.get("/api/v1/kb/stats")

        assert response.status_code == 200
        data = response.json()
        assert data["document_count"] == 42
        assert "collection_name" in data

    @patch("src.api.routes.get_vector_store")
    def test_kb_reload_returns_success(self, mock_get_vs, client):
        """Test that KB reload endpoint returns success."""
        mock_vs = MagicMock()
        mock_vs.ingest_knowledge_base.return_value = 25
        mock_get_vs.return_value = mock_vs

        response = client.post("/api/v1/kb/reload")

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["chunks_ingested"] == 25

    @patch("src.api.routes.get_vector_store")
    def test_kb_stats_returns_503_on_failure(self, mock_get_vs, client):
        """Test that KB stats returns 503 when vector store is unavailable."""
        mock_get_vs.side_effect = Exception("ChromaDB connection failed")

        response = client.get("/api/v1/kb/stats")

        assert response.status_code == 503
