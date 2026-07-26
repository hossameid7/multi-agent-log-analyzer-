"""
tests/test_agents.py — Agent Unit Tests
========================================
Unit tests for all three agents and the orchestrator.

Uses pytest with mocking to avoid LLM API calls during testing.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.agents.fix_generator_agent import (
    FixGeneratorAgent,
    FixStep,
    IncidentAnalysisReport,
)
from src.agents.log_parser_agent import LogParserAgent, ParsedLogContext
from src.agents.rag_search_agent import RAGSearchAgent, RAGSearchOutput, RAGSearchResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_PARSED_CONTEXT = ParsedLogContext(
    error_type="PostgreSQLConnectionPoolExhausted",
    error_code="FATAL",
    severity="CRITICAL",
    affected_services=["postgresql", "app-server", "order-service"],
    stack_trace="org.postgresql.util.PSQLException: FATAL: sorry, too many clients already",
    error_summary=(
        "PostgreSQL connection pool has been exhausted. All 100/100 connections "
        "are in use and new connections are being refused."
    ),
    raw_log_snippet=(
        "14:23:01 ERROR FATAL: sorry, too many clients already\n"
        "DETAIL: connection pool exhausted at 100/100 connections"
    ),
    timestamp="2024-01-15 14:23:01",
)

SAMPLE_RAG_RESULT = RAGSearchResult(
    document="Kill idle connections: SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle'",
    source="common_fixes.md",
    relevance_score=0.92,
    chunk_index=0,
)

SAMPLE_RAG_OUTPUT = RAGSearchOutput(
    query_used="PostgreSQL connection pool exhausted",
    results=[SAMPLE_RAG_RESULT],
    total_found=1,
)

SAMPLE_REPORT_DICT = {
    "incident_id": "INC-20240115-a1b2c3d4",
    "error_type": "PostgreSQLConnectionPoolExhausted",
    "severity": "CRITICAL",
    "affected_services": ["postgresql", "app-server"],
    "root_cause_summary": "PostgreSQL max_connections=100 has been reached due to connection leaks.",
    "confidence_level": "HIGH",
    "fix_steps": [
        {
            "step_number": 1,
            "description": "Kill idle connections",
            "command": "psql -U postgres -c \"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle';\"",
            "expected_outcome": "Idle connections terminated, pool freed",
        }
    ],
    "primary_command": "psql -U postgres -c \"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle';\"",
    "preventive_measures": ["Deploy PgBouncer", "Set connection pool limits"],
    "estimated_impact": "Complete service outage for all database-dependent endpoints",
    "urgency": "IMMEDIATE",
    "rag_sources_used": ["common_fixes.md"],
}


# ---------------------------------------------------------------------------
# LogParserAgent Tests
# ---------------------------------------------------------------------------

class TestLogParserAgent:
    """Tests for the LogParserAgent."""

    def _make_mock_llm(self, response_data: dict) -> MagicMock:
        """Create a mock LLM that returns a specific JSON response."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = json.dumps(response_data)
        mock_llm.invoke.return_value = mock_response
        return mock_llm

    def test_parse_returns_parsed_log_context(self):
        """Test that parse() returns a valid ParsedLogContext."""
        response_data = {
            "error_type": "PostgreSQLConnectionPoolExhausted",
            "error_code": "FATAL",
            "severity": "CRITICAL",
            "affected_services": ["postgresql"],
            "stack_trace": None,
            "error_summary": "Connection pool exhausted.",
            "raw_log_snippet": "FATAL: sorry, too many clients already",
            "timestamp": "2024-01-15 14:23:01",
        }
        mock_llm = self._make_mock_llm(response_data)
        agent = LogParserAgent(llm=mock_llm)

        result = agent.parse("2024-01-15 14:23:01 FATAL: sorry, too many clients already")

        assert isinstance(result, ParsedLogContext)
        assert result.error_type == "PostgreSQLConnectionPoolExhausted"
        assert result.severity == "CRITICAL"
        assert "postgresql" in result.affected_services
        mock_llm.invoke.assert_called_once()

    def test_parse_strips_markdown_fences(self):
        """Test that markdown code fences are stripped from LLM response."""
        response_data = {
            "error_type": "TestError",
            "error_code": "500",
            "severity": "ERROR",
            "affected_services": ["test-service"],
            "stack_trace": None,
            "error_summary": "Test error.",
            "raw_log_snippet": "ERROR: test",
            "timestamp": None,
        }
        mock_llm = MagicMock()
        mock_response = MagicMock()
        # Simulate LLM wrapping response in markdown fences
        mock_response.content = f"```json\n{json.dumps(response_data)}\n```"
        mock_llm.invoke.return_value = mock_response

        agent = LogParserAgent(llm=mock_llm)
        result = agent.parse("ERROR: test failure")

        assert result.error_type == "TestError"

    def test_parse_raises_value_error_on_invalid_json(self):
        """Test that ValueError is raised when LLM returns non-JSON."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "This is not JSON at all, just plain text."
        mock_llm.invoke.return_value = mock_response

        agent = LogParserAgent(llm=mock_llm)

        with pytest.raises(ValueError, match="invalid JSON"):
            agent.parse("ERROR: something went wrong")

    def test_parse_truncates_large_logs(self):
        """Test that logs over 6000 chars are truncated before sending to LLM."""
        response_data = {
            "error_type": "LargeLogTest",
            "error_code": "N/A",
            "severity": "ERROR",
            "affected_services": [],
            "stack_trace": None,
            "error_summary": "Test.",
            "raw_log_snippet": "ERROR",
            "timestamp": None,
        }
        mock_llm = self._make_mock_llm(response_data)
        agent = LogParserAgent(llm=mock_llm)

        large_log = "ERROR: something\n" * 500  # > 6000 chars
        agent.parse(large_log)

        call_args = mock_llm.invoke.call_args[0][0]
        human_message_content = call_args[1].content
        # The log in the message should be truncated
        assert len(human_message_content) < len(large_log) + 200

    def test_parse_empty_log_invokes_llm(self):
        """Test that even minimal log text is processed."""
        response_data = {
            "error_type": "UnknownError",
            "error_code": "N/A",
            "severity": "ERROR",
            "affected_services": [],
            "stack_trace": None,
            "error_summary": "Minimal log.",
            "raw_log_snippet": "error",
            "timestamp": None,
        }
        mock_llm = self._make_mock_llm(response_data)
        agent = LogParserAgent(llm=mock_llm)

        result = agent.parse("error occurred")
        assert isinstance(result, ParsedLogContext)


# ---------------------------------------------------------------------------
# RAGSearchAgent Tests
# ---------------------------------------------------------------------------

class TestRAGSearchAgent:
    """Tests for the RAGSearchAgent."""

    def _make_mock_vector_store(self, results: list[dict]) -> MagicMock:
        """Create a mock vector store that returns specified results."""
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = results
        return mock_store

    def test_search_returns_rag_output(self):
        """Test that search() returns a valid RAGSearchOutput."""
        mock_store = self._make_mock_vector_store([
            {"document": "Kill idle connections", "source": "common_fixes.md", "score": 0.9, "chunk_index": 0}
        ])
        agent = RAGSearchAgent(vector_store=mock_store)

        result = agent.search(SAMPLE_PARSED_CONTEXT)

        assert isinstance(result, RAGSearchOutput)
        assert result.total_found == 1
        assert result.results[0].relevance_score == 0.9
        assert result.results[0].source == "common_fixes.md"

    def test_search_returns_empty_when_no_results(self):
        """Test that search handles empty vector store gracefully."""
        mock_store = self._make_mock_vector_store([])
        agent = RAGSearchAgent(vector_store=mock_store)

        result = agent.search(SAMPLE_PARSED_CONTEXT)

        assert result.total_found == 0
        assert len(result.results) == 0
        assert "No relevant documentation" in result.context_text

    def test_search_sorts_by_relevance_descending(self):
        """Test that results are sorted by relevance score (highest first)."""
        mock_store = self._make_mock_vector_store([
            {"document": "Low relevance doc", "source": "a.md", "score": 0.3, "chunk_index": 0},
            {"document": "High relevance doc", "source": "b.md", "score": 0.95, "chunk_index": 0},
            {"document": "Medium relevance doc", "source": "c.md", "score": 0.6, "chunk_index": 0},
        ])
        agent = RAGSearchAgent(vector_store=mock_store)

        result = agent.search(SAMPLE_PARSED_CONTEXT)

        scores = [r.relevance_score for r in result.results]
        assert scores == sorted(scores, reverse=True)
        assert result.results[0].source == "b.md"

    def test_context_text_includes_all_documents(self):
        """Test that context_text concatenates all retrieved documents."""
        mock_store = self._make_mock_vector_store([
            {"document": "Doc A content", "source": "a.md", "score": 0.8, "chunk_index": 0},
            {"document": "Doc B content", "source": "b.md", "score": 0.7, "chunk_index": 1},
        ])
        agent = RAGSearchAgent(vector_store=mock_store)
        result = agent.search(SAMPLE_PARSED_CONTEXT)

        assert "Doc A content" in result.context_text
        assert "Doc B content" in result.context_text

    def test_build_query_includes_error_type(self):
        """Test that the search query includes the error type."""
        mock_store = self._make_mock_vector_store([])
        agent = RAGSearchAgent(vector_store=mock_store)
        agent.search(SAMPLE_PARSED_CONTEXT)

        call_args = mock_store.similarity_search.call_args
        query = call_args[1]["query"] if "query" in call_args[1] else call_args[0][0]
        assert "PostgreSQLConnectionPoolExhausted" in query


# ---------------------------------------------------------------------------
# FixGeneratorAgent Tests
# ---------------------------------------------------------------------------

class TestFixGeneratorAgent:
    """Tests for the FixGeneratorAgent."""

    def _make_mock_llm(self, response_data: dict) -> MagicMock:
        """Create a mock LLM that returns a specific JSON response."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = json.dumps(response_data)
        mock_llm.invoke.return_value = mock_response
        return mock_llm

    def test_generate_returns_incident_report(self):
        """Test that generate() returns a valid IncidentAnalysisReport."""
        mock_llm = self._make_mock_llm(SAMPLE_REPORT_DICT)
        agent = FixGeneratorAgent(llm=mock_llm)

        result = agent.generate(SAMPLE_PARSED_CONTEXT, SAMPLE_RAG_OUTPUT)

        assert isinstance(result, IncidentAnalysisReport)
        assert result.error_type == "PostgreSQLConnectionPoolExhausted"
        assert result.urgency == "IMMEDIATE"
        assert len(result.fix_steps) == 1

    def test_generate_fix_steps_are_valid(self):
        """Test that fix steps have valid structure."""
        mock_llm = self._make_mock_llm(SAMPLE_REPORT_DICT)
        agent = FixGeneratorAgent(llm=mock_llm)

        result = agent.generate(SAMPLE_PARSED_CONTEXT, SAMPLE_RAG_OUTPUT)

        for step in result.fix_steps:
            assert isinstance(step, FixStep)
            assert step.step_number >= 1
            assert len(step.description) > 0

    def test_generate_raises_on_invalid_json(self):
        """Test that ValueError is raised for invalid JSON response."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Not valid JSON"
        mock_llm.invoke.return_value = mock_response

        agent = FixGeneratorAgent(llm=mock_llm)

        with pytest.raises(ValueError, match="invalid JSON"):
            agent.generate(SAMPLE_PARSED_CONTEXT, SAMPLE_RAG_OUTPUT)

    def test_report_to_markdown_contains_key_sections(self):
        """Test that the Markdown output contains all key sections."""
        mock_llm = self._make_mock_llm(SAMPLE_REPORT_DICT)
        agent = FixGeneratorAgent(llm=mock_llm)
        result = agent.generate(SAMPLE_PARSED_CONTEXT, SAMPLE_RAG_OUTPUT)

        markdown = result.to_markdown()

        assert "Root Cause" in markdown
        assert "Resolution Steps" in markdown
        assert result.error_type in markdown
        assert result.urgency in markdown

    def test_report_to_markdown_includes_commands(self):
        """Test that Markdown output includes bash commands."""
        mock_llm = self._make_mock_llm(SAMPLE_REPORT_DICT)
        agent = FixGeneratorAgent(llm=mock_llm)
        result = agent.generate(SAMPLE_PARSED_CONTEXT, SAMPLE_RAG_OUTPUT)

        markdown = result.to_markdown()
        assert "```bash" in markdown


# ---------------------------------------------------------------------------
# Orchestrator Integration Tests
# ---------------------------------------------------------------------------

class TestOrchestrator:
    """Integration tests for the LangGraph orchestrator."""

    @patch("src.agents.orchestrator.create_llm")
    @patch("src.agents.orchestrator.get_vector_store")
    def test_run_analysis_returns_report(self, mock_get_vs, mock_create_llm):
        """Test that run_analysis() returns an IncidentAnalysisReport."""
        from src.agents.orchestrator import run_analysis

        # Mock LLM
        mock_llm = MagicMock()

        # Parser response
        parser_response = MagicMock()
        parser_response.content = json.dumps({
            "error_type": "TestError",
            "error_code": "500",
            "severity": "ERROR",
            "affected_services": ["test-service"],
            "stack_trace": None,
            "error_summary": "Test error occurred.",
            "raw_log_snippet": "ERROR: test",
            "timestamp": None,
        })

        # Fix generator response
        fix_response = MagicMock()
        fix_response.content = json.dumps(SAMPLE_REPORT_DICT)

        mock_llm.invoke.side_effect = [parser_response, fix_response]
        mock_create_llm.return_value = mock_llm

        # Mock vector store
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = []
        mock_get_vs.return_value = mock_vs

        result = run_analysis("2024-01-15 14:23 ERROR: test error")

        assert isinstance(result, IncidentAnalysisReport)
        assert result.error_type == "PostgreSQLConnectionPoolExhausted"

    def test_run_analysis_raises_on_empty_log(self):
        """Test that empty log raises ValueError."""
        from src.agents.orchestrator import run_analysis

        with pytest.raises(ValueError, match="cannot be empty"):
            run_analysis("")

    def test_run_analysis_raises_on_whitespace_log(self):
        """Test that whitespace-only log raises ValueError."""
        from src.agents.orchestrator import run_analysis

        with pytest.raises(ValueError, match="cannot be empty"):
            run_analysis("   \n\t  ")
