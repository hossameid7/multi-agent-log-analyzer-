"""
src/agents/rag_search_agent.py — RAG Search Agent
===================================================
The second agent in the multi-agent pipeline.

Responsibilities:
- Receives the parsed log context from the LogParserAgent.
- Constructs a semantically rich search query from the extracted error details.
- Queries the ChromaDB vector store for relevant documentation or past fixes.
- Returns a curated list of knowledge base matches for the FixGeneratorAgent.
"""

import logging
from typing import Optional

from pydantic import BaseModel, Field

from src.agents.log_parser_agent import ParsedLogContext
from src.services.vector_store import VectorStoreService, get_vector_store

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output Schema
# ---------------------------------------------------------------------------

class RAGSearchResult(BaseModel):
    """
    A single knowledge base result returned by the RAG search.

    Attributes:
        document: The matching text chunk from the knowledge base.
        source: The source Markdown file name.
        relevance_score: Cosine similarity score (0.0–1.0, higher = more relevant).
        chunk_index: Position of this chunk within the source document.
    """

    document: str = Field(description="Matching knowledge base text chunk")
    source: str = Field(description="Source document file name")
    relevance_score: float = Field(description="Relevance score between 0 and 1")
    chunk_index: int = Field(default=0, description="Chunk index within the source file")


class RAGSearchOutput(BaseModel):
    """
    Complete output of the RAG search agent.

    Attributes:
        query_used: The search query sent to the vector store.
        results: Ordered list of knowledge base matches (best match first).
        total_found: Total number of results returned.
    """

    query_used: str = Field(description="Search query sent to vector store")
    results: list[RAGSearchResult] = Field(
        default_factory=list, description="Retrieved knowledge base chunks"
    )
    total_found: int = Field(default=0, description="Number of results found")

    @property
    def context_text(self) -> str:
        """
        Concatenate all retrieved documents into a single context string
        for use by the FixGeneratorAgent.

        Returns:
            str: Formatted context from all RAG results.
        """
        if not self.results:
            return "No relevant documentation found in the knowledge base."

        parts = []
        for i, result in enumerate(self.results, 1):
            parts.append(
                f"[Source {i}: {result.source} | Relevance: {result.relevance_score:.2%}]\n"
                f"{result.document}"
            )
        return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# Agent Class
# ---------------------------------------------------------------------------

class RAGSearchAgent:
    """
    Agent that retrieves relevant knowledge from the vector database.

    Uses the parsed log context to construct a targeted search query
    and retrieves the most semantically similar documentation chunks
    from the ChromaDB knowledge base.

    Args:
        vector_store: VectorStoreService instance. Defaults to global singleton.
        top_k: Number of results to retrieve. Defaults to configured value.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStoreService] = None,
        top_k: Optional[int] = None,
    ) -> None:
        self._vector_store = vector_store
        self._top_k = top_k

    @property
    def vector_store(self) -> VectorStoreService:
        """Lazily obtain the vector store singleton."""
        if self._vector_store is None:
            self._vector_store = get_vector_store()
        return self._vector_store

    def search(self, log_context: ParsedLogContext) -> RAGSearchOutput:
        """
        Perform RAG similarity search based on parsed log context.

        Constructs a rich search query combining the error type, summary,
        affected services, and stack trace (if present), then queries the
        vector store for the top-K most relevant knowledge base chunks.

        Args:
            log_context: Structured output from the LogParserAgent.

        Returns:
            RAGSearchOutput: Query used and ordered list of matching documents.
        """
        query = self._build_query(log_context)
        logger.info(
            "RAGSearchAgent: Searching vector store with query (truncated): '%.100s...'", query
        )

        raw_results = self.vector_store.similarity_search(
            query=query, top_k=self._top_k
        )

        results = [
            RAGSearchResult(
                document=r["document"],
                source=r["source"],
                relevance_score=r["score"],
                chunk_index=r["chunk_index"],
            )
            for r in raw_results
        ]

        # Sort by relevance descending
        results.sort(key=lambda x: x.relevance_score, reverse=True)

        output = RAGSearchOutput(
            query_used=query,
            results=results,
            total_found=len(results),
        )

        logger.info(
            "RAGSearchAgent: Found %d relevant documents. Best match: '%s' (score=%.3f)",
            output.total_found,
            results[0].source if results else "none",
            results[0].relevance_score if results else 0.0,
        )

        return output

    @staticmethod
    def _build_query(ctx: ParsedLogContext) -> str:
        """
        Build a rich natural-language search query from parsed log context.

        Combines the error type, summary, and key metadata fields to maximise
        retrieval accuracy through dense vector matching.

        Args:
            ctx: The parsed log context.

        Returns:
            str: A natural-language search query string.
        """
        parts = [
            f"Error type: {ctx.error_type}",
            f"Severity: {ctx.severity}",
        ]

        if ctx.affected_services:
            parts.append(f"Affected services: {', '.join(ctx.affected_services)}")

        if ctx.error_code and ctx.error_code != "N/A":
            parts.append(f"Error code: {ctx.error_code}")

        parts.append(f"Description: {ctx.error_summary}")

        if ctx.stack_trace:
            # Include first 400 chars of stack trace for additional signal
            parts.append(f"Stack trace excerpt: {ctx.stack_trace[:400]}")

        return "\n".join(parts)
