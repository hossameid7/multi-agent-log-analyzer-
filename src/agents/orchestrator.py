"""
src/agents/orchestrator.py — LangGraph Multi-Agent Orchestrator
================================================================
Wires the three agents into a sequential LangGraph StateGraph pipeline:

    LogParserAgent → RAGSearchAgent → FixGeneratorAgent

The orchestrator manages shared state across all nodes using a typed
``AgentState`` TypedDict, ensuring type safety and clean data flow.

Usage::

    from src.agents.orchestrator import create_graph, run_analysis

    report = run_analysis(raw_log="2024-01-15 ERROR ...")
"""

import logging
import uuid
from typing import Any, Optional, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, StateGraph

from src.agents.fix_generator_agent import FixGeneratorAgent, IncidentAnalysisReport
from src.agents.log_parser_agent import LogParserAgent, ParsedLogContext
from src.agents.rag_search_agent import RAGSearchAgent, RAGSearchOutput
from src.services.llm_factory import create_llm
from src.services.vector_store import VectorStoreService, get_vector_store

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared State Definition
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    """
    Shared state dictionary passed between LangGraph nodes.

    Each node reads from and writes to this state. The graph guarantees
    that state is forwarded between nodes automatically.

    Attributes:
        raw_log: The original log text provided by the user.
        parsed_context: Output from the LogParserAgent.
        rag_output: Output from the RAGSearchAgent.
        final_report: Output from the FixGeneratorAgent.
        error: Error message if any node fails.
        run_id: Unique identifier for this analysis run.
    """

    raw_log: str
    parsed_context: Optional[ParsedLogContext]
    rag_output: Optional[RAGSearchOutput]
    final_report: Optional[IncidentAnalysisReport]
    error: Optional[str]
    run_id: str


# ---------------------------------------------------------------------------
# Node Functions
# ---------------------------------------------------------------------------

def _make_parse_node(agent: LogParserAgent):
    """
    Create a LangGraph node function for the LogParserAgent.

    Args:
        agent: Initialised LogParserAgent instance.

    Returns:
        Callable: Node function compatible with LangGraph.
    """

    def parse_log_node(state: AgentState) -> AgentState:
        """Parse raw log text and extract structured context."""
        logger.info("[Node: parse_log] run_id=%s", state.get("run_id"))
        try:
            parsed = agent.parse(state["raw_log"])
            return {**state, "parsed_context": parsed}
        except Exception as exc:
            logger.error("[Node: parse_log] Failed: %s", exc)
            return {**state, "error": f"Log parsing failed: {exc}"}

    return parse_log_node


def _make_rag_node(agent: RAGSearchAgent):
    """
    Create a LangGraph node function for the RAGSearchAgent.

    Args:
        agent: Initialised RAGSearchAgent instance.

    Returns:
        Callable: Node function compatible with LangGraph.
    """

    def rag_search_node(state: AgentState) -> AgentState:
        """Perform RAG similarity search using parsed log context."""
        logger.info("[Node: rag_search] run_id=%s", state.get("run_id"))

        if state.get("error"):
            logger.warning("[Node: rag_search] Skipping due to upstream error.")
            return state

        try:
            rag_output = agent.search(state["parsed_context"])
            return {**state, "rag_output": rag_output}
        except Exception as exc:
            logger.error("[Node: rag_search] Failed: %s", exc)
            # Non-fatal: continue without RAG context
            from src.agents.rag_search_agent import RAGSearchOutput
            empty_output = RAGSearchOutput(
                query_used="RAG search failed",
                results=[],
                total_found=0,
            )
            return {**state, "rag_output": empty_output}

    return rag_search_node


def _make_fix_node(agent: FixGeneratorAgent):
    """
    Create a LangGraph node function for the FixGeneratorAgent.

    Args:
        agent: Initialised FixGeneratorAgent instance.

    Returns:
        Callable: Node function compatible with LangGraph.
    """

    def generate_fix_node(state: AgentState) -> AgentState:
        """Generate the final incident analysis report."""
        logger.info("[Node: generate_fix] run_id=%s", state.get("run_id"))

        if state.get("error"):
            logger.warning("[Node: generate_fix] Skipping due to upstream error.")
            return state

        try:
            report = agent.generate(state["parsed_context"], state["rag_output"])
            return {**state, "final_report": report}
        except Exception as exc:
            logger.error("[Node: generate_fix] Failed: %s", exc)
            return {**state, "error": f"Fix generation failed: {exc}"}

    return generate_fix_node


# ---------------------------------------------------------------------------
# Graph Factory
# ---------------------------------------------------------------------------

def create_graph(
    llm: Optional[BaseChatModel] = None,
    vector_store: Optional[VectorStoreService] = None,
) -> Any:
    """
    Build and compile the LangGraph StateGraph for the multi-agent pipeline.

    The graph connects three nodes sequentially:
        ``parse_log`` → ``rag_search`` → ``generate_fix`` → END

    Args:
        llm: Optional pre-initialised LLM. If None, uses the factory.
        vector_store: Optional pre-initialised VectorStoreService.

    Returns:
        CompiledGraph: A compiled LangGraph graph ready for invocation.
    """
    # Initialise dependencies
    model = llm or create_llm()
    store = vector_store or get_vector_store()

    # Instantiate agents
    parser_agent = LogParserAgent(llm=model)
    rag_agent = RAGSearchAgent(vector_store=store)
    fix_agent = FixGeneratorAgent(llm=model)

    # Build graph
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("parse_log", _make_parse_node(parser_agent))
    graph.add_node("rag_search", _make_rag_node(rag_agent))
    graph.add_node("generate_fix", _make_fix_node(fix_agent))

    # Define edges (sequential pipeline)
    graph.set_entry_point("parse_log")
    graph.add_edge("parse_log", "rag_search")
    graph.add_edge("rag_search", "generate_fix")
    graph.add_edge("generate_fix", END)

    compiled = graph.compile()
    logger.info("LangGraph pipeline compiled: parse_log → rag_search → generate_fix → END")
    return compiled


# ---------------------------------------------------------------------------
# Convenience Runner
# ---------------------------------------------------------------------------

def run_analysis(
    raw_log: str,
    llm: Optional[BaseChatModel] = None,
    vector_store: Optional[VectorStoreService] = None,
) -> IncidentAnalysisReport:
    """
    Run the complete multi-agent analysis pipeline on raw log text.

    This is the primary entry point for the orchestration layer.
    It compiles the graph, injects the initial state, and returns
    the final ``IncidentAnalysisReport``.

    Args:
        raw_log: Raw log text to analyze (any format accepted).
        llm: Optional pre-initialised LLM. If None, uses the factory.
        vector_store: Optional pre-initialised VectorStoreService.

    Returns:
        IncidentAnalysisReport: The complete incident analysis with fix steps.

    Raises:
        RuntimeError: If the graph execution fails and no report is produced.
        ValueError: If the input log text is empty.
    """
    if not raw_log or not raw_log.strip():
        raise ValueError("raw_log cannot be empty.")

    run_id = str(uuid.uuid4())[:8]
    logger.info("Starting multi-agent analysis pipeline. run_id=%s", run_id)

    graph = create_graph(llm=llm, vector_store=vector_store)

    initial_state: AgentState = {
        "raw_log": raw_log.strip(),
        "parsed_context": None,
        "rag_output": None,
        "final_report": None,
        "error": None,
        "run_id": run_id,
    }

    final_state: AgentState = graph.invoke(initial_state)

    if final_state.get("error"):
        error_msg = final_state["error"]
        logger.error("Pipeline failed for run_id=%s: %s", run_id, error_msg)
        raise RuntimeError(f"Analysis pipeline failed: {error_msg}")

    report = final_state.get("final_report")
    if report is None:
        raise RuntimeError(
            f"Pipeline completed but no report was produced for run_id={run_id}. "
            "Check logs for details."
        )

    logger.info(
        "Pipeline complete. run_id=%s | error_type=%s | urgency=%s | steps=%d",
        run_id,
        report.error_type,
        report.urgency,
        len(report.fix_steps),
    )
    return report
