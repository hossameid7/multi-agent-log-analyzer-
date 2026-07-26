"""
src/agents/fix_generator_agent.py — Fix Generator Agent
=========================================================
The third and final agent in the multi-agent pipeline.

Responsibilities:
- Receives parsed log context and RAG knowledge base results.
- Synthesises a structured, actionable incident response using the LLM.
- Outputs a ``IncidentAnalysisReport`` containing:
    * Root Cause Summary
    * Step-by-Step Fix Instructions
    * Executable Terminal/Bash Commands
    * Preventive Measures
    * Estimated Impact & Urgency
"""

import json
import logging
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.log_parser_agent import ParsedLogContext
from src.agents.rag_search_agent import RAGSearchOutput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output Schema
# ---------------------------------------------------------------------------

class FixStep(BaseModel):
    """A single step in the fix procedure."""

    step_number: int = Field(description="Step number (1-indexed)")
    description: str = Field(description="Human-readable description of this step")
    command: Optional[str] = Field(
        default=None,
        description="Shell/bash command to execute for this step, if applicable",
    )
    expected_outcome: Optional[str] = Field(
        default=None, description="What to expect after completing this step"
    )


class IncidentAnalysisReport(BaseModel):
    """
    Complete structured incident analysis and resolution report.

    This is the final output of the multi-agent pipeline, suitable for
    display in the API response, Telegram bot message, or dashboard.
    """

    # Identity
    incident_id: str = Field(description="Unique identifier for this incident analysis")
    error_type: str = Field(description="Error type identifier from log parsing")
    severity: str = Field(description="Severity level: CRITICAL, ERROR, WARNING, INFO")
    affected_services: list[str] = Field(description="List of affected services")

    # Analysis
    root_cause_summary: str = Field(
        description="Technical explanation of the root cause in 2-4 sentences"
    )
    confidence_level: str = Field(
        description="Analysis confidence: HIGH, MEDIUM, or LOW",
        default="MEDIUM",
    )

    # Resolution
    fix_steps: list[FixStep] = Field(
        description="Ordered list of steps to resolve the incident"
    )
    primary_command: Optional[str] = Field(
        default=None,
        description="Single most important terminal command to execute immediately",
    )

    # Prevention & Impact
    preventive_measures: list[str] = Field(
        default_factory=list,
        description="List of recommendations to prevent recurrence",
    )
    estimated_impact: str = Field(
        description="Brief description of the business/user impact of this incident"
    )
    urgency: str = Field(
        description="Response urgency: IMMEDIATE, HIGH, MEDIUM, LOW",
        default="HIGH",
    )

    # Meta
    rag_sources_used: list[str] = Field(
        default_factory=list,
        description="Knowledge base sources referenced in generating this analysis",
    )

    def to_markdown(self) -> str:
        """
        Render the incident report as a Markdown-formatted string.

        Suitable for display in Telegram messages, GitHub issues, or documentation.

        Returns:
            str: Formatted Markdown representation of the report.
        """
        severity_emoji = {
            "CRITICAL": "🔴",
            "ERROR": "🟠",
            "WARNING": "🟡",
            "INFO": "🔵",
        }.get(self.severity, "⚪")

        urgency_emoji = {
            "IMMEDIATE": "🚨",
            "HIGH": "⚠️",
            "MEDIUM": "📋",
            "LOW": "ℹ️",
        }.get(self.urgency, "📋")

        lines = [
            f"# {severity_emoji} Incident Analysis Report",
            f"**ID:** `{self.incident_id}`",
            f"**Error Type:** `{self.error_type}`",
            f"**Severity:** {severity_emoji} `{self.severity}`",
            f"**Urgency:** {urgency_emoji} `{self.urgency}`",
            f"**Affected Services:** {', '.join(f'`{s}`' for s in self.affected_services)}",
            f"**Confidence:** `{self.confidence_level}`",
            "",
            "---",
            "",
            "## 🔍 Root Cause Analysis",
            "",
            self.root_cause_summary,
            "",
            "---",
            "",
            "## 🛠️ Resolution Steps",
            "",
        ]

        for step in self.fix_steps:
            lines.append(f"### Step {step.step_number}: {step.description}")
            if step.command:
                lines.append("")
                lines.append("```bash")
                lines.append(step.command)
                lines.append("```")
            if step.expected_outcome:
                lines.append(f"✅ **Expected:** {step.expected_outcome}")
            lines.append("")

        if self.primary_command:
            lines += [
                "---",
                "",
                "## ⚡ Quick Fix Command",
                "",
                "```bash",
                self.primary_command,
                "```",
                "",
            ]

        if self.preventive_measures:
            lines += [
                "---",
                "",
                "## 🛡️ Preventive Measures",
                "",
            ]
            for measure in self.preventive_measures:
                lines.append(f"- {measure}")
            lines.append("")

        if self.rag_sources_used:
            lines += [
                "---",
                "",
                f"*📚 Sources consulted: {', '.join(self.rag_sources_used)}*",
            ]

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a Principal SRE (Site Reliability Engineer) and incident response expert.
Your task is to analyse a parsed log error and relevant knowledge base documentation,
then generate a comprehensive, actionable incident resolution report.

You MUST return a single valid JSON object with EXACTLY these fields:

{
  "incident_id": "INC-{YYYYMMDD}-{SHORT_HASH}",
  "error_type": "string from parsed context",
  "severity": "CRITICAL|ERROR|WARNING|INFO",
  "affected_services": ["list", "of", "services"],
  "root_cause_summary": "Technical 2-4 sentence root cause explanation",
  "confidence_level": "HIGH|MEDIUM|LOW",
  "fix_steps": [
    {
      "step_number": 1,
      "description": "What to do",
      "command": "bash command or null",
      "expected_outcome": "What you should see or null"
    }
  ],
  "primary_command": "Single most critical command or null",
  "preventive_measures": ["list", "of", "preventive", "recommendations"],
  "estimated_impact": "Brief business/user impact description",
  "urgency": "IMMEDIATE|HIGH|MEDIUM|LOW",
  "rag_sources_used": ["list", "of", "source", "file", "names"]
}

Rules:
- Return ONLY valid JSON, no markdown, no commentary outside JSON.
- Make fix_steps concrete and specific with real bash commands where applicable.
- Base your analysis on BOTH the parsed log context AND the knowledge base context.
- Set confidence_level based on how well the knowledge base matches the error.
- primary_command should be the single most critical command to run immediately.
- Ensure commands are correct for Linux/bash environments.
"""


# ---------------------------------------------------------------------------
# Agent Class
# ---------------------------------------------------------------------------

class FixGeneratorAgent:
    """
    LLM-powered agent that synthesises a complete incident resolution report.

    Combines the structured log parsing output and RAG search results to
    generate a comprehensive, actionable analysis with specific fix steps
    and terminal commands.

    Args:
        llm: A LangChain-compatible chat model instance.
    """

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def generate(
        self,
        log_context: ParsedLogContext,
        rag_output: RAGSearchOutput,
    ) -> IncidentAnalysisReport:
        """
        Generate a complete incident analysis and resolution report.

        Args:
            log_context: Structured output from the LogParserAgent.
            rag_output: Search results from the RAGSearchAgent.

        Returns:
            IncidentAnalysisReport: Fully structured incident report with fix steps.

        Raises:
            ValueError: If the LLM response cannot be parsed as valid JSON.
            RuntimeError: If the LLM call fails.
        """
        logger.info(
            "FixGeneratorAgent: Generating fix for '%s' with %d RAG sources.",
            log_context.error_type,
            rag_output.total_found,
        )

        user_message = self._build_user_message(log_context, rag_output)

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ]

        try:
            response = self.llm.invoke(messages)
            raw_content: str = response.content.strip()

            # Strip markdown code fences
            if raw_content.startswith("```"):
                raw_content = raw_content.split("```")[1]
                if raw_content.startswith("json"):
                    raw_content = raw_content[4:]
                raw_content = raw_content.strip()

            parsed_data = json.loads(raw_content)
            report = IncidentAnalysisReport(**parsed_data)

            logger.info(
                "FixGeneratorAgent: Report generated. "
                "Root cause confidence: %s, Urgency: %s, Steps: %d",
                report.confidence_level,
                report.urgency,
                len(report.fix_steps),
            )
            return report

        except json.JSONDecodeError as exc:
            logger.error(
                "FixGeneratorAgent: LLM returned invalid JSON: %.500s",
                response.content,
            )
            raise ValueError(
                f"FixGeneratorAgent received invalid JSON from LLM: {exc}"
            ) from exc

        except Exception as exc:
            logger.error("FixGeneratorAgent: Unexpected error: %s", exc)
            raise RuntimeError(f"FixGeneratorAgent failed: {exc}") from exc

    @staticmethod
    def _build_user_message(
        log_context: ParsedLogContext, rag_output: RAGSearchOutput
    ) -> str:
        """
        Construct the user message for the LLM including full context.

        Args:
            log_context: Parsed log data.
            rag_output: Retrieved knowledge base chunks.

        Returns:
            str: Formatted user message for the LLM.
        """
        sections = [
            "## PARSED LOG CONTEXT",
            f"Error Type: {log_context.error_type}",
            f"Error Code: {log_context.error_code}",
            f"Severity: {log_context.severity}",
            f"Affected Services: {', '.join(log_context.affected_services)}",
            f"Timestamp: {log_context.timestamp or 'N/A'}",
            "",
            f"Error Summary:\n{log_context.error_summary}",
            "",
        ]

        if log_context.stack_trace:
            sections += [
                f"Stack Trace:\n```\n{log_context.stack_trace[:1500]}\n```",
                "",
            ]

        sections += [
            f"Log Snippet:\n```\n{log_context.raw_log_snippet}\n```",
            "",
            "## KNOWLEDGE BASE CONTEXT",
            "",
            rag_output.context_text,
            "",
            "## TASK",
            "Generate the complete incident analysis and resolution JSON report.",
        ]

        return "\n".join(sections)
