"""
src/agents/log_parser_agent.py — Log Parser Agent
===================================================
The first agent in the multi-agent pipeline.

Responsibilities:
- Accepts raw log text as input.
- Uses the LLM to extract structured information:
    * Error type and code
    * Affected service(s)
    * Severity level
    * Stack trace (if present)
    * Concise error summary
- Emits a structured ``ParsedLogContext`` object for downstream agents.
"""

import json
import logging
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output Schema
# ---------------------------------------------------------------------------

class ParsedLogContext(BaseModel):
    """
    Structured representation of a parsed log entry.

    Produced by the LogParserAgent and consumed by subsequent agents
    in the orchestration pipeline.
    """

    error_type: str = Field(description="Short error type, e.g. 'PostgreSQLConnectionPoolExhausted'")
    error_code: str = Field(default="N/A", description="Numeric or named error code if present")
    severity: str = Field(description="Severity level: CRITICAL, ERROR, WARNING, INFO")
    affected_services: list[str] = Field(
        default_factory=list,
        description="List of services or components affected by the error",
    )
    stack_trace: Optional[str] = Field(
        default=None, description="Extracted stack trace, if present in the log"
    )
    error_summary: str = Field(
        description="Concise one-paragraph human-readable summary of the error"
    )
    raw_log_snippet: str = Field(
        description="The most relevant 10-20 lines from the original log"
    )
    timestamp: Optional[str] = Field(
        default=None, description="Timestamp of the first relevant log entry"
    )


# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an expert Site Reliability Engineer (SRE) and log analysis specialist.
Your task is to parse raw application or server log text and extract structured information.

Analyse the provided log text and return a JSON object with EXACTLY the following fields:

{
  "error_type": "Short camelCase error type identifier",
  "error_code": "Numeric or named error code, or 'N/A' if not present",
  "severity": "One of: CRITICAL, ERROR, WARNING, INFO",
  "affected_services": ["list", "of", "affected", "services"],
  "stack_trace": "The full stack trace if present, or null",
  "error_summary": "A concise, technical one-paragraph summary of what went wrong",
  "raw_log_snippet": "The 10-20 most relevant lines from the log",
  "timestamp": "Timestamp of the first error, or null"
}

Rules:
- Return ONLY valid JSON, no markdown fences, no explanations outside the JSON.
- Be precise and technical in your descriptions.
- If the log contains multiple errors, focus on the most critical one.
- Infer affected services from service names, ports, process names mentioned in the log.
"""


# ---------------------------------------------------------------------------
# Agent Class
# ---------------------------------------------------------------------------

class LogParserAgent:
    """
    LLM-powered agent that parses raw log text into structured context.

    This agent forms the first step of the multi-agent pipeline. Its output
    is a ``ParsedLogContext`` object that is passed to the RAG search agent.

    Args:
        llm: A LangChain-compatible chat model instance.
    """

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def parse(self, raw_log: str) -> ParsedLogContext:
        """
        Parse raw log text and return structured context.

        Args:
            raw_log: The raw log content as a string (any format).

        Returns:
            ParsedLogContext: Structured extraction of the log's error context.

        Raises:
            ValueError: If the LLM response cannot be parsed as valid JSON.
            RuntimeError: If the LLM call fails after retries.
        """
        logger.info("LogParserAgent: Parsing %d characters of log text.", len(raw_log))

        # Truncate very long logs to avoid token limits (keep first 6000 chars)
        truncated_log = raw_log[:6000]
        if len(raw_log) > 6000:
            logger.warning(
                "Log truncated from %d to 6000 characters for LLM processing.", len(raw_log)
            )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Parse the following log and return structured JSON:\n\n```\n{truncated_log}\n```"
            ),
        ]

        try:
            response = self.llm.invoke(messages)
            raw_content: str = response.content.strip()

            # Strip markdown code fences if the LLM added them
            if raw_content.startswith("```"):
                raw_content = raw_content.split("```")[1]
                if raw_content.startswith("json"):
                    raw_content = raw_content[4:]
                raw_content = raw_content.strip()

            parsed_data = json.loads(raw_content)
            context = ParsedLogContext(**parsed_data)

            logger.info(
                "LogParserAgent: Successfully parsed log. "
                "Error type: '%s', Severity: '%s', Services: %s",
                context.error_type,
                context.severity,
                context.affected_services,
            )
            return context

        except json.JSONDecodeError as exc:
            logger.error(
                "LogParserAgent: Failed to parse LLM response as JSON. Response: %s",
                response.content[:500],
            )
            raise ValueError(
                f"LogParserAgent received invalid JSON from LLM: {exc}"
            ) from exc

        except Exception as exc:
            logger.error("LogParserAgent: Unexpected error during parsing: %s", exc)
            raise RuntimeError(f"LogParserAgent failed: {exc}") from exc
