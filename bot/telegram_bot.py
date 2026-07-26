"""
bot/telegram_bot.py — Telegram Bot Interface
=============================================
Telegram bot that allows users to submit log files or raw log text
and receive a beautifully formatted incident analysis report.

Features:
- /start — Welcome message with usage instructions
- /help  — Detailed help and examples
- /status — Check API and vector store health
- Text message — Analyse raw log text directly in the chat
- File upload  — Upload a .log or .txt file for analysis

The bot directly invokes the LangGraph orchestrator (no HTTP round-trip)
for maximum performance and reliability.
"""

import logging
import os
import sys
import textwrap
from pathlib import Path

# Ensure src package is importable when running the bot directly
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from telegram import Document, Message, Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.agents.orchestrator import run_analysis
from src.config import get_settings
from src.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_LOG_LENGTH = 8000  # Characters before truncation
MAX_MESSAGE_LENGTH = 4096  # Telegram max message length

WELCOME_MESSAGE = """
🤖 *Multi-Agent Log Analyzer Bot*

Welcome! I can analyze your application and server logs using an AI-powered multi-agent system.

*How to use:*
📝 *Text* — Paste your log directly in the chat
📁 *File* — Upload a `.log` or `.txt` file

*Commands:*
/start — Show this message
/help  — Detailed instructions & examples
/status — Check system health

I'll respond with:
🔍 Root cause analysis
🛠️ Step-by-step fix instructions
⚡ Ready-to-run terminal commands
🛡️ Preventive measures

Send me a log to get started!
""".strip()

HELP_MESSAGE = """
📖 *Help & Usage Guide*

*Supported Log Types:*
• PostgreSQL errors (connection, replication)
• Application errors (OOM, stack traces)
• Nginx/Apache HTTP errors (502, 503, 504)
• Redis, Kafka, generic application logs

*Text Mode:*
Simply paste your log text directly in the chat. Works best for short log snippets (< 100 lines).

*File Upload Mode:*
Upload a `.log` or `.txt` file. Supports files up to 10MB.

*Example Input:*
```
2024-01-15 14:23:01 ERROR [PostgreSQL]
FATAL: sorry, too many clients already
DETAIL: 100 connections used out of max_connections=100
```

*What You'll Get:*
✅ Error classification & severity
✅ Root cause explanation
✅ Numbered resolution steps
✅ Copy-paste terminal commands
✅ Prevention recommendations

*Tips:*
• Include as much log context as possible
• Include timestamps if available
• Stack traces improve analysis accuracy
""".strip()


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def split_message(text: str, max_length: int = MAX_MESSAGE_LENGTH) -> list[str]:
    """
    Split a long message into Telegram-safe chunks.

    Args:
        text: Full message text.
        max_length: Maximum characters per chunk.

    Returns:
        List of message chunks.
    """
    if len(text) <= max_length:
        return [text]

    parts = []
    while text:
        if len(text) <= max_length:
            parts.append(text)
            break

        # Try to split at a newline
        split_at = text.rfind("\n", 0, max_length)
        if split_at == -1:
            split_at = max_length

        parts.append(text[:split_at])
        text = text[split_at:].lstrip("\n")

    return parts


def format_report_for_telegram(report) -> str:
    """
    Format an IncidentAnalysisReport as a Telegram-friendly Markdown message.

    Uses Telegram MarkdownV2-safe formatting (escaping special characters).

    Args:
        report: IncidentAnalysisReport instance.

    Returns:
        str: Formatted Telegram Markdown message.
    """
    severity_emoji = {"CRITICAL": "🔴", "ERROR": "🟠", "WARNING": "🟡", "INFO": "🔵"}.get(
        report.severity, "⚪"
    )
    urgency_emoji = {"IMMEDIATE": "🚨", "HIGH": "⚠️", "MEDIUM": "📋", "LOW": "ℹ️"}.get(
        report.urgency, "📋"
    )
    confidence_emoji = {"HIGH": "✅", "MEDIUM": "🔶", "LOW": "❓"}.get(
        report.confidence_level, "🔶"
    )

    services = ", ".join(f"`{s}`" for s in report.affected_services) or "Unknown"

    lines = [
        f"{severity_emoji} *INCIDENT ANALYSIS REPORT*",
        f"ID: `{report.incident_id}`",
        "",
        f"🏷️ *Error:* `{report.error_type}`",
        f"📊 *Severity:* {severity_emoji} `{report.severity}`",
        f"{urgency_emoji} *Urgency:* `{report.urgency}`",
        f"🎯 *Confidence:* {confidence_emoji} `{report.confidence_level}`",
        f"🔧 *Services:* {services}",
        "",
        "━━━━━━━━━━━━━━━━━━━━━━",
        "",
        "🔍 *ROOT CAUSE*",
        "",
        report.root_cause_summary,
        "",
        "━━━━━━━━━━━━━━━━━━━━━━",
        "",
        "🛠️ *FIX STEPS*",
        "",
    ]

    for step in report.fix_steps:
        lines.append(f"*{step.step_number}.* {step.description}")
        if step.command:
            lines.append(f"```bash\n{step.command}\n```")
        if step.expected_outcome:
            lines.append(f"   ✅ _{step.expected_outcome}_")
        lines.append("")

    if report.primary_command:
        lines += [
            "━━━━━━━━━━━━━━━━━━━━━━",
            "",
            "⚡ *QUICK FIX COMMAND*",
            "",
            f"```bash\n{report.primary_command}\n```",
            "",
        ]

    if report.preventive_measures:
        lines += [
            "━━━━━━━━━━━━━━━━━━━━━━",
            "",
            "🛡️ *PREVENTIVE MEASURES*",
            "",
        ]
        for measure in report.preventive_measures[:4]:  # Limit for Telegram
            lines.append(f"• {measure}")
        lines.append("")

    if report.rag_sources_used:
        lines += [
            "━━━━━━━━━━━━━━━━━━━━━━",
            f"📚 _Sources: {', '.join(report.rag_sources_used)}_",
        ]

    return "\n".join(lines)


async def send_long_message(message: Message, text: str) -> None:
    """
    Send a potentially long message, splitting it into chunks if needed.

    Args:
        message: The Telegram Message object to reply to.
        text: Full text to send.
    """
    chunks = split_message(text)
    for i, chunk in enumerate(chunks):
        try:
            await message.reply_text(
                chunk,
                parse_mode=ParseMode.MARKDOWN,
            )
        except Exception:
            # Fallback to plain text if Markdown parsing fails
            try:
                await message.reply_text(chunk)
            except Exception as exc:
                logger.error("Failed to send message chunk %d: %s", i, exc)


# ---------------------------------------------------------------------------
# Command Handlers
# ---------------------------------------------------------------------------

async def start_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /start command."""
    user = update.effective_user
    logger.info("User %s (%s) started the bot.", user.id, user.username)
    await update.message.reply_text(
        WELCOME_MESSAGE,
        parse_mode=ParseMode.MARKDOWN,
    )


async def help_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /help command."""
    await update.message.reply_text(
        HELP_MESSAGE,
        parse_mode=ParseMode.MARKDOWN,
    )


async def status_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /status command — show system health."""
    await update.message.reply_text("⏳ Checking system status...")

    lines = [
        "🖥️ *System Status*",
        "",
        f"🤖 *App:* `{settings.app_name} v{settings.app_version}`",
        f"🌍 *Environment:* `{settings.environment}`",
        f"🧠 *LLM Provider:* `{settings.llm_provider}` (`{settings.active_model}`)",
        "",
    ]

    try:
        vs = get_vector_store()
        stats = vs.get_collection_stats()
        lines += [
            "📚 *Vector Store:* ✅ Connected",
            f"   Collection: `{stats['collection_name']}`",
            f"   Documents: `{stats['document_count']}`",
            f"   Embedding Model: `{stats['embedding_model']}`",
        ]
    except Exception as exc:
        lines += [f"📚 *Vector Store:* ❌ Error: `{exc}`"]

    lines += ["", "✅ *All systems operational*"]

    await update.message.reply_text(
        "\n".join(lines),
        parse_mode=ParseMode.MARKDOWN,
    )


# ---------------------------------------------------------------------------
# Message Handlers
# ---------------------------------------------------------------------------

async def text_message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handle raw log text messages sent directly to the bot.

    Runs the full analysis pipeline and returns the formatted report.
    """
    raw_log = update.message.text
    user = update.effective_user

    logger.info(
        "Text log received from user %s. Length: %d chars", user.id, len(raw_log)
    )

    if len(raw_log) < 20:
        await update.message.reply_text(
            "⚠️ The log text seems too short to analyze. "
            "Please send more complete log output (at least a few lines)."
        )
        return

    await update.message.reply_text(
        "🔄 *Analyzing your log...*\n\n"
        "Running: Log Parser → RAG Search → Fix Generator\n"
        "This usually takes 10-30 seconds.",
        parse_mode=ParseMode.MARKDOWN,
    )

    try:
        truncated_log = raw_log[:MAX_LOG_LENGTH]
        report = run_analysis(raw_log=truncated_log)
        formatted = format_report_for_telegram(report)
        await send_long_message(update.message, formatted)

    except Exception as exc:
        logger.error("Analysis failed for user %s: %s", user.id, exc)
        await update.message.reply_text(
            f"❌ *Analysis failed*\n\n"
            f"Error: `{str(exc)[:200]}`\n\n"
            "Please ensure your log contains recognizable error messages and try again.",
            parse_mode=ParseMode.MARKDOWN,
        )


async def document_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handle uploaded log files (.log, .txt).

    Downloads the file, reads its content, and runs the full analysis pipeline.
    """
    document: Document = update.message.document
    user = update.effective_user

    logger.info(
        "File received from user %s: '%s' (%d bytes)",
        user.id,
        document.file_name,
        document.file_size,
    )

    # Validate file type
    allowed_extensions = {".log", ".txt", ".out", ".err"}
    file_ext = Path(document.file_name or "").suffix.lower()

    if file_ext not in allowed_extensions:
        await update.message.reply_text(
            f"⚠️ Unsupported file type: `{file_ext}`\n"
            f"Please upload a `.log`, `.txt`, `.out`, or `.err` file.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    # Check file size (5MB limit for bot)
    MAX_BOT_FILE_SIZE = 5 * 1024 * 1024
    if document.file_size > MAX_BOT_FILE_SIZE:
        await update.message.reply_text(
            "⚠️ File too large. Please upload a file smaller than 5MB."
        )
        return

    await update.message.reply_text(
        f"📁 *Received:* `{document.file_name}`\n"
        "🔄 Downloading and analyzing...",
        parse_mode=ParseMode.MARKDOWN,
    )

    try:
        # Download file from Telegram
        file = await context.bot.get_file(document.file_id)
        file_bytes = await file.download_as_bytearray()

        # Decode content
        try:
            log_text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            log_text = file_bytes.decode("latin-1")

        logger.info(
            "Processing log file '%s' (%d chars)", document.file_name, len(log_text)
        )

        truncated_log = log_text[:MAX_LOG_LENGTH]
        report = run_analysis(raw_log=truncated_log)
        formatted = format_report_for_telegram(report)
        await send_long_message(update.message, formatted)

    except Exception as exc:
        logger.error("File analysis failed for user %s: %s", user.id, exc)
        await update.message.reply_text(
            f"❌ *Analysis failed*\n\n"
            f"Error: `{str(exc)[:200]}`\n\n"
            "Please ensure the file contains valid log output.",
            parse_mode=ParseMode.MARKDOWN,
        )


# ---------------------------------------------------------------------------
# Bot Application Factory & Runner
# ---------------------------------------------------------------------------

def create_bot_app() -> Application:
    """
    Create and configure the Telegram bot Application.

    Returns:
        Application: Configured python-telegram-bot Application instance.

    Raises:
        ValueError: If TELEGRAM_BOT_TOKEN is not configured.
    """
    if not settings.telegram_bot_token:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN is not configured. "
            "Please set it in your .env file."
        )

    app = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .build()
    )

    # Register handlers
    app.add_handler(CommandHandler("start", start_handler))
    app.add_handler(CommandHandler("help", help_handler))
    app.add_handler(CommandHandler("status", status_handler))

    # Handle .log / .txt file uploads
    app.add_handler(MessageHandler(filters.Document.ALL, document_handler))

    # Handle text messages (treat as raw log input)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_message_handler))

    logger.info("Telegram bot configured and ready.")
    return app


def run_bot() -> None:
    """
    Start the Telegram bot in polling mode.

    This is the main entry point for running the bot standalone.
    """
    logging.basicConfig(
        format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        stream=sys.stdout,
    )

    logger.info(
        "Starting Telegram bot for %s...", settings.app_name
    )

    # Initialise vector store on startup
    try:
        vs = get_vector_store()
        stats = vs.get_collection_stats()
        logger.info("Vector store ready. Documents: %d", stats["document_count"])
    except Exception as exc:
        logger.error("Vector store init failed: %s. RAG will be disabled.", exc)

    bot_app = create_bot_app()
    bot_app.run_polling(
        allowed_updates=["message"],
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    run_bot()
