"""
Multi-Agent Log Analyzer — Application Configuration
=====================================================
Centralized settings management using Pydantic BaseSettings.
All values are loaded from environment variables / .env file.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application-wide configuration loaded from environment variables.

    Supports two LLM providers:
    - ``openai``: Uses the OpenAI API (requires OPENAI_API_KEY).
    - ``ollama``: Uses a locally running Ollama server (requires OLLAMA_BASE_URL).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -------------------------------------------------------------------------
    # Application Identity
    # -------------------------------------------------------------------------
    app_name: str = Field(default="multi-agent-log-analyzer", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    environment: Literal["development", "staging", "production"] = Field(
        default="development", description="Deployment environment"
    )

    # -------------------------------------------------------------------------
    # LLM Provider
    # -------------------------------------------------------------------------
    llm_provider: Literal["openai", "ollama"] = Field(
        default="openai",
        description="LLM backend provider: 'openai' or 'ollama'",
    )

    # OpenAI (or any OpenAI-compatible API: Groq, Azure, Together, etc.)
    openai_api_key: str = Field(default="", description="OpenAI-compatible API key (sk-... or gsk_... for Groq)")
    openai_model: str = Field(default="gpt-4o-mini", description="Model name (e.g. gpt-4o-mini or llama-3.3-70b-versatile for Groq)")
    openai_api_base: str = Field(
        default="",
        description="Optional custom API base URL for OpenAI-compatible providers (e.g. https://api.groq.com/openai/v1)",
    )

    # Ollama
    ollama_base_url: str = Field(
        default="http://localhost:11434", description="Ollama server base URL"
    )
    ollama_model: str = Field(default="llama3.2", description="Ollama model name")

    # -------------------------------------------------------------------------
    # Telegram
    # -------------------------------------------------------------------------
    telegram_bot_token: str = Field(default="", description="Telegram bot token")

    # -------------------------------------------------------------------------
    # Vector Database (ChromaDB)
    # -------------------------------------------------------------------------
    vector_db_dir: str = Field(
        default="./data/chroma_db", description="Directory for ChromaDB persistence"
    )
    knowledge_base_dir: str = Field(
        default="./data/knowledge_base",
        description="Directory containing Markdown knowledge base files",
    )
    vector_collection_name: str = Field(
        default="log_knowledge_base", description="ChromaDB collection name"
    )
    rag_top_k: int = Field(default=5, description="Number of RAG results to retrieve")

    # -------------------------------------------------------------------------
    # API Server
    # -------------------------------------------------------------------------
    api_host: str = Field(default="0.0.0.0", description="FastAPI host")
    api_port: int = Field(default=8000, description="FastAPI port")

    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Application log level"
    )

    # -------------------------------------------------------------------------
    # Validators
    # -------------------------------------------------------------------------
    @field_validator("openai_api_key")
    @classmethod
    def validate_openai_key(cls, v: str, info) -> str:
        """Warn if OpenAI provider selected but no key provided."""
        # Validation happens at runtime check, not at import time
        return v

    @property
    def active_model(self) -> str:
        """Return the active model name based on the selected provider."""
        if self.llm_provider == "openai":
            return self.openai_model
        return self.ollama_model

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.environment == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return cached application settings singleton.

    Using ``lru_cache`` ensures the .env file is read only once,
    and the same Settings instance is reused across the application.

    Returns:
        Settings: The application configuration object.
    """
    return Settings()


# Module-level convenience alias
settings = get_settings()
