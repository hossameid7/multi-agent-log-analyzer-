"""
src/services/llm_factory.py — LLM Provider Factory
====================================================
Factory module that instantiates the correct LangChain Chat model
based on the ``LLM_PROVIDER`` configuration setting.

Supported providers:
- ``openai``: ChatOpenAI (requires OPENAI_API_KEY)
- ``ollama``: ChatOllama (requires a running Ollama server)
"""

import logging
from typing import Union

from langchain_core.language_models.chat_models import BaseChatModel

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


def create_llm(settings: Settings | None = None) -> BaseChatModel:
    """
    Factory function to create and return the appropriate LLM chat model.

    This function reads the ``llm_provider`` field from the application
    settings and constructs the corresponding LangChain chat model with
    the appropriate configuration.

    Args:
        settings: Optional Settings instance. Defaults to the global singleton.

    Returns:
        BaseChatModel: An instantiated LangChain-compatible chat model
                       (either ``ChatOpenAI`` or ``ChatOllama``).

    Raises:
        ValueError: If an unsupported LLM provider is specified.
        RuntimeError: If required credentials/endpoints are missing.
    """
    cfg = settings or get_settings()

    logger.info("Initializing LLM provider: '%s'", cfg.llm_provider)

    if cfg.llm_provider == "openai":
        return _create_openai_llm(cfg)
    elif cfg.llm_provider == "ollama":
        return _create_ollama_llm(cfg)
    else:
        raise ValueError(
            f"Unsupported LLM provider: '{cfg.llm_provider}'. "
            f"Valid options are: 'openai', 'ollama'."
        )


def _create_openai_llm(cfg: Settings) -> BaseChatModel:
    """
    Create a ChatOpenAI model instance.

    Args:
        cfg: Application settings.

    Returns:
        ChatOpenAI: Configured OpenAI chat model.

    Raises:
        RuntimeError: If OPENAI_API_KEY is not set.
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "langchain-openai is not installed. Run: pip install langchain-openai"
        ) from exc

    if not cfg.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Please configure it in your .env file or environment variables."
        )

    logger.debug("Using OpenAI-compatible model: %s", cfg.openai_model)
    if cfg.openai_api_base:
        logger.debug("Using custom API base: %s", cfg.openai_api_base)

    return ChatOpenAI(
        model=cfg.openai_model,
        api_key=cfg.openai_api_key,
        base_url=cfg.openai_api_base or None,  # None = default OpenAI endpoint
        temperature=0.1,
        max_retries=3,
    )


def _create_ollama_llm(cfg: Settings) -> BaseChatModel:
    """
    Create a ChatOllama model instance.

    Args:
        cfg: Application settings.

    Returns:
        ChatOllama: Configured Ollama chat model.

    Raises:
        RuntimeError: If langchain-community is not installed.
    """
    try:
        from langchain_community.chat_models import ChatOllama
    except ImportError as exc:
        raise RuntimeError(
            "langchain-community is not installed. Run: pip install langchain-community"
        ) from exc

    logger.debug(
        "Using Ollama model: %s at %s", cfg.ollama_model, cfg.ollama_base_url
    )

    return ChatOllama(
        model=cfg.ollama_model,
        base_url=cfg.ollama_base_url,
        temperature=0.1,
    )
