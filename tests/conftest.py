"""
tests/conftest.py — Shared Test Fixtures
=========================================
Provides common fixtures used across all test modules.
"""

import os

import pytest


def pytest_configure(config):
    """
    Set test environment variables before any tests run.
    Prevents config validation errors during testing.
    """
    os.environ.setdefault("LLM_PROVIDER", "openai")
    os.environ.setdefault("OPENAI_API_KEY", "sk-test-key-for-testing-only")
    os.environ.setdefault("OPENAI_MODEL", "gpt-4o-mini")
    os.environ.setdefault("TELEGRAM_BOT_TOKEN", "test-token")
    os.environ.setdefault("VECTOR_DB_DIR", "./data/chroma_db_test")
    os.environ.setdefault("KNOWLEDGE_BASE_DIR", "./data/knowledge_base")
    os.environ.setdefault("LOG_LEVEL", "WARNING")  # Suppress logs during tests
    os.environ.setdefault("ENVIRONMENT", "development")
