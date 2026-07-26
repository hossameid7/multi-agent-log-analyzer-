"""
src/services/vector_store.py — ChromaDB Vector Store Service
=============================================================
Manages the ChromaDB vector database for Retrieval-Augmented Generation (RAG).

Responsibilities:
- Initialize and persist a ChromaDB collection.
- Ingest Markdown documents from the knowledge base directory.
- Provide similarity search for log error context.
"""

import logging
import os
import re
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_community.embeddings import SentenceTransformerEmbeddings

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Embedding model used for document vectorisation
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class VectorStoreService:
    """
    Service class for ChromaDB-backed vector storage and similarity search.

    Uses ``sentence-transformers`` for local, offline embeddings (no API key
    required), making the RAG pipeline fully self-contained regardless of
    the chosen LLM provider.

    Attributes:
        cfg (Settings): Application configuration.
        client (chromadb.PersistentClient): Persistent ChromaDB client.
        collection (chromadb.Collection): The active Chroma collection.
        embeddings (SentenceTransformerEmbeddings): Embedding function.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        """
        Initialise the vector store service.

        Args:
            settings: Optional Settings instance. Defaults to global singleton.
        """
        self.cfg = settings or get_settings()
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection: Optional[chromadb.Collection] = None
        self._embeddings: Optional[SentenceTransformerEmbeddings] = None

    @property
    def embeddings(self) -> SentenceTransformerEmbeddings:
        """Lazily initialise the embedding model."""
        if self._embeddings is None:
            logger.info("Loading sentence-transformer embedding model: %s", EMBEDDING_MODEL)
            self._embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)
        return self._embeddings

    def initialize(self) -> None:
        """
        Initialise the ChromaDB client and collection.

        Creates the persistence directory if it does not exist, then
        connects to (or creates) the configured collection.
        """
        db_dir = Path(self.cfg.vector_db_dir)
        db_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Initializing ChromaDB at: %s", db_dir)

        self._client = chromadb.PersistentClient(
            path=str(db_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        self._collection = self._client.get_or_create_collection(
            name=self.cfg.vector_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            "ChromaDB collection '%s' ready. Documents: %d",
            self.cfg.vector_collection_name,
            self._collection.count(),
        )

    def ingest_knowledge_base(self, force_reload: bool = False) -> int:
        """
        Ingest all Markdown files from the knowledge base directory into ChromaDB.

        Splits each document into chunks and upserts them into the collection.
        If ``force_reload`` is False and documents already exist, skips ingestion.

        Args:
            force_reload: If True, clears and re-ingests all documents.

        Returns:
            int: Number of chunks ingested.

        Raises:
            FileNotFoundError: If the knowledge base directory does not exist.
        """
        self._ensure_initialized()

        kb_dir = Path(self.cfg.knowledge_base_dir)
        if not kb_dir.exists():
            raise FileNotFoundError(
                f"Knowledge base directory not found: {kb_dir}. "
                "Please create the directory and add Markdown files."
            )

        existing_count = self._collection.count()
        if existing_count > 0 and not force_reload:
            logger.info(
                "Knowledge base already ingested (%d chunks). Skipping. "
                "Set force_reload=True to re-ingest.",
                existing_count,
            )
            return existing_count

        if force_reload and existing_count > 0:
            logger.info("Force reload: clearing %d existing chunks.", existing_count)
            self._client.delete_collection(self.cfg.vector_collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.cfg.vector_collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        md_files = list(kb_dir.glob("**/*.md"))
        if not md_files:
            logger.warning("No Markdown files found in knowledge base: %s", kb_dir)
            return 0

        all_docs: list[str] = []
        all_ids: list[str] = []
        all_metadata: list[dict] = []

        for md_file in md_files:
            logger.info("Ingesting: %s", md_file.name)
            content = md_file.read_text(encoding="utf-8")
            chunks = self._split_markdown(content, source=md_file.name)

            for i, chunk in enumerate(chunks):
                doc_id = f"{md_file.stem}_{i}"
                all_docs.append(chunk)
                all_ids.append(doc_id)
                all_metadata.append({"source": md_file.name, "chunk_index": i})

        if not all_docs:
            logger.warning("No content extracted from Markdown files.")
            return 0

        # Embed and upsert in batches of 100
        batch_size = 100
        for i in range(0, len(all_docs), batch_size):
            batch_docs = all_docs[i : i + batch_size]
            batch_ids = all_ids[i : i + batch_size]
            batch_meta = all_metadata[i : i + batch_size]
            batch_embeddings = self.embeddings.embed_documents(batch_docs)

            self._collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                embeddings=batch_embeddings,
                metadatas=batch_meta,
            )

        total = self._collection.count()
        logger.info("Knowledge base ingestion complete. Total chunks: %d", total)
        return total

    def similarity_search(self, query: str, top_k: Optional[int] = None) -> list[dict]:
        """
        Perform a cosine-similarity search against the knowledge base.

        Args:
            query: The search query (typically an error description or stack trace).
            top_k: Number of top results to return. Defaults to ``cfg.rag_top_k``.

        Returns:
            List of result dicts, each containing:
                - ``document`` (str): The matching text chunk.
                - ``source`` (str): The source file name.
                - ``score`` (float): Similarity score (lower = more similar for cosine).
                - ``chunk_index`` (int): Chunk index within the source file.

        Raises:
            RuntimeError: If the collection is empty (not yet ingested).
        """
        self._ensure_initialized()

        k = top_k or self.cfg.rag_top_k

        if self._collection.count() == 0:
            logger.warning("Vector store is empty. Run ingest_knowledge_base() first.")
            return []

        query_embedding = self.embeddings.embed_query(query)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        output: list[dict] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append(
                {
                    "document": doc,
                    "source": meta.get("source", "unknown"),
                    "score": round(1 - dist, 4),  # Convert distance to similarity
                    "chunk_index": meta.get("chunk_index", 0),
                }
            )

        logger.debug("RAG search returned %d results for query: '%.80s...'", len(output), query)
        return output

    def get_collection_stats(self) -> dict:
        """
        Return statistics about the vector store collection.

        Returns:
            dict: Collection name, document count, and embedding model.
        """
        self._ensure_initialized()
        return {
            "collection_name": self.cfg.vector_collection_name,
            "document_count": self._collection.count(),
            "embedding_model": EMBEDDING_MODEL,
            "persistence_dir": self.cfg.vector_db_dir,
        }

    # -------------------------------------------------------------------------
    # Private Helpers
    # -------------------------------------------------------------------------

    def _ensure_initialized(self) -> None:
        """Ensure the ChromaDB client and collection are initialised."""
        if self._client is None or self._collection is None:
            self.initialize()

    @staticmethod
    def _split_markdown(content: str, source: str, chunk_size: int = 800) -> list[str]:
        """
        Split a Markdown document into semantic chunks.

        Splits on Markdown heading boundaries first (``## ``, ``### ``),
        then further splits any oversized chunk by paragraph boundaries.

        Args:
            content: Full Markdown text content.
            source: Source file name (used for logging).
            chunk_size: Maximum characters per chunk.

        Returns:
            List of text chunks.
        """
        # Split on H2/H3 headings
        sections = re.split(r"(?=^#{2,3} )", content, flags=re.MULTILINE)
        chunks: list[str] = []

        for section in sections:
            section = section.strip()
            if not section:
                continue

            if len(section) <= chunk_size:
                chunks.append(section)
            else:
                # Further split by paragraphs
                paragraphs = re.split(r"\n\n+", section)
                current_chunk = ""
                for para in paragraphs:
                    if len(current_chunk) + len(para) + 2 <= chunk_size:
                        current_chunk = (current_chunk + "\n\n" + para).strip()
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        current_chunk = para.strip()
                if current_chunk:
                    chunks.append(current_chunk)

        logger.debug("Split '%s' into %d chunks.", source, len(chunks))
        return chunks


# ---------------------------------------------------------------------------
# Module-level singleton factory
# ---------------------------------------------------------------------------

_vector_store_instance: Optional[VectorStoreService] = None


def get_vector_store() -> VectorStoreService:
    """
    Return the application-wide VectorStoreService singleton.

    The store is lazily initialised on first access.

    Returns:
        VectorStoreService: The initialised vector store service.
    """
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStoreService()
        _vector_store_instance.initialize()
        _vector_store_instance.ingest_knowledge_base()
    return _vector_store_instance
