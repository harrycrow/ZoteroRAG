"""
This module contains the retriever for the RAG system.
"""

import logging
from typing import Any

from zoterorag.db.faiss_index import FAISSIndex
from zoterorag.schemas.configs import RAGConfig

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.faiss_index = FAISSIndex(config)

    def retrieve(
        self, query: str, k: int = 5, min_score: float = 0.5
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant document chunks.

        Args:
            query: Search query
            k: Number of results to return
            min_score: Minimum similarity score threshold

        Returns:
            List of search results with chunk information and scores
        """
        try:
            # Search in FAISS index
            results = self.faiss_index.search(query, k)

            # Filter by minimum score
            filtered_results = [
                result for result in results if result["similarity_score"] >= min_score
            ]

            logger.info(
                f"Search for '{query}' returned {len(filtered_results)} results"
            )
            return filtered_results

        except Exception as e:
            logger.error(f"Error during search: {e}")
            return []

    def get_context_for_query(self, query: str, k: int = 5) -> str:
        """
        Get context string for a query by combining top search results.

        Args:
            query: Search query
            k: Number of results to include

        Returns:
            Combined context string from top search results
        """
        results = self.retrieve(query, k)

        if not results:
            return "No relevant documents found."

        # Combine results into context
        context_parts = []
        for i, result in enumerate(results, 1):
            chunk_text = result["chunk_text"]
            score = result["similarity_score"]
            doc_key = result["document_key"]

            context_parts.append(
                f"--- Result {i} (Score: {score:.3f}, Doc: {doc_key}) ---\n"
                f"{chunk_text}\n"
            )

        return "\n".join(context_parts)

    def get_stats(self) -> dict[str, Any]:
        """
        Get statistics about the search index.
        """
        return self.faiss_index.get_stats()

    def is_index_empty(self) -> bool:
        """
        Check if the FAISS index is empty.
        """
        stats = self.get_stats()
        return stats["total_vectors"] == 0
