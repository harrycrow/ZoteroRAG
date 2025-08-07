"""
This module contains the FAISS index management for the RAG system.
"""

import logging
import os
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from zoterorag.schemas.configs import RAGConfig

logger = logging.getLogger(__name__)


class FAISSIndex:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.index_path = config.faiss_index_path
        self.embedding_model = SentenceTransformer(config.embedding_model)
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()

        # Initialize or load existing index
        self.index, self.metadata = self._load_or_create_index()

    def _load_or_create_index(self) -> tuple[faiss.Index, list[dict]]:
        """
        Load existing FAISS index or create a new one.
        """
        index_file = f"{self.index_path}.faiss"
        metadata_file = f"{self.index_path}.pkl"

        if os.path.exists(index_file) and os.path.exists(metadata_file):
            try:
                # Load existing index
                index = faiss.read_index(index_file)
                with open(metadata_file, "rb") as f:
                    metadata = pickle.load(f)
                logger.info(f"Loaded existing FAISS index with {index.ntotal} vectors")
                return index, metadata
            except Exception as e:
                logger.warning(f"Failed to load existing index: {e}")

        # Create new index
        index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        metadata = []
        logger.info("Created new FAISS index")
        return index, metadata

    def add_documents(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        document_keys: list[str],
        chunk_indices: list[int],
    ) -> None:
        """
        Add document chunks to the FAISS index.

        Args:
            chunks: List of text chunks
            embeddings: List of embedding vectors
            document_keys: List of document keys
            chunk_indices: List of chunk indices within documents
        """
        if not chunks:
            return

        # Convert embeddings to numpy array
        embeddings_array = np.array(embeddings, dtype=np.float32)

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings_array)

        # Add to index
        self.index.add(embeddings_array)

        # Add metadata
        for i, (chunk, doc_key, chunk_idx) in enumerate(
            zip(chunks, document_keys, chunk_indices, strict=False)
        ):
            metadata = {
                "chunk_text": chunk,
                "document_key": doc_key,
                "chunk_index": chunk_idx,
                "vector_id": self.index.ntotal - len(chunks) + i,
            }
            self.metadata.append(metadata)

        logger.info(f"Added {len(chunks)} chunks to FAISS index")

    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        Search for similar chunks in the FAISS index.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of dictionaries with chunk information and similarity scores
        """
        if self.index.ntotal == 0:
            return []

        # Encode query
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.index.search(query_embedding, min(k, self.index.ntotal))

        # Get results
        results = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < len(self.metadata):
                metadata = self.metadata[idx]
                results.append(
                    {
                        "chunk_text": metadata["chunk_text"],
                        "document_key": metadata["document_key"],
                        "chunk_index": metadata["chunk_index"],
                        "similarity_score": float(score),
                    }
                )

        return results

    def save(self) -> None:
        """
        Save the FAISS index and metadata to disk.
        """
        try:
            # Save index
            index_file = f"{self.index_path}.faiss"
            faiss.write_index(self.index, index_file)

            # Save metadata
            metadata_file = f"{self.index_path}.pkl"
            with open(metadata_file, "wb") as f:
                pickle.dump(self.metadata, f)

            logger.info(
                f"Saved FAISS index with {self.index.ntotal} vectors to {self.index_path}"
            )
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")

    def get_stats(self) -> dict:
        """
        Get statistics about the FAISS index.
        """
        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "total_documents": len(set(m["document_key"] for m in self.metadata)),
            "total_chunks": len(self.metadata),
        }

    def clear(self) -> None:
        """
        Clear the FAISS index and metadata.
        """
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = []
        logger.info("Cleared FAISS index")
