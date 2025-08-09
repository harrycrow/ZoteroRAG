"""
This module contains the FAISS index management for the RAG system.
"""

import logging
import os
import pickle

import faiss
import numpy as np

from zoterorag.schemas.configs import RAGConfig

logger = logging.getLogger(__name__)


class FAISSIndex:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.index_path = config.faiss_index_path
        self._embedding_model = None
        self._dimension = None
        self.index = None  # Lazily initialized
        self.metadata: list[dict] = []

        # Do not initialize the index or load models here to keep startup fast

    @property
    def embedding_model(self):
        """Lazy load the embedding model."""
        if self._embedding_model is None:
            # Local import to avoid heavy dependency import at module import time
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading sentence transformer model... (%s)",
                self.config.embedding_model,
            )
            self._embedding_model = SentenceTransformer(self.config.embedding_model)
            logger.info("Sentence transformer model loaded successfully")
        return self._embedding_model

    @property
    def dimension(self):
        """Get the embedding dimension."""
        if self._dimension is None:
            self._dimension = self.embedding_model.get_sentence_embedding_dimension()
        return self._dimension

    def _try_load_existing_index(self) -> bool:
        """Try to load an existing FAISS index from disk without loading the model.

        Returns True if an existing index was loaded, False otherwise.
        """
        index_file = f"{self.index_path}.faiss"
        metadata_file = f"{self.index_path}.pkl"

        if os.path.exists(index_file) and os.path.exists(metadata_file):
            try:
                index = faiss.read_index(index_file)
                with open(metadata_file, "rb") as f:
                    metadata = pickle.load(f)
                self.index = index
                self.metadata = metadata
                logger.info(
                    f"Loaded existing FAISS index with {self.index.ntotal} vectors"
                )
                return True
            except Exception as e:
                logger.warning(f"Failed to load existing index: {e}")
        return False

    def _ensure_index_initialized(self) -> None:
        """Ensure the FAISS index object is initialized.

        This initializes a new empty index only when needed and only loads the
        embedding model to compute the dimension if no index exists on disk.
        """
        if self.index is not None:
            return

        # Try to load an existing index without touching the model
        if self._try_load_existing_index():
            return

        # Create a new empty index lazily (will load the model once)
        dim = self.dimension
        self.index = faiss.IndexFlatIP(dim)  # Inner product for cosine similarity
        self.metadata = []
        logger.info("Created new FAISS index")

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

        # Ensure index is ready
        self._ensure_index_initialized()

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
        # Ensure index is ready; if no index on disk, this will create an empty one lazily
        self._ensure_index_initialized()

        if self.index is None or self.index.ntotal == 0:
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
            if self.index is None:
                # Nothing to save yet
                return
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
        # Try to load existing index if available; avoid model load if possible
        if self.index is None:
            self._try_load_existing_index()

        if self.index is None:
            return {
                "total_vectors": 0,
                "dimension": int(self._dimension or 0),
                "total_documents": 0,
                "total_chunks": 0,
            }

        return {
            "total_vectors": self.index.ntotal,
            "dimension": int(self.dimension),
            "total_documents": len(set(m["document_key"] for m in self.metadata)),
            "total_chunks": len(self.metadata),
        }

    def clear(self) -> None:
        """
        Clear the FAISS index and metadata.
        """
        # Ensure dimension exists (loads model once if needed)
        dim = self.dimension
        self.index = faiss.IndexFlatIP(dim)
        self.metadata = []
        logger.info("Cleared FAISS index")
