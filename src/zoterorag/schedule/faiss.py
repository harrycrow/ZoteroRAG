"""
This module contains the splitter for the RAG system.
"""

import logging
import re
from datetime import datetime

from zoterorag.db.faiss_index import FAISSIndex
from zoterorag.db.mongo import MongoClient
from zoterorag.schemas.configs import RAGConfig

logger = logging.getLogger(__name__)

_embedder = None
_embedder_name = None

def get_embedder(model_name: str | None = None):
    """Lazily initialize and return the sentence-transformers model.

    If a model name is provided and differs from the loaded one, reloads it.
    """
    global _embedder, _embedder_name
    desired = model_name or "paraphrase-MiniLM-L3-v2"
    if _embedder is None or _embedder_name != desired:
        from sentence_transformers import SentenceTransformer

        logger.info(
            "Loading sentence-transformers model for scheduler... (%s)", desired
        )
        _embedder = SentenceTransformer(desired)
        _embedder_name = desired
        logger.info("Sentence-transformers model loaded: %s", desired)
    return _embedder


def split_text(
    text: str, max_chunk_size: int = 500, overlap_sentences: int = 2
) -> list[str]:
    """
    Split the text into chunks using simple sentence splitting.
    """
    # Split text into sentences using regex
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    chunk = []
    chunk_length = 0

    i = 0
    while i < len(sentences):
        sent_text = sentences[i]
        sent_len = len(sent_text)

        if chunk_length + sent_len <= max_chunk_size:
            chunk.append(sent_text)
            chunk_length += sent_len
            i += 1
        else:
            if chunk:  # Only add non-empty chunks
                chunks.append(" ".join(chunk))
            i = max(i - overlap_sentences, 0)
            chunk = []
            chunk_length = 0

    if chunk:
        chunks.append(" ".join(chunk))

    return chunks


def process_documents_to_faiss(config: RAGConfig, mongo_client: MongoClient) -> None:
    """
    Process documents from MongoDB and add them to FAISS index.
    """
    # Initialize FAISS index (lazy, won't load model until used)
    faiss_index = FAISSIndex(config)

    # Get documents from MongoDB
    documents = mongo_client.get_new_documents(datetime.now())

    total_chunks = 0
    total_documents = 0

    for document in documents:
        if not document.extracted_text:
            logger.warning(f"No extracted text for document {document.key}")
            continue

        try:
            # Split text into chunks
            chunks = split_text(
                document.extracted_text, config.chunk_size, config.chunk_overlap
            )

            if not chunks:
                logger.warning(f"No chunks generated for document {document.key}")
                continue

            # Generate embeddings (lazy model load on first use)
            embeddings = (
                get_embedder(config.embedding_model)
                .encode(chunks, convert_to_numpy=True)
                .tolist()
            )

            # Prepare metadata
            document_keys = [document.key] * len(chunks)
            chunk_indices = list(range(len(chunks)))

            # Add to FAISS index
            faiss_index.add_documents(chunks, embeddings, document_keys, chunk_indices)

            total_chunks += len(chunks)
            total_documents += 1

            logger.info(f"Processed document {document.key}: {len(chunks)} chunks")

        except Exception as e:
            logger.error(f"Error processing document {document.key}: {e}")
            continue

    # Save FAISS index
    faiss_index.save()

    # Log statistics
    stats = faiss_index.get_stats()
    logger.info(f"FAISS index statistics: {stats}")
    logger.info(
        f"Processed {total_documents} documents with {total_chunks} total chunks"
    )
