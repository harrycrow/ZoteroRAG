"""
Tests for RAG components.
"""

from unittest.mock import Mock, patch

import pytest

from zoterorag.rag.qa import generate_answer, generate_prompt
from zoterorag.rag.retriever import Retriever


class TestQA:
    """Test QA functionality."""

    def test_generate_prompt(self):
        """Test prompt generation."""
        question = "What is machine learning?"
        context = "Machine learning is a subset of AI."

        prompt = generate_prompt(question, context)

        assert question in prompt
        assert context in prompt
        assert "Ты — интеллектуальный помощник" in prompt

    @patch("requests.post")
    def test_generate_answer_success(self, mock_post):
        """Test successful answer generation."""
        # Mock successful response
        mock_response = Mock()
        mock_response.json.return_value = {
            "response": "Machine learning is a subset of AI."
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        answer = generate_answer("What is ML?", "ML is AI subset.")

        assert "Machine learning" in answer
        mock_post.assert_called_once()

    @patch("requests.post")
    def test_generate_answer_error(self, mock_post):
        """Test answer generation with error."""
        # Mock error response
        mock_post.side_effect = Exception("Connection error")

        with pytest.raises(Exception):
            generate_answer("What is ML?", "ML is AI subset.")


class TestRetriever:
    """Test Retriever functionality."""

    def test_retriever_initialization(self, rag_config):
        """Test retriever initialization."""
        retriever = Retriever(rag_config)
        assert retriever.config == rag_config
        assert hasattr(retriever, "faiss_index")

    @patch("zoterorag.db.faiss_index.FAISSIndex.search")
    def test_retrieve_success(self, mock_search, rag_config):
        """Test successful document retrieval."""
        # Mock search results
        mock_results = [
            {
                "chunk_text": "Machine learning is AI subset.",
                "document_key": "doc1",
                "similarity_score": 0.8,
            }
        ]
        mock_search.return_value = mock_results

        retriever = Retriever(rag_config)
        results = retriever.retrieve("What is ML?", k=5)

        assert len(results) == 1
        assert results[0]["similarity_score"] == 0.8
        assert "Machine learning" in results[0]["chunk_text"]

    @patch("zoterorag.db.faiss_index.FAISSIndex.search")
    def test_retrieve_with_filtering(self, mock_search, rag_config):
        """Test retrieval with score filtering."""
        # Mock search results with low scores
        mock_results = [
            {
                "chunk_text": "Machine learning is AI subset.",
                "document_key": "doc1",
                "similarity_score": 0.3,  # Below threshold
            }
        ]
        mock_search.return_value = mock_results

        retriever = Retriever(rag_config)
        results = retriever.retrieve("What is ML?", k=5, min_score=0.5)

        assert len(results) == 0  # Should be filtered out

    @patch("zoterorag.db.faiss_index.FAISSIndex.search")
    def test_retrieve_error(self, mock_search, rag_config):
        """Test retrieval with error."""
        mock_search.side_effect = Exception("Search error")

        retriever = Retriever(rag_config)
        results = retriever.retrieve("What is ML?")

        assert results == []

    @patch("zoterorag.db.faiss_index.FAISSIndex.search")
    def test_get_context_for_query(self, mock_search, rag_config):
        """Test context generation for query."""
        # Mock search results
        mock_results = [
            {
                "chunk_text": "Machine learning is AI subset.",
                "document_key": "doc1",
                "similarity_score": 0.8,
            },
            {
                "chunk_text": "Deep learning uses neural networks.",
                "document_key": "doc2",
                "similarity_score": 0.7,
            },
        ]
        mock_search.return_value = mock_results

        retriever = Retriever(rag_config)
        context = retriever.get_context_for_query("What is ML?", k=2)

        assert "Result 1" in context
        assert "Result 2" in context
        assert "Machine learning" in context
        assert "Deep learning" in context

    @patch("zoterorag.db.faiss_index.FAISSIndex.search")
    def test_get_context_no_results(self, mock_search, rag_config):
        """Test context generation with no results."""
        mock_search.return_value = []

        retriever = Retriever(rag_config)
        context = retriever.get_context_for_query("What is ML?")

        assert "No relevant documents found" in context

    @patch("zoterorag.db.faiss_index.FAISSIndex.get_stats")
    def test_get_stats(self, mock_get_stats, rag_config):
        """Test getting retriever statistics."""
        mock_stats = {
            "total_vectors": 100,
            "dimension": 384,
            "total_documents": 10,
            "total_chunks": 100,
        }
        mock_get_stats.return_value = mock_stats

        retriever = Retriever(rag_config)
        stats = retriever.get_stats()

        assert stats["total_vectors"] == 100
        assert stats["total_documents"] == 10

    @patch("zoterorag.db.faiss_index.FAISSIndex.get_stats")
    def test_is_index_empty(self, mock_get_stats, rag_config):
        """Test checking if index is empty."""
        # Test empty index
        mock_get_stats.return_value = {"total_vectors": 0}
        retriever = Retriever(rag_config)
        assert retriever.is_index_empty() is True

        # Test non-empty index
        mock_get_stats.return_value = {"total_vectors": 100}
        retriever = Retriever(rag_config)
        assert retriever.is_index_empty() is False
