"""
Test fixtures and configuration.
"""

import pytest
from unittest.mock import Mock

from zoterorag.db.mongo import MongoClient
from zoterorag.schemas.configs import RAGConfig, ZoteroSettings
from zoterorag.schemas.requests import AskRequest, LoadRequest


@pytest.fixture
def rag_config():
    """Create a test RAG configuration."""
    return RAGConfig(
        chunk_size=500,
        chunk_overlap=2,
        faiss_index_path="test_index",
        embedding_model="all-MiniLM-L6-v2",
    )


@pytest.fixture
def zotero_settings():
    """Create a test Zotero configuration."""
    return ZoteroSettings(
        zotero_data_path="/tmp/zotero_test", pdf_folder="/tmp/pdfs_test", batch_size=10
    )


@pytest.fixture
def mock_mongo_client():
    """Create a mock MongoDB client."""
    client = Mock(spec=MongoClient)
    client.insert_document.return_value = None
    client.get_document.return_value = {"key": "test_doc", "title": "Test Document"}
    client.get_all_documents.return_value = []
    return client


@pytest.fixture
def ask_request():
    """Create a test ask request."""
    return AskRequest(query="What is machine learning?")


@pytest.fixture
def load_request():
    """Create a test load request."""
    return LoadRequest(document='{"key": "test", "title": "Test Document"}')


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def mock_faiss_index():
    """Create a mock FAISS index."""
    index = Mock()
    index.ntotal = 0
    index.add.return_value = None
    index.search.return_value = ([], [])
    return index


@pytest.fixture
def sample_documents():
    """Sample documents for testing."""
    return [
        {
            "key": "doc1",
            "title": "Machine Learning Basics",
            "type": "pdf",
            "extracted_text": "Machine learning is a subset of artificial intelligence.",
        },
        {
            "key": "doc2",
            "title": "Deep Learning",
            "type": "pdf",
            "extracted_text": "Deep learning uses neural networks with multiple layers.",
        },
    ]
