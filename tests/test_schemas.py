"""
Tests for data schemas.
"""

import os
import tempfile
from datetime import datetime

import pytest

from zoterorag.schemas.configs import (
    AppConfig,
    MongoDBConfig,
    OllamaConfig,
    RAGConfig,
    ZoteroSettings,
)
from zoterorag.schemas.requests import (
    AskRequest,
    AskResponse,
    LoadRequest,
    LoadResponse,
)
from zoterorag.schemas.zotero import ZoteroDocument
from zoterorag.utils.config import load_config


class TestConfigLoader:
    """Test configuration loading functionality."""

    def test_load_config_from_toml(self):
        """Test loading configuration from TOML file."""
        # Create a temporary TOML file
        toml_content = """
[zotero]
zotero_data_path = "/test/zotero/data"
pdf_folder = "/test/pdfs"
batch_size = 50

[rag]
chunk_size = 1000
chunk_overlap = 3
faiss_index_path = "test_index"
embedding_model = "test-model"

[mongodb]
uri = "mongodb://test:27017"
db_name = "test_db"
collection_name = "test_collection"

[ollama]
host = "http://test:11434"
model = "test-model"

[app]
log_level = "DEBUG"
environment = "test"
"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
            f.write(toml_content)
            temp_file = f.name

        try:
            configs = load_config(temp_file)

            # Test that all sections are loaded
            assert "zotero" in configs
            assert "rag" in configs
            assert "mongodb" in configs
            assert "ollama" in configs
            assert "app" in configs

            # Test Zotero config
            zotero_config = configs["zotero"]
            assert zotero_config.zotero_data_path == "/test/zotero/data"
            assert zotero_config.pdf_folder == "/test/pdfs"
            assert zotero_config.batch_size == 50

            # Test RAG config
            rag_config = configs["rag"]
            assert rag_config.chunk_size == 1000
            assert rag_config.chunk_overlap == 3
            assert rag_config.faiss_index_path == "test_index"
            assert rag_config.embedding_model == "test-model"

            # Test MongoDB config
            mongodb_config = configs["mongodb"]
            assert mongodb_config.uri == "mongodb://test:27017"
            assert mongodb_config.db_name == "test_db"
            assert mongodb_config.collection_name == "test_collection"

            # Test Ollama config
            ollama_config = configs["ollama"]
            assert ollama_config.host == "http://test:11434"
            assert ollama_config.model == "test-model"

            # Test App config
            app_config = configs["app"]
            assert app_config.log_level == "DEBUG"
            assert app_config.environment == "test"

        finally:
            os.unlink(temp_file)

    def test_load_config_invalid_section(self):
        """Test loading configuration with invalid section."""
        toml_content = """
[invalid_section]
key = "value"
"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
            f.write(toml_content)
            temp_file = f.name

        try:
            with pytest.raises(
                ValueError, match="Unknown configuration section: invalid_section"
            ):
                load_config(temp_file)
        finally:
            os.unlink(temp_file)


class TestRequestSchemas:
    """Test request/response schemas."""

    def test_ask_request(self):
        """Test AskRequest schema."""
        request = AskRequest(query="What is machine learning?")
        assert request.query == "What is machine learning?"

    def test_ask_request_validation(self):
        """Test AskRequest validation."""
        # Valid request
        request = AskRequest(query="Test query")
        assert request.query == "Test query"

        # Test with empty string
        request = AskRequest(query="")
        assert request.query == ""

    def test_ask_response(self):
        """Test AskResponse schema."""
        response = AskResponse(answer="Machine learning is a subset of AI.")
        assert response.answer == "Machine learning is a subset of AI."

    def test_load_request(self):
        """Test LoadRequest schema."""
        request = LoadRequest(document='{"key": "test", "title": "Test"}')
        assert request.document == '{"key": "test", "title": "Test"}'

    def test_load_response(self):
        """Test LoadResponse schema."""
        response = LoadResponse(message="Document loaded successfully")
        assert response.message == "Document loaded successfully"


class TestConfigSchemas:
    """Test configuration schemas."""

    def test_rag_config_defaults(self):
        """Test RAGConfig with default values."""
        config = RAGConfig()
        assert config.chunk_size == 500
        assert config.chunk_overlap == 2
        assert config.faiss_index_path == "faiss_index"
        assert config.embedding_model == "all-MiniLM-L6-v2"

    def test_rag_config_custom(self):
        """Test RAGConfig with custom values."""
        config = RAGConfig(
            chunk_size=1000,
            chunk_overlap=3,
            faiss_index_path="custom_index",
            embedding_model="custom-model",
        )
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 3
        assert config.faiss_index_path == "custom_index"
        assert config.embedding_model == "custom-model"

    def test_zotero_settings(self):
        """Test ZoteroSettings schema."""
        settings = ZoteroSettings(
            zotero_data_path="/path/to/zotero",
            pdf_folder="/path/to/pdfs",
            batch_size=100,
        )
        assert settings.zotero_data_path == "/path/to/zotero"
        assert settings.pdf_folder == "/path/to/pdfs"
        assert settings.batch_size == 100
        assert settings.last_processed_time is None

    def test_zotero_settings_with_time(self):
        """Test ZoteroSettings with last_processed_time."""
        now = datetime.now()
        settings = ZoteroSettings(
            zotero_data_path="/path/to/zotero",
            pdf_folder="/path/to/pdfs",
            batch_size=100,
            last_processed_time=now,
        )
        assert settings.last_processed_time == now

    def test_mongodb_config_defaults(self):
        """Test MongoDBConfig with default values."""
        config = MongoDBConfig()
        assert config.uri == "mongodb://localhost:27017"
        assert config.db_name == "zoterorag"
        assert config.collection_name == "documents"

    def test_mongodb_config_custom(self):
        """Test MongoDBConfig with custom values."""
        config = MongoDBConfig(
            uri="mongodb://custom:27017",
            db_name="custom_db",
            collection_name="custom_collection",
        )
        assert config.uri == "mongodb://custom:27017"
        assert config.db_name == "custom_db"
        assert config.collection_name == "custom_collection"

    def test_ollama_config_defaults(self):
        """Test OllamaConfig with default values."""
        config = OllamaConfig()
        assert config.host == "http://localhost:11434"
        assert config.model == "gemma:2b-it"

    def test_ollama_config_custom(self):
        """Test OllamaConfig with custom values."""
        config = OllamaConfig(host="http://custom:11434", model="llama2:7b")
        assert config.host == "http://custom:11434"
        assert config.model == "llama2:7b"

    def test_app_config_defaults(self):
        """Test AppConfig with default values."""
        config = AppConfig()
        assert config.log_level == "INFO"
        assert config.environment == "development"

    def test_app_config_custom(self):
        """Test AppConfig with custom values."""
        config = AppConfig(log_level="DEBUG", environment="production")
        assert config.log_level == "DEBUG"
        assert config.environment == "production"


class TestZoteroDocument:
    """Test ZoteroDocument schema."""

    def test_zotero_document_required_fields(self):
        """Test ZoteroDocument with required fields."""
        doc = ZoteroDocument(
            key="test_key",
            title="Test Document",
            type="pdf",
            date_added=datetime.now(),
            date_modified=datetime.now(),
            item_type="journalArticle",
        )
        assert doc.key == "test_key"
        assert doc.title == "Test Document"
        assert doc.type == "pdf"
        assert doc.item_type == "journalArticle"

    def test_zotero_document_optional_fields(self):
        """Test ZoteroDocument with optional fields."""
        doc = ZoteroDocument(
            key="test_key",
            title="Test Document",
            type="pdf",
            date_added=datetime.now(),
            date_modified=datetime.now(),
            item_type="journalArticle",
            url="https://example.com",
            abstract="This is a test abstract",
            authors=["Author 1", "Author 2"],
            tags=["tag1", "tag2"],
            notes="Test notes",
            file_path="/path/to/file.pdf",
            extracted_text="This is extracted text content.",
        )
        assert doc.url == "https://example.com"
        assert doc.abstract == "This is a test abstract"
        assert doc.authors == ["Author 1", "Author 2"]
        assert doc.tags == ["tag1", "tag2"]
        assert doc.notes == "Test notes"
        assert doc.file_path == "/path/to/file.pdf"
        assert doc.extracted_text == "This is extracted text content."

    def test_zotero_document_model_dump(self):
        """Test ZoteroDocument model_dump method."""
        doc = ZoteroDocument(
            key="test_key",
            title="Test Document",
            type="pdf",
            date_added=datetime.now(),
            date_modified=datetime.now(),
            item_type="journalArticle",
        )

        data = doc.model_dump()
        assert "key" in data
        assert "title" in data
        assert "type" in data
        assert "item_type" in data
        assert data["key"] == "test_key"
        assert data["title"] == "Test Document"

    def test_zotero_document_from_dict(self):
        """Test creating ZoteroDocument from dictionary."""
        doc_data = {
            "key": "test_key",
            "title": "Test Document",
            "type": "pdf",
            "date_added": datetime.now(),
            "date_modified": datetime.now(),
            "item_type": "journalArticle",
        }

        doc = ZoteroDocument(**doc_data)
        assert doc.key == "test_key"
        assert doc.title == "Test Document"
