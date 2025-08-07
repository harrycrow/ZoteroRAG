"""
Tests for database components.
"""

from datetime import datetime
from unittest.mock import Mock, patch

from zoterorag.db.mongo import MongoClient


class TestMongoClient:
    """Test MongoDB client functionality."""

    @patch("pymongo.MongoClient")
    def test_mongo_client_initialization(self, mock_client):
        """Test MongoDB client initialization."""
        mock_mongo = Mock()
        mock_client.return_value = mock_mongo
        mock_mongo.__getitem__.return_value = Mock()

        client = MongoClient("mongodb://localhost:27017", "test_db", "test_collection")

        assert client.client == mock_mongo
        mock_client.assert_called_once_with("mongodb://localhost:27017")

    @patch("pymongo.MongoClient")
    async def test_insert_document(self, mock_client):
        """Test document insertion."""
        mock_mongo = Mock()
        mock_collection = Mock()
        mock_client.return_value = mock_mongo
        mock_mongo.__getitem__.return_value.__getitem__.return_value = mock_collection

        client = MongoClient("mongodb://localhost:27017", "test_db", "test_collection")

        test_doc = {"key": "test", "title": "Test Document"}
        await client.insert_document(test_doc)

        mock_collection.insert_one.assert_called_once_with(test_doc)

    @patch("pymongo.MongoClient")
    async def test_get_document(self, mock_client):
        """Test document retrieval."""
        mock_mongo = Mock()
        mock_collection = Mock()
        mock_client.return_value = mock_mongo
        mock_mongo.__getitem__.return_value.__getitem__.return_value = mock_collection

        expected_doc = {"_id": "test_id", "key": "test", "title": "Test Document"}
        mock_collection.find_one.return_value = expected_doc

        client = MongoClient("mongodb://localhost:27017", "test_db", "test_collection")

        result = await client.get_document("test_id")

        assert result == expected_doc
        mock_collection.find_one.assert_called_once_with({"_id": "test_id"})

    @patch("pymongo.MongoClient")
    async def test_get_all_documents(self, mock_client):
        """Test retrieving all documents."""
        mock_mongo = Mock()
        mock_collection = Mock()
        mock_cursor = Mock()
        mock_client.return_value = mock_mongo
        mock_mongo.__getitem__.return_value.__getitem__.return_value = mock_collection
        mock_collection.find.return_value = mock_cursor
        mock_cursor.to_list.return_value = [{"doc1": "data1"}, {"doc2": "data2"}]

        client = MongoClient("mongodb://localhost:27017", "test_db", "test_collection")

        result = await client.get_all_documents()

        assert len(result) == 2
        assert result[0] == {"doc1": "data1"}
        assert result[1] == {"doc2": "data2"}

    @patch("pymongo.MongoClient")
    def test_get_new_documents(self, mock_client):
        """Test getting new documents with time filter."""
        mock_mongo = Mock()
        mock_collection = Mock()
        mock_cursor = Mock()
        mock_client.return_value = mock_mongo
        mock_mongo.__getitem__.return_value.__getitem__.return_value = mock_collection
        mock_collection.find.return_value = mock_cursor

        # Mock cursor iteration
        mock_cursor.__iter__.return_value = [
            {
                "key": "doc1",
                "title": "Test Document 1",
                "type": "pdf",
                "date_added": "2024-01-01T00:00:00Z",
                "date_modified": "2024-01-01T00:00:00Z",
                "item_type": "journalArticle",
                "extracted_text": "This is test content.",
            }
        ]

        client = MongoClient("mongodb://localhost:27017", "test_db", "test_collection")

        # Test without time filter
        documents = list(client.get_new_documents())

        assert len(documents) == 1
        assert documents[0].key == "doc1"
        assert documents[0].title == "Test Document 1"
        assert documents[0].type == "pdf"

    @patch("pymongo.MongoClient")
    def test_get_new_documents_with_time_filter(self, mock_client):
        """Test getting new documents with time filter."""
        mock_mongo = Mock()
        mock_collection = Mock()
        mock_cursor = Mock()
        mock_client.return_value = mock_mongo
        mock_mongo.__getitem__.return_value.__getitem__.return_value = mock_collection
        mock_collection.find.return_value = mock_cursor

        # Mock empty cursor
        mock_cursor.__iter__.return_value = []

        client = MongoClient("mongodb://localhost:27017", "test_db", "test_collection")

        # Test with time filter
        last_time = datetime(2024, 1, 1)
        documents = list(client.get_new_documents(last_time))

        assert len(documents) == 0
        mock_collection.find.assert_called_once()

    @patch("pymongo.MongoClient")
    def test_get_new_documents_error_handling(self, mock_client):
        """Test error handling in get_new_documents."""
        mock_mongo = Mock()
        mock_collection = Mock()
        mock_client.return_value = mock_mongo
        mock_mongo.__getitem__.return_value.__getitem__.return_value = mock_collection
        mock_collection.find.side_effect = Exception("Database error")

        client = MongoClient("mongodb://localhost:27017", "test_db", "test_collection")

        documents = list(client.get_new_documents())

        assert len(documents) == 0

    @patch("pymongo.MongoClient")
    def test_close(self, mock_client):
        """Test closing MongoDB connection."""
        mock_mongo = Mock()
        mock_client.return_value = mock_mongo

        client = MongoClient("mongodb://localhost:27017", "test_db", "test_collection")
        client.close()

        mock_mongo.close.assert_called_once()


class TestFAISSIndex:
    """Test FAISS index functionality."""

    @patch("sentence_transformers.SentenceTransformer")
    @patch("faiss.IndexFlatIP")
    def test_faiss_index_initialization(self, mock_faiss, mock_transformer, rag_config):
        """Test FAISS index initialization."""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_transformer.return_value = mock_model

        mock_index = Mock()
        mock_faiss.return_value = mock_index

        from zoterorag.db.faiss_index import FAISSIndex

        index = FAISSIndex(rag_config)

        assert index.config == rag_config
        assert index.embedding_model == mock_model
        assert index.dimension == 384

    @patch("sentence_transformers.SentenceTransformer")
    @patch("faiss.IndexFlatIP")
    def test_faiss_index_add_documents(self, mock_faiss, mock_transformer, rag_config):
        """Test adding documents to FAISS index."""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_transformer.return_value = mock_model

        mock_index = Mock()
        mock_faiss.return_value = mock_index

        from zoterorag.db.faiss_index import FAISSIndex

        index = FAISSIndex(rag_config)

        chunks = ["This is chunk 1", "This is chunk 2"]
        embeddings = [[0.1] * 384, [0.2] * 384]
        document_keys = ["doc1", "doc1"]
        chunk_indices = [0, 1]

        index.add_documents(chunks, embeddings, document_keys, chunk_indices)

        assert len(index.metadata) == 2
        assert index.metadata[0]["chunk_text"] == "This is chunk 1"
        assert index.metadata[0]["document_key"] == "doc1"
        assert index.metadata[1]["chunk_text"] == "This is chunk 2"
        assert index.metadata[1]["document_key"] == "doc1"

    @patch("sentence_transformers.SentenceTransformer")
    @patch("faiss.IndexFlatIP")
    def test_faiss_index_search(self, mock_faiss, mock_transformer, rag_config):
        """Test FAISS index search."""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_model.encode.return_value = [[0.1] * 384]
        mock_transformer.return_value = mock_model

        mock_index = Mock()
        mock_index.ntotal = 2
        mock_index.search.return_value = ([[0.8, 0.6]], [[0, 1]])
        mock_faiss.return_value = mock_index

        from zoterorag.db.faiss_index import FAISSIndex

        index = FAISSIndex(rag_config)
        index.metadata = [
            {"chunk_text": "Result 1", "document_key": "doc1", "chunk_index": 0},
            {"chunk_text": "Result 2", "document_key": "doc2", "chunk_index": 0},
        ]

        results = index.search("test query", k=2)

        assert len(results) == 2
        assert results[0]["chunk_text"] == "Result 1"
        assert results[0]["similarity_score"] == 0.8
        assert results[1]["chunk_text"] == "Result 2"
        assert results[1]["similarity_score"] == 0.6

    @patch("sentence_transformers.SentenceTransformer")
    @patch("faiss.IndexFlatIP")
    def test_faiss_index_empty_search(self, mock_faiss, mock_transformer, rag_config):
        """Test FAISS index search with empty index."""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_transformer.return_value = mock_model

        mock_index = Mock()
        mock_index.ntotal = 0
        mock_faiss.return_value = mock_index

        from zoterorag.db.faiss_index import FAISSIndex

        index = FAISSIndex(rag_config)

        results = index.search("test query")

        assert results == []

    @patch("sentence_transformers.SentenceTransformer")
    @patch("faiss.IndexFlatIP")
    def test_faiss_index_get_stats(self, mock_faiss, mock_transformer, rag_config):
        """Test getting FAISS index statistics."""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_transformer.return_value = mock_model

        mock_index = Mock()
        mock_index.ntotal = 10
        mock_faiss.return_value = mock_index

        from zoterorag.db.faiss_index import FAISSIndex

        index = FAISSIndex(rag_config)
        index.metadata = [
            {"document_key": "doc1"},
            {"document_key": "doc2"},
            {"document_key": "doc1"},  # Duplicate
        ]

        stats = index.get_stats()

        assert stats["total_vectors"] == 10
        assert stats["dimension"] == 384
        assert stats["total_documents"] == 2  # Unique documents
        assert stats["total_chunks"] == 3  # Total chunks
