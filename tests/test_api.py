"""
Tests for API endpoints.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from zoterorag.api.main import app

client = TestClient(app)


class TestHealthCheck:
    """Test health check endpoint."""

    def test_health_check(self):
        """Test health check endpoint returns correct response."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "ZoteroRAG"


class TestAskEndpoint:
    """Test ask endpoint."""

    @patch("zoterorag.rag.qa.generate_answer")
    @patch("zoterorag.rag.retriever.Retriever.get_context_for_query")
    def test_ask_success(self, mock_get_context, mock_generate_answer, ask_request):
        """Test successful ask request."""
        # Mock responses
        mock_get_context.return_value = "Machine learning is a subset of AI."
        mock_generate_answer.return_value = (
            "Machine learning is a subset of artificial intelligence."
        )

        response = client.post("/ask", json=ask_request.model_dump())
        assert response.status_code == 200

        data = response.json()
        assert "answer" in data
        assert "Machine learning" in data["answer"]

    @patch("zoterorag.rag.retriever.Retriever.get_context_for_query")
    def test_ask_error(self, mock_get_context, ask_request):
        """Test ask request with error."""
        # Mock error
        mock_get_context.side_effect = Exception("Test error")

        response = client.post("/ask", json=ask_request.model_dump())
        assert response.status_code == 500
        assert "error" in response.json()


class TestLoadEndpoint:
    """Test load endpoint."""

    @patch("zoterorag.db.mongo.MongoClient.insert_document")
    def test_load_success(self, mock_insert, load_request):
        """Test successful document load."""
        mock_insert.return_value = None

        response = client.post("/load", json=load_request.model_dump())
        assert response.status_code == 200

        data = response.json()
        assert data["message"] == "Document loaded successfully"

    @patch("zoterorag.db.mongo.MongoClient.insert_document")
    def test_load_error(self, mock_insert, load_request):
        """Test document load with error."""
        # Mock error
        mock_insert.side_effect = Exception("Test error")

        response = client.post("/load", json=load_request.model_dump())
        assert response.status_code == 500
        assert "error" in response.json()


class TestStatsEndpoint:
    """Test stats endpoint."""

    @patch("zoterorag.rag.retriever.Retriever.get_stats")
    def test_stats_success(self, mock_get_stats):
        """Test successful stats request."""
        mock_stats = {
            "total_vectors": 100,
            "dimension": 384,
            "total_documents": 10,
            "total_chunks": 100,
        }
        mock_get_stats.return_value = mock_stats

        response = client.get("/stats")
        assert response.status_code == 200

        data = response.json()
        assert data["total_vectors"] == 100
        assert data["total_documents"] == 10

    @patch("zoterorag.rag.retriever.Retriever.get_stats")
    def test_stats_error(self, mock_get_stats):
        """Test stats request with error."""
        # Mock error
        mock_get_stats.side_effect = Exception("Test error")

        response = client.get("/stats")
        assert response.status_code == 500
        assert "error" in response.json()


class TestRequestValidation:
    """Test request validation."""

    def test_ask_request_validation(self):
        """Test ask request validation."""
        # Valid request
        valid_request = {"query": "What is AI?"}
        response = client.post("/ask", json=valid_request)
        assert response.status_code in [200, 500]  # 500 if services not available

        # Invalid request - missing query
        invalid_request = {}
        response = client.post("/ask", json=invalid_request)
        assert response.status_code == 422

    def test_load_request_validation(self):
        """Test load request validation."""
        # Valid request
        valid_request = {"document": '{"key": "test", "title": "Test"}'}
        response = client.post("/load", json=valid_request)
        assert response.status_code in [200, 500]  # 500 if services not available

        # Invalid request - missing document
        invalid_request = {}
        response = client.post("/load", json=invalid_request)
        assert response.status_code == 422
