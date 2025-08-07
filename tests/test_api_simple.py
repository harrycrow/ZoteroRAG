"""
Simple API tests without complex dependencies.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

# Mock the complex dependencies
with patch("zoterorag.rag.retriever.Retriever"):
    with patch("zoterorag.db.mongo.MongoClient"):
        with patch("zoterorag.schedule.scheduler.create_scheduler"):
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


class TestAPIStructure:
    """Test API structure and endpoints."""

    def test_api_has_required_endpoints(self):
        """Test that API has required endpoints."""
        # Check that app has the expected routes
        routes = [route.path for route in app.routes]

        expected_routes = ["/health", "/ask", "/load", "/stats"]
        for route in expected_routes:
            assert route in routes

    def test_api_metadata(self):
        """Test API metadata."""
        assert app.title == "ZoteroRAG API"
        assert app.version == "1.0.0"
