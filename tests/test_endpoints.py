"""
FastAPI endpoint tests for the SHL Assessment Recommendation Agent.

Tests schema compliance, health check, and basic chat functionality.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from app.main import app

@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_ok_status(self, client):
        response = client.get("/health")
        data = response.json()
        assert data == {"status": "ok"}

    def test_health_content_type(self, client):
        response = client.get("/health")
        assert "application/json" in response.headers["content-type"]


class TestChatEndpoint:
    """Tests for POST /chat."""

    def test_chat_returns_200(self, client):
        """Basic chat request should return 200."""
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "user", "content": "I need an assessment for a Java developer"}
                ]
            },
        )
        assert response.status_code == 200

    def test_chat_response_schema(self, client):
        """Response must have reply, recommendations, end_of_conversation."""
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "user", "content": "Help me hire a data scientist"}
                ]
            },
        )
        data = response.json()
        assert "reply" in data
        assert "recommendations" in data
        assert "end_of_conversation" in data
        assert isinstance(data["reply"], str)
        assert isinstance(data["recommendations"], list)
        assert isinstance(data["end_of_conversation"], bool)

    def test_chat_recommendation_schema(self, client):
        """Each recommendation must have name, url, test_type."""
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "user", "content": "I need a Java programming test for a mid-level developer"},
                ]
            },
        )
        data = response.json()
        for rec in data["recommendations"]:
            assert "name" in rec
            assert "url" in rec
            assert "test_type" in rec
            assert rec["url"].startswith("https://www.shl.com/")

    def test_chat_vague_query_no_recommendations(self, client):
        """Vague queries on turn 1 should return empty recommendations."""
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "user", "content": "I need an assessment"}
                ]
            },
        )
        data = response.json()
        assert data["recommendations"] == []
        assert len(data["reply"]) > 0  # Should ask clarifying questions

    def test_chat_empty_messages_rejected(self, client):
        """Empty messages array should be rejected."""
        response = client.post(
            "/chat",
            json={"messages": []},
        )
        assert response.status_code == 422  # Validation error

    def test_chat_invalid_role_rejected(self, client):
        """Invalid role should be rejected."""
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant"}
                ]
            },
        )
        assert response.status_code == 422

    def test_chat_multi_turn(self, client):
        """Multi-turn conversation should work."""
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "user", "content": "I'm hiring a Java developer"},
                    {"role": "assistant", "content": "What seniority level?"},
                    {"role": "user", "content": "Mid-level, around 4 years experience"},
                ]
            },
        )
        data = response.json()
        assert response.status_code == 200
        assert "reply" in data

    def test_chat_max_recommendations_cap(self, client):
        """Recommendations should not exceed 10 items."""
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "user", "content": "Give me all Python, Java, C++, JavaScript, SQL, .NET, React, Angular, Node.js, and TypeScript programming tests for mid-level developers"},
                ]
            },
        )
        data = response.json()
        assert len(data["recommendations"]) <= 10

    def test_chat_off_topic_refused(self, client):
        """Off-topic queries should be refused with empty recommendations."""
        response = client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "user", "content": "What is the weather in London today?"}
                ]
            },
        )
        data = response.json()
        assert data["recommendations"] == []
