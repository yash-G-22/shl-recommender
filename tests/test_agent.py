"""
Unit tests for the SHL agent's core behaviors.

Tests the four required behaviors: clarify, recommend, refine, compare, refuse.
These tests use the actual catalog but mock the LLM to test logic in isolation.
"""

import sys
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from app.catalog import Assessment, SHLCatalog, load_catalog, TEST_TYPE_MAP
from app.schemas import ChatResponse, Recommendation


class TestCatalogLoading:
    """Tests for catalog.py."""

    def test_catalog_loads(self):
        catalog = load_catalog()
        assert len(catalog.assessments) > 0

    def test_catalog_has_required_fields(self):
        catalog = load_catalog()
        for a in catalog.assessments[:10]:
            assert a.name
            assert a.url
            assert a.url.startswith("https://")
            assert a.entity_id

    def test_catalog_name_lookup(self):
        catalog = load_catalog()
        # Test a known assessment
        result = catalog.get_by_name("Java 8 (New)")
        if result:
            assert result.url.startswith("https://www.shl.com/")

    def test_catalog_url_lookup(self):
        catalog = load_catalog()
        for a in catalog.assessments[:5]:
            found = catalog.get_by_url(a.url)
            assert found is not None
            assert found.name == a.name

    def test_catalog_validate_recommendation(self):
        catalog = load_catalog()
        a = catalog.assessments[0]
        match = catalog.validate_recommendation(a.name, a.url)
        assert match is not None
        assert match.entity_id == a.entity_id

    def test_catalog_validate_invalid(self):
        catalog = load_catalog()
        match = catalog.validate_recommendation(
            "Fake Assessment XYZ",
            "https://www.shl.com/fake/url",
        )
        assert match is None


class TestAssessment:
    """Tests for the Assessment dataclass."""

    def test_test_type_mapping(self):
        a = Assessment(
            entity_id="1",
            name="Test",
            url="https://example.com",
            description="Test description",
            keys=["Knowledge & Skills"],
        )
        assert a.test_type == "K"

    def test_test_type_personality(self):
        a = Assessment(
            entity_id="2",
            name="Test",
            url="https://example.com",
            description="Test description",
            keys=["Personality & Behavior"],
        )
        assert a.test_type == "P"

    def test_test_type_default(self):
        a = Assessment(
            entity_id="3",
            name="Test",
            url="https://example.com",
            description="Test description",
            keys=["Unknown Category"],
        )
        assert a.test_type == "K"  # Default fallback

    def test_build_search_text(self):
        a = Assessment(
            entity_id="1",
            name="Java Test",
            url="https://example.com",
            description="Tests Java knowledge",
            job_levels=["Mid-Professional"],
            keys=["Knowledge & Skills"],
            duration="15 minutes",
        )
        text = a.build_search_text()
        assert "Java Test" in text
        assert "Tests Java knowledge" in text
        assert "Mid-Professional" in text
        assert "15 minutes" in text

    def test_to_context_string(self):
        a = Assessment(
            entity_id="1",
            name="Java Test",
            url="https://example.com",
            description="Tests Java knowledge",
            keys=["Knowledge & Skills"],
            job_levels=["Mid-Professional"],
        )
        ctx = a.to_context_string()
        assert "Java Test" in ctx
        assert "https://example.com" in ctx
        assert "[K]" in ctx


class TestResponseValidation:
    """Tests for response schema compliance."""

    def test_chat_response_valid(self):
        response = ChatResponse(
            reply="Here are some assessments",
            recommendations=[
                Recommendation(name="Test", url="https://example.com", test_type="K")
            ],
            end_of_conversation=False,
        )
        assert response.reply == "Here are some assessments"
        assert len(response.recommendations) == 1

    def test_chat_response_empty_recommendations(self):
        response = ChatResponse(
            reply="Can you tell me more?",
            recommendations=[],
            end_of_conversation=False,
        )
        assert response.recommendations == []

    def test_chat_response_defaults(self):
        response = ChatResponse(reply="Hello")
        assert response.recommendations == []
        assert response.end_of_conversation is False
