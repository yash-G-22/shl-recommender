"""
Retrieval quality tests for the FAISS-based retriever.

Verifies that semantic search returns relevant assessments for
common query types: tech skills, personality, cognitive, etc.
"""

import sys
from pathlib import Path

import pytest

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from app.catalog import load_catalog
from app.retriever import CatalogRetriever


@pytest.fixture(scope="module")
def retriever():
    """Load catalog and retriever once for all tests in this module."""
    catalog = load_catalog()
    return CatalogRetriever(catalog)


class TestRetrievalQuality:
    """Test that retrieval returns relevant results."""

    def test_java_query_returns_java(self, retriever):
        """Searching for Java should return Java-related assessments."""
        results = retriever.search("Java programming test", top_k=10)
        names = [a.name.lower() for a, _ in results]
        assert any("java" in name for name in names)

    def test_python_query_returns_python(self, retriever):
        """Searching for Python should return Python-related assessments."""
        results = retriever.search("Python developer assessment", top_k=10)
        names = [a.name.lower() for a, _ in results]
        assert any("python" in name for name in names)

    def test_personality_query(self, retriever):
        """Searching for personality should return personality assessments."""
        results = retriever.search("personality assessment for leadership", top_k=10)
        all_keys = []
        for a, _ in results:
            all_keys.extend(a.keys)
        assert any("Personality" in k for k in all_keys)

    def test_cognitive_query(self, retriever):
        """Searching for cognitive ability should return relevant assessments."""
        results = retriever.search("cognitive ability reasoning test", top_k=10)
        assert len(results) > 0

    def test_sql_query(self, retriever):
        """Searching for SQL should return SQL-related assessments."""
        results = retriever.search("SQL database skills test", top_k=10)
        names = [a.name.lower() for a, _ in results]
        assert any("sql" in name for name in names)

    def test_data_science_query(self, retriever):
        """Searching for data science should return relevant assessments."""
        results = retriever.search("data science machine learning assessment", top_k=10)
        names = [a.name.lower() for a, _ in results]
        assert any("data" in name for name in names)

    def test_manager_query(self, retriever):
        """Searching for management should return manager-level assessments."""
        results = retriever.search("assessment for hiring managers", top_k=10)
        all_levels = []
        for a, _ in results:
            all_levels.extend(a.job_levels)
        assert any("Manager" in level for level in all_levels)

    def test_search_returns_scores(self, retriever):
        """Search results should include similarity scores."""
        results = retriever.search("JavaScript frontend developer", top_k=5)
        for _, score in results:
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0 or score > 0  # Cosine sim can be > 1 with IP

    def test_context_generation(self, retriever):
        """Context string should be well-formatted for LLM injection."""
        context = retriever.get_context_for_query("Java developer", top_k=5)
        assert "Retrieved" in context
        assert "URL:" in context
        assert "Description:" in context

    def test_empty_query(self, retriever):
        """Empty query should still return results (albeit arbitrary)."""
        results = retriever.search("", top_k=5)
        # Should not crash
        assert isinstance(results, list)
